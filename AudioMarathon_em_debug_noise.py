

import argparse
import array
import copy
import json
import os
import time
import re
from typing import List, Dict, Any
import pandas as pd
from sympy.logic.boolalg import false
from whisper.audio import pad_or_trim
import whisper
import torch
from datasets import load_from_disk
import numpy as np
import librosa
from kv_compression.snapkv.snapkv_qwen3_omni import SnapKVQwen3OmniMoeForConditionalGeneration
from utils.custom_processor import MyQwen3OmniMoeProcessor
from qwen_omni_utils import process_mm_info
from kv_compression.embedding_compression.embedding_com_audio2text import EmbedAudio2Text
from kv_compression.embedding_compression.audio2text_kv_cache import Audio2text_KV_Cache
from kv_compression.embedding_compression.audio2text_kv_cache_seg import Audio2text_KV_Cache_Seg
# from kv_compression.embedding_compression.audio2text_kv_cache_pool import Audio2text_KV_Cache_Pool
from kv_compression.embedding_compression.audio2text_kv_cache_delay import Audio2text_KV_Cache_Delay
from utils.filter_word import filter_seg
system_prompts = {
    "race" : "Listen to this audio of a passage being read aloud, then answer the multiple-choice question based solely on the information from the audio.",
    "GTZAN" : "You are a helpful assistant that analyzes music audio to identify genres. Please listen to the audio carefully and classify the music genre."
}

def fused_average_audio2text(text_embedding, audio_embedding,special_start = 0,special_end = 0):
    """
    Fuse audio embeddings into text embeddings.
    The first 3 and last 2 special tokens keep the original text embedding; the middle part fuses audio information.

    Args:
        text_embedding: (1, text_seq_len, hidden)
        audio_embedding: (audio_seq_len, hidden) or (1, audio_seq_len, hidden)

    Returns:
        fused_embedding: (1, text_seq_len, hidden)
    """
    # Ensure batch dimension is 1
    if audio_embedding.dim() == 2:
        audio_embedding = audio_embedding.unsqueeze(0)  # (1, audio_seq_len, hidden)

    batch_size, text_seq_len, hidden = text_embedding.shape
    _, audio_seq_len, _ = audio_embedding.shape

    actual_text_len = text_seq_len - special_start - special_end

    if actual_text_len <= 0:
        print("asr failed, text length is 0")
        return audio_embedding
        # raise ValueError(f"text sequence length ({text_seq_len}) must be greater than 5 (3 start tokens + 2 end tokens)")
    fused_embedding = text_embedding.clone()

    if audio_seq_len < actual_text_len:
        print("audio_seq_len < actual_text_len, added the embedding directly")
        fused_embedding[:, special_start:special_start+audio_seq_len, :] += audio_embedding
    else:
        n = audio_seq_len // actual_text_len
        remainder = audio_seq_len % actual_text_len
        if remainder == 0:
            # Exact division case
            audio_reshaped = audio_embedding.reshape(batch_size, actual_text_len, n, hidden)
            audio_mean = audio_reshaped.mean(dim=2)  # (1, actual_text_len, hidden)
        else:
            # Remainder case: distribute the extra evenly to the earlier positions
            audio_mean_list = []
            start_idx = 0

            for i in range(actual_text_len):
                current_n = n + 1 if i < remainder else n
                end_idx = start_idx + current_n

                audio_slice = audio_embedding[:, start_idx:end_idx, :]
                audio_mean_slice = audio_slice.mean(dim=1, keepdim=True)
                audio_mean_list.append(audio_mean_slice)

                start_idx = end_idx

            audio_mean = torch.cat(audio_mean_list, dim=1)
        fused_embedding[:, special_start:text_seq_len-special_end, :] += audio_mean

    return fused_embedding

def fuse_text_audio_embeddings_interleave(
    text_embedding,
    audio_embedding,
    all_map_text2ids=None,
    all_map_text2audio=None,
    processor=None,
    model=None,
    device=None,
):
    """
    Concatenate fusion results by ASR word intervals (interleaved version).

    Unlike `fuse_text_audio_embeddings`, here:
    - **Audio intervals without text are still inserted in temporal order in the middle**, not moved as a block to the front.
      For example: text on 0-10s, no text on 10-15s, text on 15-20s,
      then the output order is roughly: 0-10 (mixed) + 10-15 (pure audio) + 15-20 (mixed).
    - Audio intervals that have a corresponding word: the N frames of that segment are evenly split into num_text groups, each group mean + corresponding text.

    Args:
        text_embedding: (1, text_seq_len, hidden)
        audio_embedding: (audio_seq_len, hidden) or (1, audio_seq_len, hidden)
        all_map_text2ids: (N, 2), each row [start_token, end_token], inclusive
        all_map_text2audio: (N, 2), each row [start_time, end_time], normalized to [0,1]

    Returns:
        fused_embedding: (1, total_len, hidden)
    """
    if audio_embedding.dim() == 2:
        audio_embedding = audio_embedding.unsqueeze(0)
    batch_size, text_seq_len, hidden = text_embedding.shape
    _, audio_seq_len, _ = audio_embedding.shape
    device = device or text_embedding.device
    dtype = text_embedding.dtype

    def _ensure_batch(e):
        if e.dim() == 2:
            e = e.unsqueeze(0)
        return e.to(device=device, dtype=dtype)

    # No map: the whole segment is pure audio (preserve original order)
    if (
        all_map_text2ids is None
        or all_map_text2audio is None
        or len(all_map_text2ids) == 0
    ):
        return audio_embedding.clone().to(device=device, dtype=dtype)

    map_ids = (
        torch.as_tensor(all_map_text2ids, device=device, dtype=torch.long)
        if not isinstance(all_map_text2ids, torch.Tensor)
        else all_map_text2ids.to(device)
    )
    map_audio = (
        torch.as_tensor(all_map_text2audio, device=device, dtype=dtype)
        if not isinstance(all_map_text2audio, torch.Tensor)
        else all_map_text2audio.to(device=device, dtype=dtype)
    )

    segments = []
    for i in range(map_ids.shape[0]):
        start_id, end_id = map_ids[i, 0].item(), map_ids[i, 1].item()
        start_t, end_t = map_audio[i, 0].item(), map_audio[i, 1].item()
        # print(f"start_t : {start_t}, end_t : {end_t}, audio_seq_len : {audio_seq_len}")
        start_a = int(start_t * audio_seq_len)
        end_a = int(end_t * audio_seq_len)
        num_text = end_id - start_id + 1
        if num_text <= 0 or end_a <= start_a:
            continue
        segments.append((start_a, end_a, start_id, end_id))
    # segments.sort(key=lambda x: x[0])

    parts = []  # Interleave by temporal order: pure-audio segment / fusion segment / pure-audio segment / ...
    prev_end = 0
    for start_a, end_a, start_id, end_id in segments:
        # Uncovered interval [prev_end, start_a): keep as pure audio (insert at the current position)
        if prev_end < start_a :
            print(f"start : {start_a},prev_end : {prev_end} \n")
            if start_a - prev_end > 8:
                # pass
                parts.append(audio_embedding[:, prev_end:start_a, :])
            else:
                start_a = prev_end
                # pass

        num_text = end_id - start_id + 1
        print(f"start_a : {start_a},end_a : {end_a} \n")
        # Covered interval [start_a, end_a): evenly split into num_text groups, each group mean + corresponding text
        parts.append(fused_average_audio2text(text_embedding[:,start_id:end_id,:], audio_embedding[:,start_a : end_a, :]))
        prev_end = end_a
    # Last uncovered interval -> pure audio, appended at the end of the sequence
    if prev_end < audio_seq_len and audio_seq_len - prev_end > 8:
        # pass
        parts.append(audio_embedding[:, prev_end:audio_seq_len, :])

    fused_embedding = torch.cat(parts, dim=1).to(device=device, dtype=dtype)
    print("fused_embedding : ", fused_embedding.shape)
    print("text_embedding : ", text_embedding.shape)
    return fused_embedding

def get_map_seg(results,asr_text, raw_audio, processor):
    '''
    Align at segment granularity: based on results and raw_audio, compute the token interval in the text embedding
    and the corresponding audio time interval for each segment. The segment structure contains 'start', 'end', 'text' (and optional 'words').
    If there is a time gap between two segments (e.g. 10s with no speech), that segment is inserted as pure audio during fusion (see the fuse logic).
    '''
    all_map_text2ids = []
    all_map_text2audio = []

    if not isinstance(results, list):
        results = [results]

    current_time_offset = 0.0  # time offset (seconds); each result corresponds to 30s
    history_audio_length = raw_audio.shape[-1] / 16000.0
    if history_audio_length <= 0:
        return np.zeros((0, 2), dtype=np.int64), np.zeros((0, 2), dtype=np.float64)
    print(f"history_audio : {history_audio_length}")

    input_text = processor(text=asr_text, audio=None, images=None, videos=None)
    input_ids = np.array(input_text["input_ids"][0])
    tokenizer = processor.tokenizer

    current_token_idx = 0
    accumulated_ids = []  # accumulated token ids, used to decode text and align with segments
    for result in results:
        full_text = result.get("text", "")
        segments_list = result.get("segments", [])
        if not full_text and not segments_list:
            current_time_offset += 30
            continue

        for seg in segments_list:
            seg_start = float(seg.get("start", 0.0)) + current_time_offset
            seg_end = float(seg.get("end", 0.0)) + current_time_offset
            # print(f"seg_start : {seg_start}, seg_end : {seg_end} \n")
            seg_text = (seg.get("text") or "").strip()
            # print(f"seg_text : {seg_text}")
            if not seg_text:
                continue
            start_token = current_token_idx
            found = False
            while current_token_idx < len(input_ids):
                accumulated_ids.append(int(input_ids[current_token_idx]))
                decoded = tokenizer.decode(accumulated_ids)
                # print(f"decode_accumulate: {decoded} \n")
                if seg_text in decoded or (decoded.strip() and seg_text in decoded.strip()):
                    end_token = current_token_idx
                    all_map_text2ids.append([start_token, end_token])
                    all_map_text2audio.append([seg_start, seg_end])
                    if decoded.strip() == seg_text or seg_text == decoded.strip():
                        accumulated_ids = []
                    else:
                        accumulated_ids = [accumulated_ids[-1]]
                    found = True
                    current_token_idx += 1
                    break
                current_token_idx += 1
            if not found:
                accumulated_ids = []

        current_time_offset += 30

    if not all_map_text2ids:
        return np.zeros((0, 2), dtype=np.int64), np.zeros((0, 2), dtype=np.float64)
    all_map_text2ids = np.array(all_map_text2ids, dtype=np.int64)
    all_map_text2audio = np.array(all_map_text2audio, dtype=np.float64)
    all_map_text2audio /= history_audio_length
    return all_map_text2ids, all_map_text2audio


def _filter_asr_result_by_threshold(result, threshold, filter_non_english=False):
    if threshold is None or "segments" not in result:
        return result

    def word_prob(w):
        return w.get("probability", w.get("prob", 1.0))

    def is_english_word(text: str) -> bool:
        """
        Allow only English words:
        - Iterate over characters; if a character is a letter but not ASCII a-z/A-Z, treat it as non-English (e.g. Russian, Korean, Japanese, etc.) and filter it out.
        - Punctuation, digits and other non-letter characters do not participate in language detection.
        """
        for ch in text:
            if ch.isalpha():
                # Is a letter but not an ASCII English letter -> filter out
                if not ("a" <= ch.lower() <= "z"):
                    return False
        return True

    new_segments = []
    new_text_parts = []
    for seg in result["segments"]:
        # print("no speech prob: ",seg['no_speech_prob'])
        words = seg.get("words", [])
        if not words:
            new_segments.append(seg)
            new_text_parts.append(seg.get("text", ""))
            continue
        kept = [
            w
            for w in words
            if word_prob(w) >= threshold
            and (
                not filter_non_english
                or is_english_word(w.get("word", ""))
            )
        ]
        seg = dict(seg)
        seg["words"] = kept
        seg["text"] = "".join(w.get("word", "") for w in kept)
        new_segments.append(seg)
        new_text_parts.append(seg["text"])
    result = dict(result)
    result["segments"] = new_segments
    result["text"] = "".join(new_text_parts)
    return result


def get_asr(model, audio_path, threshold=None, filter_non_english=False):
    """
    ASR transcription, optionally filtering low-confidence words by prob/probability.
    threshold: if provided, remove words with prob < threshold and update result['text']
    """
    result = model.transcribe(
        audio_path,
        word_timestamps=True,
        language="zh-CN",
    )
    return _filter_asr_result_by_threshold(
        result,
        threshold,
        filter_non_english=filter_non_english,
    )


def get_audio_spe_embedding(processor,model,device,audio_pad):
    if audio_pad is None:
        audio_pad = "<|audio_end|>\n<|audio_start|>"
    else:
        audio_pad = audio_pad
    input_text = processor(text = audio_pad, audio = None, images=None,videos=None)
    input_ids = torch.tensor(input_text['input_ids'], device=device)
    text_embedding = model.thinker.get_input_embeddings()(input_ids)
    return text_embedding
# def clean_text_for_alignment(text):
#     """
#     Clean text for alignment matching: remove punctuation, whitespace, newlines and other special characters, keep only English, digits, CJK.
#     Supports: English, digits, Chinese (一-鿿), Japanese kana (hiragana/katakana), Korean (Hangul syllables).
#     """
#     # English, digits, Chinese characters, Japanese hiragana, Japanese katakana, Korean syllables
#     cleaned = re.sub(
#         r'[^a-zA-Z0-9一-鿿぀-ゟ゠-ヿ가-힯]', '', text
#     )
#     cleaned = cleaned.lower()
#     return cleaned

def get_map(results, raw_audio, processor):
    '''
    Based on results and raw_audio, compute the position of each ASR word in the text embedding and the corresponding position in the audio embedding
    '''
    all_map_text2ids = []
    all_map_text2audio = []

    if not isinstance(results, list):
        results = [results]

    current_time_offset = 0  # time offset
    history_audio_length = raw_audio.shape[-1] / 16000
    print(f"history_audio : {history_audio_length}")
    for result in results:
        text = result['text']
        input_text = processor(text=text, audio=None, images=None, videos=None)
        input_ids = input_text['input_ids'][0]
        tokenizer = processor.tokenizer

        map_text2ids = []
        map_text2audio = []

        current_token_idx = 0
        accumulated_ids = []  # maintain an id list, more robust than concatenating text token by token (one char -> multiple tokens, etc.)

        for segment in result['segments']:
            for word in segment['words']:
                word_clean = word['word']
                start_token = current_token_idx
                if len(accumulated_ids) > 0:
                    found = word_clean in tokenizer.decode(accumulated_ids)
                else:
                    found = False
                while not found:
                    accumulated_ids.append(int(input_ids[current_token_idx]))
                    accumulated_clean = tokenizer.decode(accumulated_ids)
                    if word_clean in accumulated_clean:
                        found = True
                        end_token = current_token_idx
                        map_text2ids.append([start_token, end_token])
                        map_text2audio.append(
                            [word['start'] + current_time_offset, word['end'] + current_time_offset]
                        )
                        if word_clean == accumulated_clean:
                            accumulated_ids = []
                        else:
                            accumulated_ids = [accumulated_ids[-1]]
                    current_token_idx += 1

        current_time_offset += 30
        all_map_text2ids.extend(map_text2ids)
        all_map_text2audio.extend(map_text2audio)

    all_map_text2ids = np.array(all_map_text2ids)
    all_map_text2audio = np.array(all_map_text2audio)
    all_map_text2audio /= history_audio_length
    return all_map_text2ids, all_map_text2audio

def get_prompt(task_name, question, question_raw, content, options):
    """
    Construct the prompt based on the task name.
    Returns:
        system_prompts: list[dict], already formatted by role / content
        user_prompt: str, plain text without any extra formatting
    """
    # Convert task_name to lowercase and replace underscores with hyphens (unified format)
    task_name_lower = task_name.lower().replace("_", "-") if task_name else ""

    system_prompts: List[Dict[str, Any]] = []
    user_prompt: str = ""

    if task_name_lower == "race":
        system_prompts = [
            {
                "role": "system",
                "content": [
                    {
                        "type": "text",
                        "text": "Listen to this audio of a passage being read aloud, then answer the multiple-choice question based solely on the information from the audio.",
                    }
                ],
            }
        ]
        user_prompt = question

    elif task_name_lower == "gtzan":
        system_prompts = [
            {
                "role": "system",
                "content": [
                    {
                        "type": "text",
                        "text": "You are a helpful assistant that analyzes music audio to identify genres. Please listen to the audio carefully and classify the music genre.",
                    }
                ],
            }
        ]
        user_prompt = (
            f"Listen to this audio segment and identify the music genre based on what you hear. "
            f"{options} Respond with only the letter of your answer (A, B, C, or D)."
        )

    elif task_name_lower == "desed":
        system_prompts = [
            {
                "role": "system",
                "content": [
                    {
                        "type": "text",
                        "text": "You are a helpful assistant that analyzes audio to detect and classify sound events. Please listen carefully and select the most appropriate answer from the given choices. ",
                    }
                ],
            }
        ]
        user_prompt = (
            f"Please listen to the audio and select the correct answer. "
            f"Reply with only the letter (A, B, C, or D). question : {question_raw}, options: {options}"
        )

    elif task_name_lower == "had":
        system_prompts = [
            {
                "role": "system",
                "content": [
                    {
                        "type": "text",
                        "text": "You are a helpful assistant that analyzes audio to detect authenticity. Please listen to the audio carefully and determine if it is real or contains synthetic/fake content.",
                    }
                ],
            }
        ]
        user_prompt = f"{question_raw}. {options}.\n Respond with only the letter of your answer (A or B)."

    elif task_name_lower == "slue":
        system_prompts = [
            {
                "role": "system",
                "content": [
                    {
                        "type": "text",
                        "text": "You are a helpful assistant that analyzes audio to answer questions about named entities. Please listen to the audio and select the correct answer. Reply with only the letter (A, B, C, or D).",
                    }
                ],
            }
        ]
        user_prompt = f"{question_raw}. {options}.\n"

    elif task_name_lower == "tau":
        system_prompts = [
            {
                "role": "system",
                "content": [
                    {
                        "type": "text",
                        "text": "You are a helpful assistant that analyzes urban soundscape audio to identify acoustic scenes. Please listen to the audio carefully and classify the scene type.",
                    }
                ],
            }
        ]
        user_prompt = (
            f"Listen to this audio and identify the acoustic scene. "
            f"Choose the most appropriate option. {options}.\n "
            f"Respond with only the letter of your answer (A, B, C, or D)."
        )

    elif task_name_lower == "voxceleb-gender":  # VoxCeleb-Gender
        system_prompts = [
            {
                "role": "system",
                "content": [
                    {
                        "type": "text",
                        "text": "You are a helpful assistant that analyzes audio to identify speaker characteristics. Please Listen to this audio and identify the speaker's gender.",
                    }
                ],
            }
        ]
        user_prompt = "\n Is this a male or female voice? If it is a male, answer 'a'. If it is a female, answer 'b'. Answer with only 'a' or 'b'."

    elif task_name_lower == "vesus":  # VESUS
        system_prompts = [
            {
                "role": "system",
                "content": [
                    {
                        "type": "text",
                        "text": "You are a helpful assistant that analyzes audio to answer questions about emotions. Please listen to the audio carefully and select the correct answer.",
                    }
                ],
            }
        ]
        user_prompt = f"{question} \n {options} \n please select the correct answer(A, B, C or D). "

    elif task_name_lower == "voxceleb-age":  # VoxCeleb-Age
        system_prompts = [
            {
                "role": "system",
                "content": [
                    {
                        "type": "text",
                        "text": "You are a helpful assistant that analyzes speaker demographics. Please listen to this audio and identify the speaker's age group. "
                                "Choose the most appropriate option: (a) Young Adult (18-30), (b) Early Career (31-40), "
                                "(c) Mid Career (41-50), (d) Senior (51-70), (e) Elderly (71+). "
                                "Answer with only the letter (a, b, c, d, or e).",
                    }
                ],
            }
        ]
        user_prompt = f"Please select the correct answer (A, B, C, D, or E). "

    else:
        # Default case, to avoid errors when task_name is not covered
        system_prompts = [
            {
                "role": "system",
                "content": [
                    {
                        "type": "text",
                        "text": "You are a helpful audio QA assistant.",
                    }
                ],
            }
        ]
        user_prompt = question

    return system_prompts, user_prompt


class FirstTokenStreamer:
    """Streamer for measuring first token generation time and throughput"""
    def __init__(self, skip_prompt: bool = True):
        self.skip_prompt = skip_prompt
        self.first_token_time = None
        self.start_time = None
        self.end_time = None
        self.next_tokens_are_prompt = True
        self.generated_tokens_count = 0

    def put(self, value):
        """Receive a generated token"""
        if len(value.shape) > 1 and value.shape[0] > 1:
            raise ValueError("FirstTokenStreamer only supports batch size 1")
        elif len(value.shape) > 1:
            value = value[0]

        if self.skip_prompt and self.next_tokens_are_prompt:
            self.next_tokens_are_prompt = False
            return

        # Record the time of the first newly generated token
        if self.first_token_time is None and self.start_time is not None:
            self.first_token_time = time.time() - self.start_time

        # Count the number of generated tokens
        if isinstance(value, torch.Tensor):
            self.generated_tokens_count += value.numel()
        elif isinstance(value, (list, tuple)):
            self.generated_tokens_count += len(value)
        else:
            self.generated_tokens_count += 1

    def end(self):
        """Generation finished, record end time"""
        self.end_time = time.time()

    def reset(self):
        """Reset the timer"""
        self.start_time = time.time()
        self.end_time = None
        self.first_token_time = None
        self.next_tokens_are_prompt = True
        self.generated_tokens_count = 0

    def get_tokens_per_second(self):
        """Compute token throughput (tokens per second)"""
        if self.start_time is None or self.end_time is None:
            return None
        total_time = self.end_time - self.start_time
        if total_time <= 0 or self.generated_tokens_count == 0:
            return None
        return round(self.generated_tokens_count / total_time, 2)


# ---------------------------------------------------------------------------
# White noise injection
# ---------------------------------------------------------------------------

def add_white_noise(audio: np.ndarray, snr_db: float = 20.0) -> np.ndarray:
    """
    Add white noise to an audio signal (Additive White Gaussian Noise, AWGN).

    Args:
        audio  : numpy array, float32, 16 kHz raw audio (1-D)
        snr_db : signal-to-noise ratio (dB); the larger the value, the smaller the noise;
                 default 20 dB (mild noise).
                 Common reference values:
                   - 30+ dB : almost imperceptible
                   - 20 dB  : mild noise (default)
                   - 10 dB  : noticeable noise
                   - 0  dB  : signal and noise equally strong, hard to recognize

    Returns:
        noisy_audio: numpy array after noise is added (float32, same shape as input)
    """
    audio = audio.astype(np.float32)
    signal_power = np.mean(audio ** 2)
    if signal_power == 0:
        return audio  # silence, return directly
    noise_power = signal_power / (10 ** (snr_db / 10.0))
    noise_std = np.sqrt(noise_power)
    noise = np.random.randn(*audio.shape).astype(np.float32) * noise_std
    noisy_audio = audio + noise
    noisy_audio = np.clip(noisy_audio, -1.0, 1.0)
    return noisy_audio


# ---------------------------------------------------------------------------

def _calculate_audio_duration(audio, sampling_rate: int = 16000) -> float:
    if isinstance(audio, dict):
        if 'array' in audio and 'sampling_rate' in audio:
            audio_array = audio['array']
            sampling_rate = audio['sampling_rate']
            if isinstance(audio_array, (np.ndarray, torch.Tensor)):
                return len(audio_array) / sampling_rate
            elif isinstance(audio_array, list):
                return len(audio_array) / sampling_rate
    elif isinstance(audio, np.ndarray):
        return len(audio) / sampling_rate
    else:
        raise ValueError(f"Unsupported audio type: {type(audio)}")
    return 0.0

def get_asr2(model, audio_path, threshold=0.8, filter_non_english=False):
    # Support passing in a path (str) or an already-loaded numpy array
    if isinstance(audio_path, np.ndarray):
        raw_audio = audio_path
    else:
        raw_audio, sr = librosa.load(audio_path, sr=16000)
    str = ""
    if len(raw_audio.shape) > 1:
        raw_audio = raw_audio.flatten()
    audio_float32 = raw_audio.astype(np.float32)
    chunk_size = 16000 * 30
    total_length = len(audio_float32)
    results = []
    for start_idx in range(0, total_length, chunk_size):
        end_idx = min(start_idx + chunk_size, total_length)
        chunk_audio = audio_float32[start_idx:end_idx]
        if len(chunk_audio) < 16000:
            continue
        audio_tensor = torch.from_numpy(chunk_audio)
        audio_tensor = pad_or_trim(audio_tensor)
        result = model.transcribe(
            audio_tensor,
            word_timestamps=True,
            # language="zh-CN"
        )
        result = _filter_asr_result_by_threshold(
            result,
            threshold,
            filter_non_english=filter_non_english,
        )
        str += result["text"]
        results.append(result)
    return str, results

def get_current_memory_gb(devices=None):
    """Get GPU memory usage (GB)

    Args:
        devices: optional, the device(s) to query. Can be:
            - None: sum over all GPUs by default
            - int: a single device index, e.g. 0, 1, 2
            - List[int]: a list of device indices, e.g. [0, 1, 2]

    Returns:
        Sum of memory usage over the specified devices (GB)
    """
    if devices is None:
        # By default return the sum over all GPUs
        devices = list(range(torch.cuda.device_count()))
    elif isinstance(devices, int):
        # Single device, convert to list
        devices = [devices]
    # If devices is already a list, use it directly

    total_memory = 0
    for device_id in devices:
        total_memory += torch.cuda.memory_allocated(device=device_id)
    return round(total_memory / (1024 ** 3), 4)


def get_max_memory_gb(devices=None):
    """Get the maximum GPU memory usage (GB)

    Args:
        devices: optional, the device(s) to query. Can be:
            - None: sum over all GPUs by default
            - int: a single device index, e.g. 0, 1, 2
            - List[int]: a list of device indices, e.g. [0, 1, 2]

    Returns:
        Sum of maximum memory usage over the specified devices (GB)
    """
    if devices is None:
        # By default return the sum over all GPUs
        devices = list(range(torch.cuda.device_count()))
    elif isinstance(devices, int):
        # Single device, convert to list
        devices = [devices]
    # If devices is already a list, use it directly

    total_memory = 0
    for device_id in devices:
        total_memory += torch.cuda.max_memory_allocated(device=device_id)
    return round(total_memory / (1024 ** 3), 4)


def build_history_for_session(content_ds, session_id: str, max_duration: float = None) -> List[Dict[str, Any]]:
    history_turns = []

    for item in content_ds:
        if str(item.get("session_id")) == str(session_id):
            history_turns.append(item)

    if max_duration is None:
        return history_turns

    # Compute total duration
    total_duration = sum(_calculate_audio_duration(item['audio']['array'], 16000) for item in history_turns)

    # If total duration is less than or equal to max_duration, return all
    if total_duration <= max_duration:
        return history_turns

    # Accumulate from the end to find the start index
    start_idx = len(history_turns) - 1
    accumulated_duration = 0.0

    while start_idx >= 0:
        turn_duration = _calculate_audio_duration(history_turns[start_idx]['audio']['array'], 16000)
        turn_duration += _calculate_audio_duration(history_turns[start_idx - 1]['audio']['array'], 16000)
        if accumulated_duration + turn_duration > max_duration:
            break
        accumulated_duration += turn_duration
        start_idx -= 2

    selected_idx = max(0, start_idx + 1)
    return history_turns[selected_idx:]


def format_history_item(item) -> Dict[str, Any]:
    role = item.get("speaker") or item.get("role", "user")
    # Normalize role: map 'human' to 'user', plus other possible mappings
    role_mapping = {
        "human": "user",
        "Human": "user",
        "HUMAN": "user",
        "assistant": "assistant",
        "Assistant": "assistant",
        "ASSISTANT": "assistant",
    }
    role = role_mapping.get(role, role if role in ["user", "assistant", "system"] else "user")
    audio = item['audio']['array']
    return {"role": role, "content": [{"type": "audio", "audio": audio}]}


def format_options(options: str) -> str:
    """
    Format |-separated options into A/B/C/D format

    Args:
        options: a |-separated option string, e.g. "option1 | option2 | option3 | option4"

    Returns:
        Formatted option string, e.g. "A: option1\nB: option2\nC: option3\nD: option4"
    """
    if not options or not isinstance(options, str):
        return ""

    # Split options by |
    option_list = [opt.strip() for opt in options.split('|')]

    # Filter out empty options
    option_list = [opt for opt in option_list if opt]

    # Format into A/B/C/D format
    formatted_options = []
    labels = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H']  # Support up to 8 options

    for i, option in enumerate(option_list):
        if i < len(labels):
            formatted_options.append(f"{labels[i]}: {option}")
        else:
            # If more than 8 options, use numbers
            formatted_options.append(f"{i+1}: {option}")

    return "\n".join(formatted_options)


@torch.no_grad()
def qa_generate(
    model,
    whisper_model,
    processor,
    question,
    content,  # audio_path or numpy array
    options,
    past_kv=None,
    input_mode="audio",
    use_audio_in_video=False,
    max_new_tokens: int = 256,
    streamer=None,
    task_name = None,
    text_only = False,
    asr_thresold = 0.75,
    noise_snr_db=None,
):
    # Load the audio first
    content_audio, sc = librosa.load(content, sr=16000)
    if len(content_audio.shape) > 1:
        content_audio = content_audio.flatten()
    # Add white noise (optional): both ASR and the model use the noised audio
    if noise_snr_db is not None:
        content_audio = add_white_noise(content_audio, snr_db=noise_snr_db)
        print(f"[noise] added white noise at SNR={noise_snr_db} dB")
    # Pass the noised numpy array to ASR
    asr_text, asr_results = get_asr2(
        whisper_model,
        content_audio,
        asr_thresold,
        filter_non_english=False,
    )
    print("asr text: \n", asr_text)
    formatted_options = format_options(options)
    question_raw = question
    question = (
        question
        + "\n\nPlease choose one from the following options:\n"
        + formatted_options
        + "Respond with only the letter of your answer (A, B, C, or D)"
    )

    system_prompts, user_prompt = get_prompt(
        task_name, question, question_raw, asr_text, formatted_options
    )

    text_system = processor.apply_chat_template(system_prompts, add_generation_prompt=False, tokenize=False)
    text_system += "\n<|im_start|>user\n<|audio_start|>"
    text_user = "\n" + user_prompt
    text_user = "<|audio_end|>" + text_user + "\n Please answer the question after brief consideration, and keep your thought process extremely concise. "
    text_user += "<|im_end|>\n|im_start|>assistant\n"

    # Get the lengths of the front and back parts here
    text_system_len = processor(text = text_system, audio = None, images=None,videos=None)
    text_system_len = len(text_system_len['input_ids'][0])
    text_user_len = processor(text = text_user, audio = None, images=None,videos=None)
    text_user_len = len(text_user_len['input_ids'][0])

    text_all = text_system + asr_text + text_user

    print("text_all : \n", text_all)

    conv_audio = [{"role" : "user",  "content" : [{"type" : "audio", "audio": content_audio}]}]
    audio,_,_ = process_mm_info(conv_audio, use_audio_in_video = False)

    audio_input = processor(text = text_user, audio = audio, images=None,videos=None)
    text_input = processor(text = text_all, audio = None, images=None,videos=None)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    input_ids = torch.tensor(text_input['input_ids'], device=device)
    text_embedding = model.thinker.get_input_embeddings()(input_ids)

    audio_embedding = model.thinker.get_audio_features(
                input_features=audio_input['input_features'].to(device=device, dtype=model.dtype),
                feature_attention_mask=audio_input['feature_attention_mask'].to(device),
            )

    all_map_text2ids, all_map_text2audio = get_map_seg(asr_results, asr_text, content_audio, processor)
    all_map_text2ids = all_map_text2ids + text_system_len
    print(all_map_text2ids)
    if text_only:
        fusion_embeddings = text_embedding
        seq_length = text_embedding.shape[1]
        text_input['input_ids'] = input_ids
    else:
        fused_audio = fuse_text_audio_embeddings_interleave(
            text_embedding,
            audio_embedding,
            all_map_text2ids=all_map_text2ids,
            all_map_text2audio=all_map_text2audio,
            processor=processor,
            model=model,
            device=device,
        ).to(device)
        audio_seq_len = fused_audio.shape[1]
        text_seq_len = text_embedding.shape[1]
        asr_token_len = text_seq_len - text_system_len - text_user_len
        asr_token_len = max(0, asr_token_len)
        # Full sequence = [system embeds] + [fused audio] + [user embeds]
        fusion_embeddings = torch.cat(
            [
                text_embedding[:, :text_system_len],
                fused_audio,
                text_embedding[:, -text_user_len :],
            ],
            dim=1,
        )
        # print(processor.tokenizer.decode())
        seq_length = text_system_len + audio_seq_len + text_user_len
        # The middle ASR segment in input_ids is padded with placeholders, matching the audio length
        pad_id = (
            processor.tokenizer.pad_token_id
            if processor.tokenizer.pad_token_id is not None
            else getattr(processor.tokenizer, "eos_token_id", 0) or 0
        )
        audio_placeholder = torch.full(
            (1, audio_seq_len), pad_id, dtype=input_ids.dtype, device=device
        )
        input_ids = torch.cat(
            [
                input_ids[:, :text_system_len],
                audio_placeholder,
                input_ids[:, text_system_len + asr_token_len :],
            ],
            dim=1,
        )
        text_input['input_ids'] = input_ids

    # Create attention_mask based on the compressed sequence length
    if past_kv is not None:
        cached_length = past_kv.get_seq_length()
        text_input["attention_mask"] = torch.ones(
            1, cached_length + seq_length, dtype=torch.long, device=device
        )
    else:
        cached_length = 0
        text_input["attention_mask"] = torch.ones(
            1, seq_length, dtype=torch.long, device=device
        )

    text_input["abs_cache_position"] = torch.arange(0, seq_length, device=device)
    text_input["cache_position"] = torch.arange(
        cached_length, cached_length + seq_length, device=device
    )
    text_input["image_grid_thw"] = None
    text_input["video_grid_thw"] = None
    text_input['inputs_embeds'] = fusion_embeddings

    print("fusion embeddings: \n", fusion_embeddings.shape)


    generate_kwargs = {
        **text_input,
        "use_cache": True,
        "past_key_values": past_kv,
        "return_dict_in_generate": True,
        "thinker_return_dict_in_generate": True,
        "thinker_max_new_tokens": max_new_tokens,
        "use_audio_in_video": use_audio_in_video,
        "return_audio": False,  # explicitly control whether to generate audio
    }

    if streamer is not None:
        streamer.reset()
        generate_kwargs["streamer"] = streamer

    thinker_result, audio = model.generate(**generate_kwargs)

    input_length = text_input["input_ids"].shape[1]
    answer_ids = thinker_result.sequences[:,input_length:]
    # Debug info: inspect input and output lengths
    if past_kv is not None:
        cached_length = past_kv.get_seq_length() if hasattr(past_kv, 'get_seq_length') else (past_kv[0][0].shape[-2] if past_kv and len(past_kv) > 0 and len(past_kv[0]) > 0 else 0)
        print(f"Debug: cached_length={cached_length}, input_length={input_length}, sequences_length={thinker_result.sequences.shape[1]}, answer_length={answer_ids.shape[1]}")

    answer = processor.batch_decode(
        answer_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False
    )[0]

    first_token_time = streamer.first_token_time if streamer is not None else None
    tokens_per_second = streamer.get_tokens_per_second() if streamer is not None else None
    return answer, thinker_result.past_key_values, first_token_time, tokens_per_second


def main(args):
    if args.visible_devices:
        os.environ["CUDA_VISIBLE_DEVICES"] = args.visible_devices

    max_mem = {i: args.gpu_mem for i in range(torch.cuda.device_count())}
    max_mem["cpu"] = args.cpu_mem

    from transformers import Qwen3OmniMoeConfig
    config = Qwen3OmniMoeConfig.from_pretrained(args.model_path)
    if args.kv_compression == "h2o":
        print("using kv compression")
        config.heavy_budget = args.heavy_budget
        config.recent_budget = args.recent_budget
        if hasattr(config, 'thinker_config'):
            config.thinker_config.heavy_budget = config.heavy_budget
            config.thinker_config.recent_budget = config.recent_budget
        model = Audio2text_KV_Cache.from_pretrained(
            args.model_path,
            config=config,
            dtype="auto",
            device_map="auto",
            max_memory=max_mem,
            attn_implementation="sdpa",
        )
    elif args.kv_compression == "seg":
        print("using kv seg segment compression")
        config.heavy_budget = args.heavy_budget
        config.recent_budget = args.recent_budget
        if hasattr(config, 'thinker_config'):
            config.thinker_config.heavy_budget = config.heavy_budget
            config.thinker_config.recent_budget = config.recent_budget
        model = Audio2text_KV_Cache_Seg.from_pretrained(
            args.model_path,
            config=config,
            dtype="auto",
            device_map="auto",
            max_memory=max_mem,
            attn_implementation="sdpa",
        )
    elif args.kv_compression == "delay":
        print("using kv delay compression")
        config.heavy_budget = args.heavy_budget
        config.recent_budget = args.recent_budget
        if hasattr(config, 'thinker_config'):
            config.thinker_config.heavy_budget = config.heavy_budget
            config.thinker_config.recent_budget = config.recent_budget
        model = Audio2text_KV_Cache_Delay.from_pretrained(
            args.model_path,
            config=config,
            dtype="auto",
            device_map="auto",
            max_memory=max_mem,
            attn_implementation="sdpa",
        )
    else:
        model = EmbedAudio2Text.from_pretrained(
        args.model_path,
        config=config,
        dtype="auto",
        device_map="auto",
        max_memory=max_mem,
        attn_implementation="sdpa",
    )
    whisper_model = whisper.load_model(args.whisper_path)
    processor = MyQwen3OmniMoeProcessor.from_pretrained(args.model_path)

    csv_path = "/mnt/dolphinfs/hdd_pool/docker/user/hadoop-fsprisk/telemarketing/jiawenxu02/KVCompression/Qwen3omni/AudioMarathon/test.csv"
    datasets = pd.read_csv(csv_path)
    datasets = datasets[datasets['dataset_name'] == args.task_name]
    print("all qa samples: ", len(datasets))

    out_f = open(args.output_jsonl, "a", encoding="utf-8")
    initial_model_memory_gb = get_current_memory_gb()

    # Compute the target number of samples: max_samples or the maximum available from start_idx
    total_available = len(datasets) - args.start_idx
    target_samples = min(args.max_samples, total_available)
    processed_count = 0  # number of actually processed samples (those whose audio file exists)

    for idx,  (_, sample) in enumerate(datasets.iterrows()):
        if idx < args.start_idx:
            continue
        # Stop if enough samples have been processed
        if processed_count >= target_samples:
            break

        question = sample['question']
        audio_path = sample['audio_path']
        options = sample['options']
        answer = sample['answer']
        duration = sample['duration']

        audio_path = os.path.join(args.audio_dir, audio_path)

        # Check whether the audio file exists; skip if it does not
        if not os.path.exists(audio_path):
            print(f"Warning: Audio file not found at index {idx}, skipping: {audio_path}")
            continue

        print(f"testing on sample {idx} (processed: {processed_count + 1}/{target_samples})")
        history_total_duration = 0
        # Record memory before generation
        after_data_memory_gb = get_current_memory_gb()
        mem_before = get_current_memory_gb()

        if hasattr(model, 'reset_kv_cache_scores'):
            model.reset_kv_cache_scores()

        streamer = FirstTokenStreamer(skip_prompt=True)
        print("question: ", question)
        model_output, past_kv, first_token_time, tokens_per_second = qa_generate(
            model=model,
            whisper_model = whisper_model,
            processor=processor,
            question=question,
            content = audio_path,
            options = options,
            input_mode="audio",
            use_audio_in_video=False,
            max_new_tokens=args.max_new_tokens,
            streamer=streamer,
            task_name = args.task_name,
            text_only = args.text_only,
            asr_thresold = args.asr_thresold,
            noise_snr_db=args.noise_snr_db,
        )
        # Compute past_kv length (with exception handling added)
        try:
            if past_kv is not None:
                if hasattr(past_kv, 'get_seq_length'):
                    past_kv_length = past_kv.get_seq_length()
                else:
                    past_kv_length = past_kv[0][0].shape[-2] if past_kv and len(past_kv) > 0 and len(past_kv[0]) > 0 else 0
            else:
                past_kv_length = 0
            print(f"past_kv_length: {past_kv_length}")
        except Exception as e:
            print(f"Error calculating past_kv_length: {e}")
            past_kv_length = 0

        # Record memory after generation
        mem_after = get_current_memory_gb()
        max_generate_memory_gb = max(mem_after, mem_before, get_max_memory_gb())

        out = {
            "question": question,
            "model_output": model_output,
            "correct_answer": answer,
            # "history_duration": history_duration,
            "options": options if options else [],
            "initial_model_memory_gb": initial_model_memory_gb,
            "after_data_memory_gb": after_data_memory_gb,
            "max_generate_memory_gb": max_generate_memory_gb,
            "first_token_time": first_token_time,
            "tokens_per_second": tokens_per_second,
            "past_kv_length" : past_kv_length
        }

        out_f.write(json.dumps(out, ensure_ascii=False) + "\n")
        out_f.flush()  # flush immediately after each write to ensure real-time disk write
        processed_count += 1  # number of successfully processed samples +1
        print(f"sample: {idx}, output has written to jsonl. (processed: {processed_count}/{target_samples})\n")

    out_f.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, default=os.environ.get("VOXZIP_MODEL_PATH", "Qwen3-Omni-30B-A3B-Instruct"))
    parser.add_argument("--whisper_path", type=str, default=os.environ.get("VOXZIP_WHISPER_WEIGHT", "/mnt/dolphinfs/hdd_pool/docker/user/hadoop-fsprisk/telemarketing/jiawenxu02/KVCompression/Qwen3omni/weights/large-v3-turbo.pt"))
    parser.add_argument("--output_jsonl", type=str, default=os.environ.get("VOXZIP_OUTPUT_DIR", "/mnt/dolphinfs/hdd_pool/docker/user/hadoop-fsprisk/telemarketing/jiawenxu02/KVCompression/Qwen3omni/results/AudioMarathon/audio2text_seg/15/SLUE_kvseg_delay_15%_70_380.jsonl"))
    parser.add_argument("--max_samples", type=int, default=500, help="maximum number of samples to process")
    parser.add_argument("--start_idx", type=int, default=0, help="index of the QA sample to start testing from (0-based)")
    parser.add_argument("--visible_devices", type=str, default="4,5")
    parser.add_argument("--gpu_mem", type=str, default="80GiB")
    parser.add_argument("--cpu_mem", type=str, default="64GiB")
    parser.add_argument("--build_history",default=True, action="store_true", help="whether to warm up the KV cache turn by turn")
    parser.add_argument("--max_new_tokens", type=int, default=5000, help="maximum number of new tokens during generation")
    parser.add_argument("--max_duration", type=float, default=None, help="maximum history audio duration (seconds), filtered from the end")
    parser.add_argument("--task_name", type=str, default="SLUE", help="task name")
    parser.add_argument("--audio_dir", type=str, default=os.environ.get("VOXZIP_AUDIOMARATHON_DATA", "/mnt/dolphinfs/hdd_pool/docker/user/hadoop-fsprisk/telemarketing/jiawenxu02/KVCompression/Qwen3omni/AudioMarathon"), help="audio folder")
    parser.add_argument("--text_only", default=False, help="whether to fuse audio-text embedding")
    parser.add_argument("--asr_thresold", type=float, default=0.7)
    parser.add_argument("--kv_compression",default="delay", help="whether to enable kv compression")
    parser.add_argument("--heavy_budget",type=int, default=380)
    parser.add_argument("--recent_budget",type=int, default=70)
    parser.add_argument("--noise_snr_db",        type=float, default=None,
                        help="SNR (dB) of the white noise added to the audio. "
                             "If not passed, no noise is added; 20 dB is mild noise (default recommended), "
                             "10 dB is noticeable noise, 0 dB means signal and noise equally strong")

    args = parser.parse_args()

    main(args)

