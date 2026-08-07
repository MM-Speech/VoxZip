import argparse
import array
import copy
import json
import os
import time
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
from kv_compression.embedding_compression.audio2text_kv_cache_delay import Audio2text_KV_Cache_Delay
# ---------------------------------------------------------------------------
# White noise addition
# ---------------------------------------------------------------------------

def add_white_noise(audio: np.ndarray, snr_db: float = 20.0) -> np.ndarray:
    """
    Add white noise to the audio signal (additive Gaussian white noise, AWGN).

    Args:
        audio  : numpy array, float32, 16 kHz raw audio (1-D)
        snr_db : signal-to-noise ratio (dB); the larger the value, the smaller the
                 noise; default 20 dB (light noise).
                 Common reference values:
                   - 30+ dB : almost imperceptible
                   - 20 dB  : light noise (default)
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

def fused_average_audio2text(text_embedding, audio_embedding, special_start=0, special_end=0):
    """
    Fuse audio embedding into text embedding, segment-aligned local fusion.

    Args:
        text_embedding: (1, text_seq_len, hidden)
        audio_embedding: (audio_seq_len, hidden) or (1, audio_seq_len, hidden)

    Returns:
        fused_embedding: (1, text_seq_len, hidden)
    """
    if audio_embedding.dim() == 2:
        audio_embedding = audio_embedding.unsqueeze(0)  # (1, audio_seq_len, hidden)

    batch_size, text_seq_len, hidden = text_embedding.shape
    _, audio_seq_len, _ = audio_embedding.shape

    actual_text_len = text_seq_len - special_start - special_end

    if actual_text_len <= 0:
        print("asr failed, text length is 0")
        return audio_embedding

    fused_embedding = text_embedding.clone()

    if audio_seq_len < actual_text_len:
        print("audio_seq_len < actual_text_len, added the embedding directly")
        fused_embedding[:, special_start:special_start+audio_seq_len, :] += audio_embedding
    else:
        n = audio_seq_len // actual_text_len
        remainder = audio_seq_len % actual_text_len

        if remainder == 0:
            audio_reshaped = audio_embedding.reshape(batch_size, actual_text_len, n, hidden)
            audio_mean = audio_reshaped.mean(dim=2)  # (1, actual_text_len, hidden)
        else:
            audio_mean_list = []
            start_idx = 0

            for i in range(actual_text_len):
                current_n = n + 1 if i < remainder else n
                end_idx = start_idx + current_n

                audio_slice = audio_embedding[:, start_idx:end_idx, :]
                audio_mean_slice = audio_slice.mean(dim=1, keepdim=True)
                audio_mean_list.append(audio_mean_slice)

                start_idx = end_idx

            audio_mean = torch.cat(audio_mean_list, dim=1)  # (1, actual_text_len, hidden)

        fused_embedding[:, special_start:text_seq_len-special_end, :] +=  audio_mean

    return fused_embedding


def fuse_text_audio_embeddings_interleave(
    text_embedding,
    audio_embedding,
    all_map_text2ids=None,
    all_map_text2audio=None,
    device=None,
):
    """
    Segment-aligned interleave fusion at ASR segment granularity.
    - Audio ranges with corresponding text: the N frames in that segment are evenly
      split into num_text groups, each group's mean is added to the corresponding text.
    - Audio ranges without text (> 128 frames): inserted directly as pure audio in
      the middle of the sequence.

    Args:
        text_embedding: (1, text_seq_len, hidden)
        audio_embedding: (audio_seq_len, hidden) or (1, audio_seq_len, hidden)
        all_map_text2ids: (N, 2) each row [start_token, end_token] inclusive on both ends
        all_map_text2audio: (N, 2) each row [start_time, end_time] normalized to [0,1]

    Returns:
        fused_embedding: (1, total_len, hidden)
    """
    if audio_embedding.dim() == 2:
        audio_embedding = audio_embedding.unsqueeze(0)
    batch_size, text_seq_len, hidden = text_embedding.shape
    _, audio_seq_len, _ = audio_embedding.shape
    device = device or text_embedding.device
    dtype = text_embedding.dtype

    # No map: the whole segment is pure audio (original order preserved)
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
        start_a = int(start_t * audio_seq_len)
        end_a = int(end_t * audio_seq_len)
        num_text = end_id - start_id + 1
        if num_text <= 0 or end_a <= start_a:
            continue
        segments.append((start_a, end_a, start_id, end_id))

    parts = []
    prev_end = 0
    for start_a, end_a, start_id, end_id in segments:
        if prev_end < start_a:
            print(f"start : {start_a},prev_end : {prev_end} \n")
            if start_a - prev_end > 8:
                parts.append(audio_embedding[:, prev_end:start_a, :])
            else:
                start_a = prev_end

        num_text = end_id - start_id + 1
        print(f"start_a : {start_a},end_a : {end_a} \n")
        parts.append(fused_average_audio2text(
            text_embedding[:, start_id:end_id, :],
            audio_embedding[:, start_a:end_a, :]
        ))
        prev_end = end_a

    if prev_end < audio_seq_len and audio_seq_len - prev_end > 8:
        parts.append(audio_embedding[:, prev_end:audio_seq_len, :])

    fused_embedding = torch.cat(parts, dim=1).to(device=device, dtype=dtype)
    print("fused_embedding : ", fused_embedding.shape)
    print("text_embedding : ", text_embedding.shape)
    return fused_embedding

def _filter_asr_result_by_threshold(result, threshold, filter_non_english=False):
    if threshold is None or "segments" not in result:
        return result

    def word_prob(w):
        return w.get("probability", w.get("prob", 1.0))

    def is_english_word(text: str) -> bool:
        for ch in text:
            if ch.isalpha():
                if not ("a" <= ch.lower() <= "z"):
                    return False
        return True

    new_segments = []
    new_text_parts = []
    for seg in result["segments"]:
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


def get_asr_result(model, raw_audio, threshold=0.8, filter_non_english=False):
    """
    Use the Whisper model to obtain the ASR text result of the audio (with segment timestamps).

    Args:
        model: Whisper model
        audio_path: audio file path
        threshold: word confidence filtering threshold
        filter_non_english: whether to filter non-English words

    Returns:
        asr_text: str, concatenated ASR text
        results: List[dict], transcribe result of each 30s chunk (including segments)
    """
    # raw_audio, sr = librosa.load(audio_path, sr=16000)
    if len(raw_audio.shape) > 1:
        raw_audio = raw_audio.flatten()

    audio_float32 = raw_audio.astype(np.float32)
    chunk_size = 16000 * 30
    total_length = len(audio_float32)

    asr_text = ""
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
        )
        result = _filter_asr_result_by_threshold(
            result,
            threshold,
            filter_non_english=filter_non_english,
        )
        asr_text += result["text"]
        results.append(result)

    return asr_text, results


def get_map_seg(results, asr_text, raw_audio, processor):
    """
    Segment-granularity alignment: based on results and raw_audio, compute the token
    interval in the text embedding and the corresponding audio time interval for each segment.
    """
    all_map_text2ids = []
    all_map_text2audio = []

    if not isinstance(results, list):
        results = [results]

    current_time_offset = 0.0
    history_audio_length = raw_audio.shape[-1] / 16000.0
    if history_audio_length <= 0:
        return np.zeros((0, 2), dtype=np.int64), np.zeros((0, 2), dtype=np.float64)
    print(f"history_audio : {history_audio_length}")

    input_text = processor(text=asr_text, audio=None, images=None, videos=None)
    input_ids = np.array(input_text["input_ids"][0])
    tokenizer = processor.tokenizer

    current_token_idx = 0
    accumulated_ids = []
    for result in results:
        full_text = result.get("text", "")
        segments_list = result.get("segments", [])
        if not full_text and not segments_list:
            current_time_offset += 30
            continue

        for seg in segments_list:
            seg_start = float(seg.get("start", 0.0)) + current_time_offset
            seg_end = float(seg.get("end", 0.0)) + current_time_offset
            seg_text = (seg.get("text") or "").strip()
            if not seg_text:
                continue
            start_token = current_token_idx
            found = False
            while current_token_idx < len(input_ids):
                accumulated_ids.append(int(input_ids[current_token_idx]))
                decoded = tokenizer.decode(accumulated_ids)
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

def get_prompt( question, options):
    """
    Build the prompt based on the task name.
    Returns:
        system_prompts: list[dict], already formatted by role / content
        user_prompt: str, plain text without any extra formatting
    """
    # Use a unified simple system prompt
    system_prompts = [
        {
            "role": "system",
            "content": [
                {
                    "type": "text",
                    "text": "You are a helpful audio QA assistant. Please listen to the audio and answer the multiple-choice question by selecting one of the given choices.",
                }
            ],
        }
    ]

    # Build user prompt, including question and valid options
    # options is already the formatted option string, including A/B/C/D labels
    user_prompt = f"{question}\n\n{options}\n\nPlease respond with only the letter of your answer (A, B, C, or D)."

    return system_prompts, user_prompt


class FirstTokenStreamer:
    """Streamer for measuring first-token generation time and throughput"""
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

def get_current_memory_gb(devices=None):
    """Get GPU memory usage (GB).

    Args:
        devices: optional, the device(s) to query. Can be:
            - None: sum over all GPUs by default
            - int: a single device index, e.g. 0, 1, 2
            - List[int]: a list of device indices, e.g. [0, 1, 2]

    Returns:
        Sum of memory usage over the specified devices (GB)
    """
    if devices is None:
        # Return the sum over all GPUs by default
        devices = list(range(torch.cuda.device_count()))
    elif isinstance(devices, int):
        # Single device, convert to a list
        devices = [devices]

    total_memory = 0
    for device_id in devices:
        total_memory += torch.cuda.memory_allocated(device=device_id)
    return round(total_memory / (1024 ** 3), 4)

def get_max_memory_gb(devices=None):
    """Get the maximum GPU memory usage (GB).

    Args:
        devices: optional, the device(s) to query. Can be:
            - None: sum over all GPUs by default
            - int: a single device index, e.g. 0, 1, 2
            - List[int]: a list of device indices, e.g. [0, 1, 2]

    Returns:
        Sum of the maximum memory usage over the specified devices (GB)
    """
    if devices is None:
        # Return the sum over all GPUs by default
        devices = list(range(torch.cuda.device_count()))
    elif isinstance(devices, int):
        # Single device, convert to a list
        devices = [devices]

    total_memory = 0
    for device_id in devices:
        total_memory += torch.cuda.max_memory_allocated(device=device_id)
    return round(total_memory / (1024 ** 3), 4)

def format_options(options: str) -> str:
    """
    Format |-separated options into A/B/C/D format.

    Args:
        options: a |-separated option string, e.g. "option1 | option2 | option3 | option4"

    Returns:
        The formatted option string, e.g. "A: option1\nB: option2\nC: option3\nD: option4"
    """
    if not options or not isinstance(options, str):
        return ""

    # Split options by |
    option_list = [opt.strip() for opt in options.split('|')]

    # Filter out empty options
    option_list = [opt for opt in option_list if opt]

    # Format into A/B/C/D format
    formatted_options = []
    labels = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H']  # supports up to 8 options

    for i, option in enumerate(option_list):
        if i < len(labels):
            formatted_options.append(f"{labels[i]}: {option}")
        else:
            # If more than 8 options, use numbers
            formatted_options.append(f"{i+1}: {option}")

    return "\n".join(formatted_options)


def groundtruth_to_answer(groundtruth: str, choice_a: str, choice_b: str, choice_c: str, choice_d: str) -> str:
    """
    Convert the ground truth text to the corresponding ABCD letter.

    Args:
        groundtruth: raw ground truth text
        choice_a: text of option A
        choice_b: text of option B
        choice_c: text of option C
        choice_d: text of option D

    Returns:
        The corresponding letter (A, B, C, D); if no match, returns the original text
    """
    # Ensure all fields are strings
    if not isinstance(groundtruth, str):
        groundtruth = str(groundtruth)
    if not isinstance(choice_a, str):
        choice_a = str(choice_a)
    if not isinstance(choice_b, str):
        choice_b = str(choice_b)
    if not isinstance(choice_c, str):
        choice_c = str(choice_c)
    if not isinstance(choice_d, str):
        choice_d = str(choice_d)

    # Build the option dictionary
    options = {
        'A': choice_a,
        'B': choice_b,
        'C': choice_c,
        'D': choice_d,
    }

    # Exact match
    for label, text in options.items():
        if text and groundtruth.strip() == text.strip():
            return label

    # Case-insensitive match
    for label, text in options.items():
        if text and groundtruth.strip().lower() == text.strip().lower():
            return label

    # If no match, return the original groundtruth
    print(f"Warning: Could not match groundtruth '{groundtruth}' to any option")
    return groundtruth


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
    task_name=None,
    text_only=False,
    kv_compression=False,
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
    asr_text, asr_results = get_asr_result(whisper_model, content_audio)
    print("asr text: \n", asr_text)

    formatted_options = format_options(options)
    question = (
        question
        + "\n\nPlease choose one from the following options:\n"
    )
    
    print("question : ", question)

    # Get the formatted system_prompts and the plain-text user_prompt
    system_prompts, user_prompt = get_prompt(
        question, formatted_options
    )

    text_system = processor.apply_chat_template(system_prompts, add_generation_prompt=False, tokenize=False)
    text_system += "\n<|im_start|>user\n<|audio_start|>"
    text_user = "\n" + user_prompt
    text_user = "<|audio_end|>" + text_user
    text_user += "<|im_end|>\n|im_start|>assistant\n"

    print("text_user : \n", text_user)
    print("text_system : \n", text_system)

    
    # Get the lengths of the prefix and suffix here
    text_system_len = processor(text=text_system, audio=None, images=None, videos=None)
    text_system_len = len(text_system_len['input_ids'][0])
    text_user_len = processor(text=text_user, audio=None, images=None, videos=None)
    text_user_len = len(text_user_len['input_ids'][0])

    print("text_sys_len : ", text_system_len)
    print("text_user_len : ", text_user_len)

    text_all = text_system + asr_text + text_user 

    print("text_all : \n", text_all)

    conv_audio = [{"role": "user", "content": [{"type": "audio", "audio": content_audio}]}]
    audio, _, _ = process_mm_info(conv_audio, use_audio_in_video=False)

    audio_input = processor(text=text_user, audio=audio, images=None, videos=None)
    text_input = processor(text=text_all, audio=None, images=None, videos=None)

    # Unify all tensors onto the same device to avoid mixing CPU / CUDA
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Put input_ids, text/audio embeddings on the same device
    input_ids = torch.tensor(text_input['input_ids'], device=device)
    text_embedding = model.thinker.get_input_embeddings()(input_ids)
    audio_embedding = model.thinker.get_audio_features(
        input_features=audio_input['input_features'].to(device=device, dtype=model.dtype),
        feature_attention_mask=audio_input['feature_attention_mask'].to(device),
    )

    # Compute the alignment map from ASR segment to text token / audio time
    all_map_text2ids, all_map_text2audio = get_map_seg(
        asr_results, asr_text, content_audio, processor
    )
    # Token indices in the map need to add the offset of the system part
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
                text_embedding[:, -text_user_len:],
            ],
            dim=1,
        )
        seq_length = text_system_len + audio_seq_len + text_user_len
        # The ASR segment in the middle of input_ids is padded to match the audio length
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
                input_ids[:, text_system_len + asr_token_len:],
            ],
            dim=1,
        )
        text_input['input_ids'] = input_ids
    

    print("fusion embeddings: \n", fusion_embeddings.shape)

    # Create attention_mask: based on the compressed sequence length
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
    # Debug info: check input and output lengths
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
    if not args.kv_compression:
        model = EmbedAudio2Text.from_pretrained(
            args.model_path,
            config=config,
            dtype="auto",
            device_map="auto",
            max_memory=max_mem,
            attn_implementation="sdpa",
        )
    elif args.a2t_kv_compression:
        print("using kv compression")
        config.heavy_budget = args.heavy_budget
        config.recent_budget = args.recent_budget
        model = Audio2text_KV_Cache_Delay.from_pretrained(
            args.model_path,
            config=config,
            dtype="auto",
            device_map="auto",
            max_memory=max_mem,
            attn_implementation="sdpa",
        )
    whisper_model = whisper.load_model(args.whisper_path)
    processor = MyQwen3OmniMoeProcessor.from_pretrained(args.model_path)

    # Read the spiral dataset from the JSONL file
    jsonl_path = args.data_path
    datasets = []
    with open(jsonl_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line:
                datasets.append(json.loads(line))
    print("all qa samples: ", len(datasets))

    out_f = open(args.output_jsonl, "a", encoding="utf-8")
    initial_model_memory_gb = get_current_memory_gb()

    # Compute the target sample count: max_samples or the maximum dataset size (starting from start_idx)
    total_available = len(datasets) - args.start_idx
    target_samples = min(args.max_samples, total_available)
    processed_count = 0  # number of samples actually processed (samples whose audio files exist)

    for idx, sample in enumerate(datasets):
        if idx < args.start_idx:
            continue
        # If enough samples have been processed, stop
        if processed_count >= target_samples:
            break

        # Parse the spiral dataset fields
        test_question = sample['test_question']
        question = test_question['question']
        choices = test_question['choices']  # ['A. xxx', 'B. yyy', 'C. zzz', 'D. www']
        correct_answer = test_question['correct_answer']  # 'A. xxx'

        # Parse options: extract text from the 'A. xxx' format
        label_map = {}
        for item in choices:
            item = item.strip()
            if item and len(item) >= 3 and item[1] == '.':
                label = item[0].upper()
                text = item[2:].strip()
                label_map[label] = text
        choice_a = label_map.get('A', '')
        choice_b = label_map.get('B', '')
        choice_c = label_map.get('C', '')
        choice_d = label_map.get('D', '')
        options_list = [v for v in [choice_a, choice_b, choice_c, choice_d] if v]
        options = " | ".join(options_list)

        # Parse the correct answer into a letter label
        answer_gt_abcd = correct_answer.strip()[0].upper() if correct_answer and len(correct_answer.strip()) >= 2 and correct_answer.strip()[1] == '.' else correct_answer

        # Get the audio file path: audio_data['combined']['audio_files'][0]
        audio_data = sample['audio_data']
        audio_files = audio_data['combined']['audio_files']
        if not audio_files:
            print(f"Warning: No audio files found at index {idx}, skipping.")
            continue
        audio_filename = audio_files[0]
        audio_path = os.path.join(args.audio_root_path, audio_filename)
        print(audio_path)
        print([choice_a, choice_b, choice_c, choice_d])

        # Check whether the audio file exists; if not, skip it
        if not os.path.exists(audio_path):
            print(f"Warning: Audio file not found at index {idx}, skipping: {audio_path}")
            continue

        # Other metadata
        metadata = sample.get('metadata', {})
        task_name = metadata.get('task_name', f'spiral_{idx}')

        print(f"testing on sample {idx} (task: {task_name}, processed: {processed_count + 1}/{target_samples})")

        # Record memory before generation
        after_data_memory_gb = get_current_memory_gb()
        mem_before = get_current_memory_gb()

        if hasattr(model, 'reset_kv_cache_scores'):
            model.reset_kv_cache_scores()

        streamer = FirstTokenStreamer(skip_prompt=True)
        print("question: ", question)
        model_output, past_kv, first_token_time, tokens_per_second = qa_generate(
            model=model,
            whisper_model=whisper_model,
            processor=processor,
            question=question,
            content=audio_path,
            options=options,
            input_mode="audio",
            use_audio_in_video=False,
            max_new_tokens=args.max_new_tokens,
            streamer=streamer,
            task_name=task_name,
            text_only=args.text_only,
            kv_compression=args.kv_compression,
            noise_snr_db=args.noise_snr_db,
        )
        # Compute past_kv length (with exception handling)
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

        # Output result, preserving the original fields of the spiral dataset
        out = {
            "model_output": model_output,
            "answer_gt_abcd": answer_gt_abcd,
            "idx": idx,
            "task_name": task_name,
            "question": question,
            "choice_a": choice_a,
            "choice_b": choice_b,
            "choice_c": choice_c,
            "choice_d": choice_d,
            "correct_answer": correct_answer,
            "audio_file": audio_filename,
            "initial_model_memory_gb": initial_model_memory_gb,
            "after_data_memory_gb": after_data_memory_gb,
            "max_generate_memory_gb": max_generate_memory_gb,
            "first_token_time": first_token_time,
            "tokens_per_second": tokens_per_second,
            "past_kv_length": past_kv_length
        }

        out_f.write(json.dumps(out, ensure_ascii=False) + "\n")
        out_f.flush()  # flush after each write to ensure real-time disk write
        processed_count += 1  # increment the successfully processed sample count
        print(f"sample: {idx}, output has written to jsonl. (processed: {processed_count}/{target_samples})\n")

    out_f.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, default=os.environ.get("VOXZIP_MODEL_PATH", "Qwen3-Omni-30B-A3B-Instruct"))
    parser.add_argument("--output_jsonl", type=str, default=os.environ.get("VOXZIP_OUTPUT_DIR", "/mnt/dolphinfs/hdd_pool/docker/user/hadoop-fsprisk/telemarketing/jiawenxu02/KVCompression/Qwen3omni/results/SPIRAL/noise_test/spiral_5db_25%.jsonl"))
    parser.add_argument("--audio_root_path", type=str, default=os.environ.get("VOXZIP_SPIRAL_DATA", "/mnt/dolphinfs/hdd_pool/docker/user/hadoop-fsprisk/telemarketing/jiawenxu02/KVCompression/Qwen3omni/spiral_datasets/wavs"))
    parser.add_argument("--data_path", type=str, default=os.environ.get("VOXZIP_SPIRAL_DATA", "/mnt/dolphinfs/hdd_pool/docker/user/hadoop-fsprisk/telemarketing/jiawenxu02/KVCompression/Qwen3omni/spiral_datasets/data_h.jsonl"))
    parser.add_argument("--whisper_path", type=str, default=os.environ.get("VOXZIP_WHISPER_WEIGHT", "/mnt/dolphinfs/hdd_pool/docker/user/hadoop-fsprisk/telemarketing/jiawenxu02/KVCompression/Qwen3omni/weights/large-v3-turbo.pt"))
    parser.add_argument("--max_samples", type=int, default=20000, help="Maximum number of samples to process")
    parser.add_argument("--start_idx", type=int, default=0, help="Index of the QA sample to start testing from (0-based)")
    parser.add_argument("--visible_devices", type=str, default="0,1")
    parser.add_argument("--gpu_mem", type=str, default="80GiB")
    parser.add_argument("--cpu_mem", type=str, default="64GiB")
    parser.add_argument("--max_new_tokens", type=int, default=3000, help="Maximum number of new tokens to generate")
    parser.add_argument("--text_only", default=False, action="store_true", help="Whether to fuse audio-text embedding")

    parser.add_argument("--kv_compression", default=True)
    parser.add_argument("--a2t_kv_compression", default=True)
    parser.add_argument("--heavy_budget", type=int, default=1000)
    parser.add_argument("--recent_budget", type=int, default=200)
    parser.add_argument("--noise_snr_db", type=float, default=5,
                        help="SNR (dB) of the white noise added to the audio. "
                             "If not passed, no noise is added; 20 dB is light noise (default recommended), "
                             "10 dB is noticeable noise, 0 dB means signal and noise are equally strong. "
                             "Note: noise is only added to the audio embedding of the model input; ASR still uses clean audio.")
    args = parser.parse_args()

    main(args)