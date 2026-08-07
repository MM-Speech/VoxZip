
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Qwen3-Omni multi-turn dialogue QA evaluation (embedding audio2text seg fusion version)

Logic:
1) Read datasets_content (history) and datasets_qa (QA) by session
2) Forward each history turn (no generation), accumulating the KV cache
   - Use ASR (Whisper) to transcribe each history audio in chunks, obtaining segment-level timestamps
   - Build the seg -> text token / audio frame alignment mapping via get_map_seg
   - Interleave-fuse audio embeddings with text embeddings at seg granularity via
     fuse_text_audio_embeddings_interleave; non-speech regions keep pure audio frames
3) Append the question onto the existing KV and call generate to get the answer
4) Write results to JSONL
"""

import argparse
import json
import os
import time
import copy
from typing import List, Dict, Any
from transformers import Qwen3OmniMoeConfig
import torch
from datasets import load_from_disk
import numpy as np
from utils.custom_processor_embed import MyQwen3OmniMoeProcessor
from qwen_omni_utils import process_mm_info
from transformers import Qwen3OmniMoeForConditionalGeneration
from kv_compression.embedding_compression.embedding_com_audio2text import EmbedAudio2Text

from kv_compression.embedding_compression.audio2text_kv_cache_delay import Audio2text_KV_Cache_Delay
import whisper
from whisper.audio import pad_or_trim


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
        """Generation finished, record the end time"""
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
        snr_db : Signal-to-Noise Ratio (dB); the larger the value, the smaller the noise.
                 Default 20 dB (mild noise).
                 Common reference values:
                   - 30+ dB : almost imperceptible
                   - 20 dB  : mild noise (default)
                   - 10 dB  : noticeable noise
                   - 0  dB  : signal and noise equally strong, hard to recognize

    Returns:
        noisy_audio: numpy array after noise is added (float32, same shape as input)
    """
    audio = audio.astype(np.float32)
    # Signal power (mean square)
    signal_power = np.mean(audio ** 2)
    if signal_power == 0:
        return audio  # silence, return directly
    # Target noise power: P_noise = P_signal / 10^(SNR/10)
    noise_power = signal_power / (10 ** (snr_db / 10.0))
    # Generate Gaussian noise with the corresponding standard deviation
    noise_std = np.sqrt(noise_power)
    noise = np.random.randn(*audio.shape).astype(np.float32) * noise_std
    noisy_audio = audio + noise
    # Clip to [-1, 1] to avoid overflow
    noisy_audio = np.clip(noisy_audio, -1.0, 1.0)
    return noisy_audio


# ---------------------------------------------------------------------------
# ASR utilities
# ---------------------------------------------------------------------------

def _filter_asr_result_by_threshold(result, threshold, filter_non_english=False):
    """Filter ASR results by word confidence, updating segments and text."""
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
            and (not filter_non_english or is_english_word(w.get("word", "")))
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


def get_asr2(model, raw_audio, threshold=0.8, filter_non_english=False):
    """
    Run Whisper ASR on raw_audio (numpy array, 16 kHz) in 30 s chunks.
    Returns (asr_text: str, results: List[dict]).
    """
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


# ---------------------------------------------------------------------------
# Seg-granularity alignment: text token <-> audio frame
# ---------------------------------------------------------------------------

def get_map_seg(results, asr_text, raw_audio, processor):
    """
    Align at segment granularity: based on Whisper results and raw_audio,
    compute the token interval in the text token embedding for each segment,
    and the corresponding audio time interval (normalized to [0, 1]).

    Args:
        results     : list of Whisper chunk transcription results, each containing 'text'/'segments'/'words'
        asr_text    : all ASR text (already concatenated)
        raw_audio   : numpy array, 16 kHz raw audio
        processor   : MyQwen3OmniMoeProcessor

    Returns:
        all_map_text2ids  : (N, 2) int64, each row [start_token, end_token] (inclusive)
        all_map_text2audio: (N, 2) float64, each row [start_time, end_time] normalized to [0, 1]
    """
    all_map_text2ids = []
    all_map_text2audio = []

    if not isinstance(results, list):
        results = [results]

    history_audio_length = raw_audio.shape[-1] / 16000.0
    if history_audio_length <= 0:
        return np.zeros((0, 2), dtype=np.int64), np.zeros((0, 2), dtype=np.float64)
    print(f"history_audio : {history_audio_length:.2f}s")

    input_text = processor(text=asr_text, audio=None, images=None, videos=None)
    input_ids = np.array(input_text["input_ids"][0])
    tokenizer = processor.tokenizer

    current_token_idx = 0
    accumulated_ids = []
    current_time_offset = 0.0  # time offset per 30 s chunk

    for result in results:
        full_text = result.get("text", "")
        segments_list = result.get("segments", [])
        if not full_text and not segments_list:
            current_time_offset += 30
            continue

        for seg in segments_list:
            seg_start = float(seg.get("start", 0.0)) + current_time_offset
            seg_end   = float(seg.get("end",   0.0)) + current_time_offset
            seg_text  = (seg.get("text") or "").strip()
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
                    # If an exact match, clear the accumulated buffer; otherwise keep the last token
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

    all_map_text2ids   = np.array(all_map_text2ids,   dtype=np.int64)
    all_map_text2audio = np.array(all_map_text2audio, dtype=np.float64)
    all_map_text2audio /= history_audio_length
    return all_map_text2ids, all_map_text2audio


# ---------------------------------------------------------------------------
# Audio-Text embedding fusion
# ---------------------------------------------------------------------------

def fused_average_audio2text(text_embedding, audio_embedding, special_start=0, special_end=0):
    """
    Average-pool the audio_embedding and add it to the corresponding positions of text_embedding.

    Args:
        text_embedding : (1, text_seq_len, hidden)
        audio_embedding: (1, audio_seq_len, hidden) or (audio_seq_len, hidden)
        special_start  : number of prefix special tokens (keep original text embedding)
        special_end    : number of suffix special tokens (keep original text embedding)

    Returns:
        fused_embedding: (1, text_seq_len, hidden)
    """
    if audio_embedding.dim() == 2:
        audio_embedding = audio_embedding.unsqueeze(0)

    batch_size, text_seq_len, hidden = text_embedding.shape
    _, audio_seq_len, _ = audio_embedding.shape

    actual_text_len = text_seq_len - special_start - special_end
    if actual_text_len <= 0:
        print("asr failed, text length is 0, returning audio embedding directly")
        return audio_embedding

    fused_embedding = text_embedding.clone()

    if audio_seq_len < actual_text_len:
        print("audio_seq_len < actual_text_len, added the embedding directly")
        fused_embedding[:, special_start:special_start + audio_seq_len, :] += audio_embedding
    else:
        n = audio_seq_len // actual_text_len
        remainder = audio_seq_len % actual_text_len
        if remainder == 0:
            audio_reshaped = audio_embedding.reshape(batch_size, actual_text_len, n, hidden)
            audio_mean = audio_reshaped.mean(dim=2)
        else:
            audio_mean_list = []
            start_idx = 0
            for i in range(actual_text_len):
                current_n = n + 1 if i < remainder else n
                end_idx = start_idx + current_n
                audio_slice = audio_embedding[:, start_idx:end_idx, :]
                audio_mean_list.append(audio_slice.mean(dim=1, keepdim=True))
                start_idx = end_idx
            audio_mean = torch.cat(audio_mean_list, dim=1)
        fused_embedding[:, special_start:text_seq_len - special_end, :] += audio_mean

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
    Interleave-fuse over ASR segment intervals.

    - Audio intervals covered by a segment: evenly distribute the audio frames of that segment
      onto the corresponding text tokens; each text token receives the sum of the mean of its
      assigned audio frames (audio_mean + text_embed).
    - Audio intervals not covered by a segment (silence/noise regions, length > 8 frames):
      keep the pure audio embedding and insert it directly into the sequence.

    Args:
        text_embedding   : (1, text_seq_len, hidden)
        audio_embedding  : (audio_seq_len, hidden) or (1, audio_seq_len, hidden)
        all_map_text2ids : (N, 2) int, each row [start_token, end_token] (global token index, inclusive)
        all_map_text2audio: (N, 2) float, each row [start_time, end_time] normalized to [0, 1]

    Returns:
        fused_embedding: (1, total_len, hidden), total_len may differ from text_seq_len
    """
    if audio_embedding.dim() == 2:
        audio_embedding = audio_embedding.unsqueeze(0)
    batch_size, text_seq_len, hidden = text_embedding.shape
    _, audio_seq_len, _ = audio_embedding.shape
    device = device or text_embedding.device
    dtype = text_embedding.dtype

    # No map: the whole segment is pure audio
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
        start_t, end_t   = map_audio[i, 0].item(), map_audio[i, 1].item()
        start_a = int(start_t * audio_seq_len)
        end_a   = int(end_t   * audio_seq_len)
        num_text = end_id - start_id + 1
        if num_text <= 0 or end_a <= start_a:
            continue
        segments.append((start_a, end_a, start_id, end_id))

    parts = []
    prev_end = 0
    for start_a, end_a, start_id, end_id in segments:
        # Uncovered interval [prev_end, start_a): if long enough, insert as pure audio
        if prev_end < start_a:
            # print(f"gap: prev_end={prev_end}, start_a={start_a}")
            if start_a - prev_end > 16:
                parts.append(audio_embedding[:, prev_end:start_a, :])
            else:
                # The gap is very small, pull the start of the current seg back to avoid dropping frames
                start_a = prev_end

        num_text = end_id - start_id + 1
        # print(f"seg fusion: start_a={start_a}, end_a={end_a}, start_id={start_id}, end_id={end_id}")
        # Covered interval: fuse the mean of audio frames onto text tokens at seg granularity
        parts.append(
            fused_average_audio2text(
                text_embedding[:, start_id:end_id, :],
                audio_embedding[:, start_a:end_a, :],
            )
        )
        prev_end = end_a

    # The last uncovered interval
    if prev_end < audio_seq_len and audio_seq_len - prev_end > 16:
        parts.append(audio_embedding[:, prev_end:audio_seq_len, :])

    if not parts:
        # Extreme case: all segments are filtered out, return pure audio
        return audio_embedding.clone().to(device=device, dtype=dtype)

    fused_embedding = torch.cat(parts, dim=1).to(device=device, dtype=dtype)
    print(f"fused_embedding shape: {fused_embedding.shape}, text_embedding shape: {text_embedding.shape}")
    return fused_embedding


# ---------------------------------------------------------------------------
# Utility functions
# ---------------------------------------------------------------------------

def _calculate_audio_duration(audio, sampling_rate: int = 16000) -> float:
    if isinstance(audio, dict):
        if "array" in audio and "sampling_rate" in audio:
            audio_array   = audio["array"]
            sampling_rate = audio["sampling_rate"]
            if isinstance(audio_array, (np.ndarray, torch.Tensor)):
                return len(audio_array) / sampling_rate
            elif isinstance(audio_array, list):
                return len(audio_array) / sampling_rate
    elif isinstance(audio, np.ndarray):
        return len(audio) / sampling_rate
    else:
        raise ValueError(f"Unsupported audio type: {type(audio)}")
    return 0.0


def get_avg_kv_cache_length(past_kv):
    """Compute the average sequence length of the KV cache across all layers."""
    if past_kv is None:
        return 0.0
    if hasattr(past_kv, "layers"):
        total_length = 0
        num_layers = 0
        for layer_cache in past_kv.layers:
            if hasattr(layer_cache, "keys") and layer_cache.keys is not None:
                total_length += layer_cache.keys.shape[-2]
                num_layers += 1
        return total_length / num_layers if num_layers > 0 else 0.0
    return past_kv.get_seq_length() if hasattr(past_kv, "get_seq_length") else 0.0


def get_current_memory_gb(devices=None):
    """Get current GPU memory usage (GB)"""
    if devices is None:
        devices = list(range(torch.cuda.device_count()))
    elif isinstance(devices, int):
        devices = [devices]
    total_memory = sum(torch.cuda.memory_allocated(device=d) for d in devices)
    return round(total_memory / (1024 ** 3), 4)


def get_max_memory_gb(devices=None):
    """Get peak GPU memory usage (GB)"""
    if devices is None:
        devices = list(range(torch.cuda.device_count()))
    elif isinstance(devices, int):
        devices = [devices]
    total_memory = sum(torch.cuda.max_memory_allocated(device=d) for d in devices)
    return round(total_memory / (1024 ** 3), 4)


def build_history_for_session(content_ds, session_id: str, max_duration: float = None) -> List[Dict[str, Any]]:
    history_turns = [
        item for item in content_ds if str(item.get("session_id")) == str(session_id)
    ]

    if max_duration is None:
        return history_turns

    total_duration = sum(_calculate_audio_duration(it["audio"]["array"], 16000) for it in history_turns)
    if total_duration <= max_duration:
        return history_turns

    start_idx = len(history_turns) - 1
    accumulated_duration = 0.0
    while start_idx >= 0:
        turn_duration = _calculate_audio_duration(history_turns[start_idx]["audio"]["array"], 16000)
        if start_idx > 0:
            turn_duration += _calculate_audio_duration(history_turns[start_idx - 1]["audio"]["array"], 16000)
        if accumulated_duration + turn_duration > max_duration:
            break
        accumulated_duration += turn_duration
        start_idx -= 2

    selected_idx = max(0, start_idx + 1)
    return history_turns[selected_idx:]


# ---------------------------------------------------------------------------
# Core: advance the KV cache for a single history turn
# ---------------------------------------------------------------------------

@torch.no_grad()
def advance_kv(
    model,
    whisper_model,
    whisper_processor,          # kept for parameter-signature compatibility, not actually used
    processor,
    message: Dict[str, Any],
    past_kv=None,
    use_audio_in_video=False,
    abs_cache_position_id=0,
    kv_compression=False,
    asr_thresold=0.8,
    filter_non_english=False,
    noise_snr_db=None,
):
    """
    Forward a single history message and update the KV cache.

    Pipeline (refer to AudioMarathon_em_debug.py qa_generate):
    1. Whisper ASR -> asr_text + asr_results (with segment timestamps)
    2. Build the text_system (prefix) and text_user (suffix) strings, compute their token lengths
    3. Tokenize the full prompt (text_system + asr_text + text_user) to get text_embedding
    4. Pass the raw audio through the model audio encoder to get audio_embedding
    5. Build the seg -> token/audio mapping via get_map_seg, offset by text_system_len
    6. fuse_text_audio_embeddings_interleave to get fused_audio
    7. Concatenate fusion_embeddings = [text_system] + [fused_audio] + [text_user]
    8. Forward one step, return the updated past_key_values
    """
    raw_audio = message["audio"]["array"]

    # Add white noise (optional)
    if noise_snr_db is not None:
        raw_audio = add_white_noise(raw_audio, snr_db=noise_snr_db)
        print(f"[noise] added white noise at SNR={noise_snr_db} dB")

    asr_text, asr_results = get_asr2(whisper_model, raw_audio, asr_thresold, filter_non_english)

    # Determine role and prefix/suffix templates based on the speaker
    if message.get("speaker") == "human":
        user_role   = "user"
        text_system = "<|im_start|>user\n<|audio_start|>"
    else:
        user_role   = "assistant"
        text_system = "<|im_start|>assistant\n<|audio_start|>"
    text_user = "<|audio_end|><|im_end|>\n"

    print(f"advance_kv asr_text: {asr_text}")

    # Compute prefix/suffix token lengths
    text_system_ids = processor(text=text_system, audio=None, images=None, videos=None)
    text_system_len = len(text_system_ids["input_ids"][0])
    text_user_ids   = processor(text=text_user,   audio=None, images=None, videos=None)
    text_user_len   = len(text_user_ids["input_ids"][0])

    # Full prompt (text only, used to get text_embedding)
    text_all = text_system + asr_text + text_user

    # Audio processing (used to get audio_embedding)
    conv_audio = [{"role": user_role, "content": [{"type": "audio", "audio": raw_audio}]}]
    audio, _, _ = process_mm_info(conv_audio, use_audio_in_video=False)
    audio_input = processor(text=text_user, audio=audio, images=None, videos=None)

    # text tokenize
    text_input  = processor(text=text_all,  audio=None, images=None, videos=None)

    device = next(model.thinker.parameters()).device
    input_ids = torch.tensor(text_input["input_ids"], device=device)

    # Get text embedding
    text_embedding = model.thinker.get_input_embeddings()(input_ids)

    # Get audio embedding
    audio_embedding = model.thinker.get_audio_features(
        input_features=audio_input["input_features"].to(device=device, dtype=model.dtype),
        feature_attention_mask=audio_input["feature_attention_mask"].to(device),
    )

    # Build the seg-granularity text<->audio mapping
    all_map_text2ids_local, all_map_text2audio = get_map_seg(
        asr_results,
        asr_text,
        raw_audio,
        processor,
    )
    # Offset the token indices to their positions in the full prompt (skip the text_system prefix)
    if all_map_text2ids_local.shape[0] > 0:
        all_map_text2ids = all_map_text2ids_local + text_system_len
    else:
        all_map_text2ids = all_map_text2ids_local

    # Fusion: only for the text_embedding slice corresponding to asr_text
    fused_audio = fuse_text_audio_embeddings_interleave(
        text_embedding,
        audio_embedding,
        all_map_text2ids,
        all_map_text2audio,
        processor=processor,
        device=device,
    )
    audio_seq_len   = fused_audio.shape[1]
    full_text_len   = text_embedding.shape[1]
    asr_token_len   = max(0, full_text_len - text_system_len - text_user_len)

    # Concatenate the full fusion_embeddings
    fusion_embeddings = torch.cat(
        [
            text_embedding[:, :text_system_len],
            fused_audio,
            text_embedding[:, text_system_len + asr_token_len:],
        ],
        dim=1,
    )
    seq_length = fusion_embeddings.shape[1]

    # Align input_ids (the middle ASR segment is padded with pad_id to match fused_audio length)
    pad_id = (
        processor.tokenizer.pad_token_id
        if processor.tokenizer.pad_token_id is not None
        else getattr(processor.tokenizer, "eos_token_id", 0) or 0
    )
    audio_placeholder = torch.full(
        (1, audio_seq_len), pad_id, dtype=torch.long, device=device
    )
    input_ids_new = torch.cat(
        [
            input_ids[:, :text_system_len],
            audio_placeholder,
            input_ids[:, text_system_len + asr_token_len:],
        ],
        dim=1,
    )
    text_input["input_ids"] = input_ids_new

    # attention_mask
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

    if kv_compression:
        text_input["abs_cache_position"] = torch.arange(
            abs_cache_position_id, abs_cache_position_id + seq_length,
            dtype=torch.long, device=device,
        )

    text_input["cache_position"] = torch.arange(
        cached_length, cached_length + seq_length,
        dtype=torch.long, device=device,
    )
    text_input["image_grid_thw"] = None
    text_input["video_grid_thw"] = None
    text_input["inputs_embeds"]  = fusion_embeddings

    # Ensure all tensors in text_input are on the correct device
    for k, v in text_input.items():
        if isinstance(v, torch.Tensor):
            if k in ("input_ids", "cache_position", "abs_cache_position", "attention_mask",
                     "image_grid_thw", "video_grid_thw"):
                text_input[k] = v.to(device=device, dtype=torch.long)
            else:
                text_input[k] = v.to(device=device, dtype=model.dtype)

    outputs = model.thinker.forward(
        **text_input,
        use_cache=True,
        past_key_values=past_kv,
        max_new_tokens=1,
    )
    abs_cache_position_id += seq_length

    return outputs.past_key_values, abs_cache_position_id

@torch.no_grad()
def qa_generate(
    model,
    processor,
    question,           # text question
    question_audio=None,
    past_kv=None,
    input_mode="audio",
    use_audio_in_video=False,
    max_new_tokens: int = 256,
    streamer=None,
    abs_cache_position_id=0,
    kv_compression=False,
    options=None,
):
    if options is not None:
        question = question + " " + options
    print("question:", question)

    conv  = [{"role": "user", "content": [{"type": "text", "text": question}]}]
    text  = processor.apply_chat_template(conv, add_generation_prompt=True, tokenize=False)
    audios, images, videos = process_mm_info(conv, use_audio_in_video=use_audio_in_video)

    model_device = model.thinker.device
    model_dtype  = model.thinker.dtype

    if past_kv is not None:
        cached_length = past_kv.get_seq_length()
        inputs = processor(
            text=text,
            audio=audios,
            images=images,
            videos=videos,
            return_tensors="pt",
            padding=True,
            use_audio_in_video=use_audio_in_video,
        )
        seq_length = inputs["input_ids"].shape[-1]
        inputs["cache_position"] = torch.arange(
            cached_length, cached_length + seq_length,
            dtype=torch.long, device=model_device,
        )

        def _to_device(v, k):
            if v is None or not torch.is_tensor(v):
                return v
            v = v.to(model_device)
            if k in ("input_ids", "cache_position", "abs_cache_position"):
                return v.to(torch.long) if v.dtype != torch.long else v
            return v.to(model_dtype)

        inputs = {k: _to_device(v, k) for k, v in inputs.items()}
    else:
        inputs = processor(
            text=text,
            audio=audios,
            images=images,
            videos=videos,
            return_tensors="pt",
            padding=True,
            use_audio_in_video=use_audio_in_video,
        ).to(model_device).to(model_dtype)
        if "input_ids" in inputs:
            inputs["input_ids"] = inputs["input_ids"].to(torch.long)

    seq_length = inputs["input_ids"].shape[-1]

    if past_kv is not None:
        cached_length = past_kv.get_seq_length()
        inputs["attention_mask"] = torch.ones(
            1, cached_length + seq_length, dtype=torch.long, device=model_device
        )
    else:
        inputs["attention_mask"] = torch.ones(
            1, seq_length, dtype=torch.long, device=model_device
        )

    if kv_compression:
        inputs["abs_cache_position"] = torch.arange(
            abs_cache_position_id, abs_cache_position_id + seq_length,
            dtype=torch.long, device=model_device,
        )

    generate_kwargs = {
        **inputs,
        "use_cache": True,
        "past_key_values": past_kv,
        "return_dict_in_generate": True,
        "thinker_return_dict_in_generate": True,
        "thinker_max_new_tokens": max_new_tokens,
        "use_audio_in_video": use_audio_in_video,
        "return_audio": False,
    }

    if streamer is not None:
        streamer.reset()
        generate_kwargs["streamer"] = streamer

    thinker_result, audio = model.generate(**generate_kwargs)

    input_length = inputs["input_ids"].shape[1]
    answer_ids   = thinker_result.sequences[:, input_length:]

    answer = processor.batch_decode(
        answer_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False
    )[0]

    first_token_time   = streamer.first_token_time        if streamer is not None else None
    tokens_per_second  = streamer.get_tokens_per_second() if streamer is not None else None
    return answer, thinker_result.past_key_values, first_token_time, tokens_per_second


# ---------------------------------------------------------------------------
# Main flow
# ---------------------------------------------------------------------------

def main(args):
    if args.visible_devices:
        os.environ["CUDA_VISIBLE_DEVICES"] = args.visible_devices

    max_mem = {i: args.gpu_mem for i in range(torch.cuda.device_count())}
    max_mem["cpu"] = args.cpu_mem

    whisper_model = whisper.load_model(args.whisper_path)

    config = Qwen3OmniMoeConfig.from_pretrained(args.model_path)
    config.heavy_budget = args.heavy_budget
    config.recent_budget = args.recent_budget

    if args.embed_compression and not args.kv_compression:
        print("using embed compression")
        model = EmbedAudio2Text.from_pretrained(
            args.model_path,
            config=config,
            dtype="auto",
            device_map="auto",
            max_memory=max_mem,
            attn_implementation="sdpa",
        )
    elif args.kv_compression:
        print("using delay kv compression ")
        model = Audio2text_KV_Cache_Delay.from_pretrained(
            args.model_path,
            config=config,
            dtype="auto",
            device_map="auto",
            max_memory=max_mem,
            attn_implementation="sdpa",
        )
    else:
        model = Qwen3OmniMoeForConditionalGeneration.from_pretrained(
            args.model_path,
            config=config,
            dtype="auto",
            device_map="auto",
            max_memory=max_mem,
            attn_implementation="sdpa",
        )

    processor  = MyQwen3OmniMoeProcessor.from_pretrained(args.model_path)
    ds_content = load_from_disk(args.datasets_content)
    ds_qa      = load_from_disk(args.datasets_qa)
    print("all qa samples:", len(ds_qa))

    out_f = open(args.output_jsonl, "a", encoding="utf-8")
    initial_model_memory_gb = get_current_memory_gb()

    # {session_id: (past_kv, abs_cache_position_id, history_total_duration)}
    session_history_kv_cache = {}
    processed = 0

    for idx, sample in enumerate(ds_qa):
        if idx < args.start_idx:
            continue
        if idx >= args.max_samples:
            break
        print(f"testing on sample: {idx}")

        session_id      = sample["session_id"]
        question_id     = sample["question_id"]
        question        = sample["question"]
        correct_answer  = sample.get("answer", None)
        question_audio  = sample["Question_wav"]["array"]
        history_duration = sample.get("HistoryDuration", None)
        options          = sample.get("Options", None)

        # -------- Build the history KV cache (built once per session) --------
        if session_id not in session_history_kv_cache:
            print(f"new session {session_id}, building history kv")
            if hasattr(model, "reset_kv_cache_scores"):
                model.reset_kv_cache_scores()

            raw_history = build_history_for_session(ds_content, session_id, args.max_duration)
            abs_cache_position_id = 0
            history_total_duration = sum(
                _calculate_audio_duration(it["audio"]["array"], 16000) for it in raw_history
            )

            past_kv = None
            if args.build_history:
                for msg_idx, msg in enumerate(raw_history):
                    past_kv, abs_cache_position_id = advance_kv(
                        model,
                        whisper_model,
                        None,
                        processor,
                        msg,
                        past_kv=past_kv,
                        abs_cache_position_id=abs_cache_position_id,
                        use_audio_in_video=False,
                        kv_compression=args.kv_compression,
                        asr_thresold=args.asr_thresold,
                        filter_non_english=args.filter_non_english,
                        noise_snr_db=args.noise_snr_db,
                    )
                    avg_length = get_avg_kv_cache_length(past_kv)
                    print(f"  msg {msg_idx}: past_kv avg length = {avg_length:.1f}")

            session_history_kv_cache[session_id] = (
                copy.deepcopy(past_kv) if past_kv is not None else None,
                abs_cache_position_id,
                history_total_duration,
            )

        past_kv, abs_cache_position_id, history_total_duration = session_history_kv_cache[session_id]
        if past_kv is not None:
            past_kv = copy.deepcopy(past_kv)
            avg_length = get_avg_kv_cache_length(past_kv)
            print(f"using clean history kv for session {session_id}, avg_len={avg_length:.1f}")
        else:
            print(f"no history kv for session {session_id}")

        # -------- Generate the answer --------
        after_data_memory_gb = get_current_memory_gb()
        mem_before = get_current_memory_gb()

        streamer = FirstTokenStreamer(skip_prompt=True)
        model_output, _, first_token_time, tokens_per_second = qa_generate(
            model=model,
            processor=processor,
            question=question,
            question_audio=question_audio,
            past_kv=past_kv,
            input_mode="audio",
            use_audio_in_video=False,
            max_new_tokens=args.max_new_tokens,
            streamer=streamer,
            abs_cache_position_id=abs_cache_position_id,
            kv_compression=args.kv_compression,
            options=options,
        )

        mem_after = get_current_memory_gb()
        max_generate_memory_gb = max(mem_after, mem_before, get_max_memory_gb())

        out = {
            "session_id":              session_id,
            "question_id":             question_id,
            "question":                question,
            "model_output":            model_output,
            "correct_answer":          correct_answer,
            "history_duration":        history_duration,
            "options":                 options if options else [],
            "initial_model_memory_gb": initial_model_memory_gb,
            "after_data_memory_gb":    after_data_memory_gb,
            "max_generate_memory_gb":  max_generate_memory_gb,
            "history_total_duration":  history_total_duration,
            "first_token_time":        first_token_time,
            "tokens_per_second":       tokens_per_second,
            "past_kv_length" :         past_kv.get_seq_length()
        }

        out_f.write(json.dumps(out, ensure_ascii=False) + "\n")
        out_f.flush()
        processed += 1
        print(f"sample {idx} written to jsonl.\n")

    out_f.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path",       type=str, default=os.environ.get("VOXZIP_MODEL_PATH", "Qwen3-Omni-30B-A3B-Instruct"))
    parser.add_argument("--whisper_path",     type=str,
                        default="/mnt/dolphinfs/hdd_pool/docker/user/hadoop-fsprisk/telemarketing/"
                                "jiawenxu02/KVCompression/Qwen3omni/weights/large-v3-turbo.pt")
    parser.add_argument("--datasets_content", type=str,
                        default="/mnt/dolphinfs/hdd_pool/docker/user/hadoop-fsprisk/telemarketing/"
                                "jiawenxu02/KVCompression/data/Vox-Infinity/Conversational")
    parser.add_argument("--datasets_qa",      type=str,
                        default="/mnt/dolphinfs/hdd_pool/docker/user/hadoop-fsprisk/telemarketing/"
                                "jiawenxu02/KVCompression/data/Vox-Infinity-QA/Conversational")
    parser.add_argument("--output_jsonl",     type=str,
                        default=os.environ.get("VOXZIP_OUTPUT_DIR", "/mnt/dolphinfs/hdd_pool/docker/user/hadoop-fsprisk/telemarketing/jiawenxu02/KVCompression/Qwen3omni/results/Vox/noise_test/Conversational/Conversational-25%_5db.jsonl"))
    parser.add_argument("--max_samples",         type=int,   default=500)
    parser.add_argument("--start_idx",           type=int,   default=0)
    parser.add_argument("--visible_devices",     type=str,   default="0,1")
    parser.add_argument("--gpu_mem",             type=str,   default="80GiB")
    parser.add_argument("--cpu_mem",             type=str,   default="64GiB")
    parser.add_argument("--build_history",       default=True, action="store_true")
    parser.add_argument("--max_new_tokens",      type=int,   default=500)
    parser.add_argument("--max_duration",        type=float, default=None)
    parser.add_argument("--kv_compression",      default=True,
                        help="Whether to enable KV compression (pass True/False or a specific method name)")
    parser.add_argument("--embed_compression",   default=True,
                        help="Whether to use the EmbedAudio2Text model")
    parser.add_argument("--asr_thresold",        type=float, default=0.1,
                        help="Whisper word confidence filter threshold")
    parser.add_argument("--filter_non_english",  default=False, action="store_true",
                        help="Whether to filter non-English words (keep only ASCII English letters)")
    parser.add_argument("--noise_snr_db",         type=float,   default=5,
                        help="SNR (dB) of white noise added to the history audio. "
                             "If not provided, no noise is added; 20 dB is mild noise (default recommended), "
                             "10 dB is noticeable noise, 0 dB means signal and noise are equally strong")

    parser.add_argument("--heavy_budget",default=3000)
    parser.add_argument("--recent_budget",default=300)
    args = parser.parse_args()
    main(args)

# ---- Dataset path reference ----
# datasets_qa:
#   Ultra: /data/KVCompression/data/datasets--Exgc--Vox-Infinity-QA/.../Ultra-Multi-Turn-Dialogues
#   Personal: /data/.../Personal-MonoLogues
#   Conversational: /data/.../Conversational
#   Beyond: /data/.../Beyond-Semantic-Dialogues
# datasets_content:
#   Ultra: /data/KVCompression/data/datasets--vox-infinity--Vox-Infinity/.../Ultra-Multi-Turn-Dialogues
#   Beyond: /data/.../Beyond-Semantic-Dialogues
#   Conversational: /data/.../Conversational
#   Personal: /data/.../Personal-MonoLogues
