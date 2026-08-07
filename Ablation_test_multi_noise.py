#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Qwen3-Omni multi-turn dialogue QA evaluation (H2O KV compression version)

Logic:
1) Read datasets_content (history) and datasets_qa (QA) by session
2) Forward each history turn (no generation), accumulating the KV cache (using H2O compression)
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
from utils.custom_processor import MyQwen3OmniMoeProcessor
from qwen_omni_utils import process_mm_info
from transformers import Qwen3OmniMoeForConditionalGeneration
from kv_compression.ablation.h2o_qwen3omni import H2O_new_Qwen3OmniMoeForConditionalGeneration
from kv_compression.pyramid.pyramid_kv import PyramidKVQwen3OmniMoeForConditionalGeneration
from kv_compression.snapkv.snapkv_qwen3_omni import SnapKVQwen3OmniMoeForConditionalGeneration
from kv_compression.ablation.h2o_time_merge import H2O_time_merge_Qwen3OmniMoeForConditionalGeneration
from kv_compression.ablation.h2o_time_delay import H2O_new_time_delay_Qwen3OmniMoeForConditionalGeneration
from kv_compression.ablation.h2o_nogen_time_delay_orign import H2O_nogen_time_delay_origin_Qwen3OmniMoeForConditionalGeneration
from kv_compression.ablation.h2o_time_delay_orign import H2O_new_time_delay_origin_Qwen3OmniMoeForConditionalGeneration
from kv_compression.streamingLLM.streaming_qwen3_omni import StreamingQwen3OmniMoeForConditionalGeneration
from kv_compression.cam.CAM_qwen3_omni import CAMQwen3OmniMoeForConditionalGeneration
from kv_compression.l2norm_cluster.l2norm_qwen3_omni import L2NormQwen3OmniMoeForConditionalGeneration
from kv_compression.segKV.chunkkv import ChunkKVQwen3OmniMoeForConditionalGeneration
from kv_compression.embedding_compression.stage2_kv_cache_delay import Audio2text_only_Stage2
from kv_compression.streamingLLM.qwen3_omni_visual import Qwen3omni_Visual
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


def get_avg_kv_cache_length(past_kv):
    """
    Compute the average KV cache length across all layers
    Args:
        past_kv: DynamicCache object
    Returns:
        float: average sequence length across all layers
    """
    if past_kv is None:
        return 0.0

    if hasattr(past_kv, 'layers'):
        total_length = 0
        num_layers = 0
        for layer_cache in past_kv.layers:
            if hasattr(layer_cache, 'keys') and layer_cache.keys is not None:
                total_length += layer_cache.keys.shape[-2]  # sequence dimension
                num_layers += 1
        if num_layers > 0:
            return total_length / num_layers
        else:
            return 0.0
    else:
        # Fallback to get_seq_length if layers not available
        return past_kv.get_seq_length() if hasattr(past_kv, 'get_seq_length') else 0.0


def get_current_memory_gb(devices=None):
    """Get current GPU memory usage (GB)"""
    if devices is None:
        devices = list(range(torch.cuda.device_count()))
    elif isinstance(devices, int):
        devices = [devices]

    total_memory = 0
    for device_id in devices:
        total_memory += torch.cuda.memory_allocated(device=device_id)
    return round(total_memory / (1024 ** 3), 4)


def get_max_memory_gb(devices=None):
    """Get peak GPU memory usage (GB)"""
    if devices is None:
        devices = list(range(torch.cuda.device_count()))
    elif isinstance(devices, int):
        devices = [devices]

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

    # If total duration is <= max_duration, return all turns
    if total_duration <= max_duration:
        return history_turns

    # Accumulate from the end to find the starting index
    start_idx = len(history_turns) - 1
    accumulated_duration = 0.0

    while start_idx >= 0:
        turn_duration = _calculate_audio_duration(history_turns[start_idx]['audio']['array'], 16000)
        if start_idx > 0:
            turn_duration += _calculate_audio_duration(history_turns[start_idx - 1]['audio']['array'], 16000)
        if accumulated_duration + turn_duration > max_duration:
            break
        accumulated_duration += turn_duration
        start_idx -= 2

    selected_idx = max(0, start_idx + 1)
    return history_turns[selected_idx:]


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

def format_history_item(item) -> Dict[str, Any]:
    role = item.get("speaker") or item.get("role", "user")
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


@torch.no_grad()
def advance_kv(model, processor, message: Dict[str, Any], past_kv=None, use_audio_in_video=False, abs_cache_position_id = 0, kv_compression = False,
                noise_snr_db=None):
    """Forward pass to accumulate the KV cache (using H2O compression)"""
    # Add white noise (optional): inject noise into the audio in message, then rebuild message
    if noise_snr_db is not None:
        raw_audio = message["content"][0]["audio"]
        noisy_audio = add_white_noise(raw_audio, snr_db=noise_snr_db)
        print(f"[noise] added white noise at SNR={noise_snr_db} dB")
        message = {
            "role": message["role"],
            "content": [{"type": "audio", "audio": noisy_audio}]
        }
    conv = [message]
    text = processor.apply_chat_template(conv, add_generation_prompt=False, tokenize=False)

    if past_kv is not None:
        cached_length = past_kv.get_seq_length()
    else:
        cached_length = 0

    audio, image, video = process_mm_info(conv, use_audio_in_video=use_audio_in_video)

    inputs = processor(
        text=text,
        audio=audio,
        images=image,
        videos=video,
        return_tensors="pt",
        padding=True,
        use_audio_in_video=use_audio_in_video,
    ).to(model.thinker.device).to(model.thinker.dtype)

    # Set cache_position: based on the compressed sequence length
    seq_length = inputs["input_ids"].shape[-1]
    inputs["cache_position"] = torch.arange(cached_length, cached_length + seq_length, device=inputs["input_ids"].device)

    # Create attention_mask: based on the compressed sequence length
    if past_kv is not None:
        cached_length = past_kv.get_seq_length()
        inputs["attention_mask"] = torch.ones(1, cached_length + seq_length, dtype=torch.long, device=inputs["input_ids"].device)
    else:
        inputs["attention_mask"] = torch.ones(1, seq_length, dtype=torch.long, device=inputs["input_ids"].device)
    if kv_compression:
        inputs["abs_cache_position"] = torch.arange(abs_cache_position_id, abs_cache_position_id + seq_length, device=inputs["input_ids"].device)

    inputs["image_grid_thw"] = None
    inputs["video_grid_thw"] = None

    outputs = model.thinker.forward(
        **inputs,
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
    question,  # audio_array
    past_kv=None,
    input_mode="audio",
    use_audio_in_video=False,
    max_new_tokens: int = 256,
    streamer=None,
    abs_cache_position_id=0,
    kv_compression = False,
):
    conv = [{"role": "user", "content": [{"type": "audio", "audio": question},{"type" : "text","text":"Please answer the question after brief consideration, and keep your thought process extremely concise"}]}]
    # conv = [{"role": "user", "content": [{"type": "audio", "audio": question}]}]
    text = processor.apply_chat_template(conv, add_generation_prompt=True, tokenize=False)
    audios, images, videos = process_mm_info(conv, use_audio_in_video=use_audio_in_video)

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
        ).to(model.thinker.device).to(model.thinker.dtype)
        seq_length = inputs["input_ids"].shape[-1]
        # cache_position based on the compressed sequence length
        inputs["cache_position"] = torch.arange(cached_length, cached_length + seq_length, device=inputs["input_ids"].device)

    else:
        inputs = processor(
            text=text,
            audio=audios,
            images=images,
            videos=videos,
            return_tensors="pt",
            padding=True,
            use_audio_in_video=use_audio_in_video,
        ).to(model.thinker.device).to(model.thinker.dtype)

    # Create attention_mask: based on the compressed sequence length
    seq_length = inputs["input_ids"].shape[-1]

    if past_kv is not None:
        cached_length = past_kv.get_seq_length()
        inputs["attention_mask"] = torch.ones(1, cached_length + seq_length, dtype=torch.long, device=inputs["input_ids"].device)
    else:
        inputs["attention_mask"] = torch.ones(1, seq_length, dtype=torch.long, device=inputs["input_ids"].device)

    if kv_compression:
        inputs["abs_cache_position"] = torch.arange(abs_cache_position_id, abs_cache_position_id + seq_length, device=inputs["input_ids"].device)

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
    answer_ids = thinker_result.sequences[:, input_length:]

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

    # Set H2O parameters into config

    config = Qwen3OmniMoeConfig.from_pretrained(args.model_path)
    config.heavy_budget = args.heavy_budget
    config.recent_budget = args.recent_budget
    config.max_capacity_prompt = args.max_capacity_prompt
    config.window_size = args.window_size
    config.delay_interval = args.delay_interval
    config.delay_factor = args.delay_factor
    config.attention_sink = args.attention_sink
    config.recent_size_sllm = args.recent_size_sllm
    config.cache_size = args.cache_size
    config.segment_size = args.segment_size
    if args.h2o_merge:
        model = H2O_prob_merge_Qwen3OmniMoeForConditionalGeneration.from_pretrained(
            args.model_path,
            config=config,
            dtype="auto",
            device_map="auto",
            max_memory=max_mem,
            attn_implementation="sdpa",
        )
    elif args.visual:
        print("using visual")
        model=Qwen3omni_Visual.from_pretrained(
            args.model_path,
            config=config,
            dtype="auto",
            device_map="auto",
            max_memory=max_mem,
            attn_implementation="sdpa",
        )
    elif args.h2o_time_merge:
        model = H2O_time_merge_Qwen3OmniMoeForConditionalGeneration.from_pretrained(
            args.model_path,
            config=config,
            dtype="auto",
            device_map="auto",
            max_memory=max_mem,
            attn_implementation="sdpa",
        )
    elif args.h2o_ongen_time_delay:
        model = H2O_nogen_time_delay_origin_Qwen3OmniMoeForConditionalGeneration.from_pretrained(
            args.model_path,
            config=config,
            dtype="auto",
            device_map="auto",
            max_memory=max_mem,
            attn_implementation="sdpa",
        )

    elif args.h2o_new:
        model = H2O_new_Qwen3OmniMoeForConditionalGeneration.from_pretrained(
            args.model_path,
            config=config,
            dtype="auto",
            device_map="auto",
            max_memory=max_mem,
            attn_implementation="sdpa",
        )
    elif args.h2o_time_delay_new:
        model = H2O_new_time_delay_Qwen3OmniMoeForConditionalGeneration.from_pretrained(
            args.model_path,
            config=config,
            dtype="auto",
            device_map="auto",
            max_memory=max_mem,
            attn_implementation="sdpa",
        )
    elif args.streamingllm:
        print("using streamingllm")
        config.start_size = args.attention_sink
        config.recent_size = args.recent_size_sllm
        model = StreamingQwen3OmniMoeForConditionalGeneration.from_pretrained(
            args.model_path,
            config=config,
            dtype="auto",
            device_map="auto",
            max_memory=max_mem,
            attn_implementation="sdpa",
        )
    elif args.h2o_time_delay:
        model = H2O_time_delay_Qwen3OmniMoeForConditionalGeneration.from_pretrained(
            args.model_path,
            config=config,
            dtype="auto",
            device_map="auto",
            max_memory=max_mem,
            attn_implementation="sdpa",
        )
    elif args.h2o_time_delay_orign:
        model = H2O_new_time_delay_origin_Qwen3OmniMoeForConditionalGeneration.from_pretrained(
            args.model_path,
            config=config,
            dtype="auto",
            device_map="auto",
            max_memory=max_mem,
            attn_implementation="sdpa",
        )
    elif args.snapkv:
        model = SnapKVQwen3OmniMoeForConditionalGeneration.from_pretrained(
            args.model_path,
            config=config,
            dtype="auto",
            device_map="auto",
            max_memory=max_mem,
            attn_implementation="sdpa",
        )
    elif args.only_stages2:
        print("using only stages2")
        model = Audio2text_only_Stage2.from_pretrained(
            args.model_path,
            config=config,
            dtype="auto",
            device_map="auto",
            max_memory=max_mem,
            attn_implementation="sdpa",
        )
    elif args.h2o_standard:
        model = H2OQwen3OmniMoeForConditionalGeneration.from_pretrained(
            args.model_path,
            config=config,
            dtype="auto",
            device_map="auto",
            max_memory=max_mem,
            attn_implementation="sdpa",
        )
    elif args.chunkkv:
        model = ChunkKVQwen3OmniMoeForConditionalGeneration.from_pretrained(
            args.model_path,
            config=config,
            dtype="auto",
            device_map="auto",
            max_memory=max_mem,
            attn_implementation="sdpa",
        )
    elif args.cam:
        config = Qwen3OmniMoeConfig.from_pretrained(args.model_path)
        config.start_size = args.start_size
        config.recent_size = args.recent_size
        model = CAMQwen3OmniMoeForConditionalGeneration.from_pretrained(
            args.model_path,
            config=config,
            dtype="auto",
            device_map="auto",
            max_memory=max_mem,
            attn_implementation="sdpa",
        )
    elif args.l2norm:
        config = Qwen3OmniMoeConfig.from_pretrained(args.model_path)
        config.max_capacity_prompt = args.max_capacity_prompt
        model = L2NormQwen3OmniMoeForConditionalGeneration.from_pretrained(
            args.model_path,
            config=config,
            dtype="auto",
            device_map="auto",
            max_memory=max_mem,
            attn_implementation="sdpa",
        )
    elif args.pyramid_kv:
        print("using pramid kv")
        model = PyramidKVQwen3OmniMoeForConditionalGeneration.from_pretrained(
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
    processor = MyQwen3OmniMoeProcessor.from_pretrained(args.model_path)

    ds_content = load_from_disk(args.datasets_content)
    ds_qa = load_from_disk(args.datasets_qa)
    print("all qa samples: ", len(ds_qa))

    out_f = open(args.output_jsonl, "a", encoding="utf-8")
    initial_model_memory_gb = get_current_memory_gb()
    # Save a clean history KV cache per session_id (excluding any question/answer)
    session_history_kv_cache = {}  # {session_id: (past_kv, abs_cache_position_id, history_total_duration)}
    processed = 0

    for idx, sample in enumerate(ds_qa):
        if idx < args.start_idx:
            continue
        if idx >= args.max_samples:
            break
        print("testing on sample: ", idx)
        session_id = sample['session_id']
        question_id = sample['question_id']
        question = sample['question']
        correct_answer = sample.get('answer', None)
        question_audio = sample['Question_wav']['array']
        history_duration = sample.get('HistoryDuration', None)
        options = sample.get('Options', None)

        # Each QA test should start from a clean history KV cache (excluding the previous question/answer)
        if session_id not in session_history_kv_cache:
            print(f"new session {session_id}, building history kv")
            # Reset the kv_cache state of all attention layers (a new session needs to reset hh_score, etc.)
            if hasattr(model, 'reset_kv_cache_scores'):
                model.reset_kv_cache_scores()
            raw_history = build_history_for_session(ds_content, session_id, args.max_duration)
            abs_cache_position_id = 0
            history_msgs = [format_history_item(it) for it in raw_history]

            history_total_duration = sum(_calculate_audio_duration(it['audio']['array'], 16000) for it in raw_history)

            # Build the history KV cache
            past_kv = None
            if args.build_history:
                for msg_idx, msg in enumerate(history_msgs):
                    print("text: ", raw_history[msg_idx]['text'])
                    past_kv, abs_cache_position_id = advance_kv(
                        model, processor, msg,
                        past_kv=past_kv,
                        abs_cache_position_id=abs_cache_position_id,
                        use_audio_in_video=False,
                        kv_compression=args.kv_compression,
                        noise_snr_db=args.noise_snr_db,
                    )
                    avg_length = get_avg_kv_cache_length(past_kv)
                    print("past_kv avg length: ", avg_length)

            # Save the clean history KV cache (deep copy to avoid being modified by subsequent operations)
            if past_kv is not None:
                session_history_kv_cache[session_id] = (
                    copy.deepcopy(past_kv),
                    abs_cache_position_id,
                    history_total_duration
                )
            else:
                session_history_kv_cache[session_id] = (None, abs_cache_position_id, history_total_duration)
        elif args.kv_compression and args.pre_clean:
            # Update hh_score to previous_hh_score
            # assert model.thinker.config.num_hidden_layers == len(model.thinker.model.layers)
            for layer_idx in range(len(model.thinker.model.layers)):
                model.thinker.model.layers[layer_idx].self_attn.kv_cache.hh_score = model.thinker.model.layers[layer_idx].self_attn.kv_cache.pre_hh_score
        # Start from the saved clean history KV cache (each QA test is independent)
        past_kv, abs_cache_position_id, history_total_duration = session_history_kv_cache[session_id]
        if past_kv is not None:
            # Deep copy to ensure each QA test uses an independent KV cache
            past_kv = copy.deepcopy(past_kv)
            avg_length = get_avg_kv_cache_length(past_kv)
            print(f"using clean history kv cache for session {session_id}, avg length: {avg_length}")
        else:
            print(f"no history kv cache for session {session_id}")

        # Record memory before generation
        after_data_memory_gb = get_current_memory_gb()
        mem_before = get_current_memory_gb()

        streamer = FirstTokenStreamer(skip_prompt=True)
        print("question: ", question)
        # Note: qa_generate returns an updated past_kv (containing question and answer), but we do not use it
        # because we want each QA test to be independent and not accumulate question/answer
        model_output, _, first_token_time, tokens_per_second = qa_generate(
            model=model,
            processor=processor,
            question=question_audio,
            past_kv=past_kv,  # start from the clean history KV cache
            input_mode="audio",
            use_audio_in_video=False,
            max_new_tokens=args.max_new_tokens,
            streamer=streamer,
            abs_cache_position_id=abs_cache_position_id,
            kv_compression=args.kv_compression
        )

        mem_after = get_current_memory_gb()
        max_generate_memory_gb = max(mem_after, mem_before, get_max_memory_gb())

        out = {
            "session_id": session_id,
            "question_id": question_id,
            "question": question,
            "model_output": model_output,
            "correct_answer": correct_answer,
            "history_duration": history_duration,
            "options": options if options else [],
            "initial_model_memory_gb": initial_model_memory_gb,
            "after_data_memory_gb": after_data_memory_gb,
            "max_generate_memory_gb": max_generate_memory_gb,
            "history_total_duration": history_total_duration,
            "first_token_time": first_token_time,
            "tokens_per_second": tokens_per_second,
            "heavy_budget": args.heavy_budget,
            "recent_budget": args.recent_budget,
            "past_key_values" : past_kv.get_seq_length()
        }

        out_f.write(json.dumps(out, ensure_ascii=False) + "\n")
        out_f.flush()
        processed += 1
        print("sample: ", idx, "output has written to jsonl. \n")

    out_f.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, default=os.environ.get("VOXZIP_MODEL_PATH", "Qwen3-Omni-30B-A3B-Instruct"))


    parser.add_argument("--datasets_content", type=str, default=os.environ.get("VOXZIP_DATA_DIR", "/mnt/dolphinfs/hdd_pool/docker/user/hadoop-fsprisk/telemarketing/jiawenxu02/KVCompression/data/Vox-Infinity/Ultra-Multi-Turn-Dialogues"))
    parser.add_argument("--datasets_qa", type=str, default=os.environ.get("VOXZIP_DATA_DIR", "/mnt/dolphinfs/hdd_pool/docker/user/hadoop-fsprisk/telemarketing/jiawenxu02/KVCompression/data/Vox-Infinity-QA/Ultra-Multi-Turn-Dialogues"))
    parser.add_argument("--output_jsonl", type=str, default=os.environ.get("VOXZIP_OUTPUT_DIR", "/mnt/dolphinfs/hdd_pool/docker/user/hadoop-fsprisk/telemarketing/jiawenxu02/KVCompression/Qwen3omni/results/Vox/noise_test/Ultra/orgin_5db.jsonl"))
    parser.add_argument("--visible_devices", type=str, default="3,4")
    parser.add_argument("--heavy_budget", type=int, default=1100, help="H2O heavy-hitter budget")
    parser.add_argument("--recent_budget", type=int, default=200, help="H2O recent budget")


    parser.add_argument("--max_samples", type=int, default=500)
    parser.add_argument("--start_idx", type=int, default=0)

    parser.add_argument("--gpu_mem", type=str, default="80GiB")
    parser.add_argument("--cpu_mem", type=str, default="64GiB")
    parser.add_argument("--build_history", default=True, action="store_true")
    parser.add_argument("--max_new_tokens", type=int, default=2000)
    parser.add_argument("--max_duration", type=float, default=None)

    parser.add_argument("--kv_compression",default=False)
    #standard kv compression method
    parser.add_argument("--only_stages2", default=False)

    parser.add_argument("--h2o_standard",default=False,help="standard h2o compression")
    parser.add_argument("--h2o_new",default=False, help="new h2o compression")


    parser.add_argument("--snapkv",default=False, help="standard snapkv compression")
    parser.add_argument("--max_capacity_prompt", default=800, help="max prompt size of snapkv")
    # parser.add_argument("--window_size", default=32, help="window size of snapkv")

    parser.add_argument("--cam", default = False)
    parser.add_argument("--start_size", default=96)
    parser.add_argument("--recent_size", default=800)

    parser.add_argument("--streamingllm",default=False, help="standard streamingllm compression")
    parser.add_argument("--attention_sink", default=16, help="attention sink num")
    parser.add_argument("--recent_size_sllm", default=1000, help="recent_size of SLLM")

    parser.add_argument("--pyramid_kv", default=False, help="standard pyramid kv compression")
    #arugument of pyramid kv is same as snapkv

    parser.add_argument("--l2norm",default=False)

    #ours method ablation
    parser.add_argument("--pre_clean",default=False)
    parser.add_argument("--h2o_time_delay", default=False, help="heavy-hitter & time delay")
    parser.add_argument("--delay_interval",default=10, help="delay length per delay")
    parser.add_argument("--delay_factor", default=0.95, help="delay ratio")

    parser.add_argument("--h2o_merge", default=False, help="heavy-hitter & kv merge")

    parser.add_argument("--h2o_time_merge",default=False, help="temporal merge")
    parser.add_argument("--h2o_time_delay_new",default=False)
    parser.add_argument("--h2o_time_delay_orign", default=False)
    parser.add_argument("--h2o_ongen_time_delay", default=False)

    parser.add_argument("--cache_size",default=3300)
    #ablation_kv_merge
    # parser.add_argument("h2o_time_merge",default=False)
    parser.add_argument("--chunkkv", default=False)
    parser.add_argument("--segment_size", default=40)
    parser.add_argument("--window_size",default=16)

    parser.add_argument("--visual",default=False)
    parser.add_argument("--noise_snr_db",        type=float, default=5,
                        help="SNR (dB) of white noise added to the history audio. "
                             "If not provided, no noise is added; 20 dB is mild noise (default recommended), "
                             "10 dB is noticeable noise, 0 dB means signal and noise are equally strong")
    args = parser.parse_args()
    main(args)

#/data/KVCompression/data/datasets--Exgc--Vox-Infinity-QA/snapshots/7b69f596bc1ccbaf810f8e0954c5e9bb2aa54514/Vox-Infinity-QA/Ultra-Multi-Turn-Dialogues
#/data/KVCompression/data/datasets--Exgc--Vox-Infinity-QA/snapshots/7b69f596bc1ccbaf810f8e0954c5e9bb2aa54514/Vox-Infinity-QA/Personal-MonoLogues
#/data/KVCompression/data/datasets--Exgc--Vox-Infinity-QA/snapshots/7b69f596bc1ccbaf810f8e0954c5e9bb2aa54514/Vox-Infinity-QA/Conversational
#/data/KVCompression/data/datasets--Exgc--Vox-Infinity-QA/snapshots/7b69f596bc1ccbaf810f8e0954c5e9bb2aa54514/Vox-Infinity-QA/Beyond-Semantic-Dialogues

#datasets_content
#/data/KVCompression/data/datasets--vox-infinity--Vox-Infinity/snapshots/99d1ab2baeb0670192936cf199d5350119401e9b/Vox-Infinity/Beyond-Semantic-Dialogues
#/data/KVCompression/data/datasets--vox-infinity--Vox-Infinity/snapshots/99d1ab2baeb0670192936cf199d5350119401e9b/Vox-Infinity/Conversational
#/data/KVCompression/data/datasets--vox-infinity--Vox-Infinity/snapshots/99d1ab2baeb0670192936cf199d5350119401e9b/Vox-Infinity/Personal-MonoLogues
#/data/KVCompression/data/datasets--vox-infinity--Vox-Infinity/snapshots/99d1ab2baeb0670192936cf199d5350119401e9b/Vox-Infinity/Ultra-Multi-Turn-Dialogues
