#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Qwen3-Omni IEMOCAP multi-turn dialogue evaluation (QA read from jsonl)

Logic:
1) Group history dialogues by dialog_id from datasets_content (arrow_dataset)
2) Read datasets_qa from jsonl (fields: dialog_id, question_id, question, correct_answer, options)
3) Forward history turns to accumulate the KV cache
4) The question is directly provided as text (no audio needed)
5) --text_only: history also uses text instead of audio
"""

import argparse
import json
import os
import time
import copy
from collections import defaultdict
from typing import List, Dict, Any
from transformers import Qwen3OmniMoeConfig
import torch
from datasets import load_from_disk
import numpy as np
from utils.custom_processor import MyQwen3OmniMoeProcessor
from qwen_omni_utils import process_mm_info
from transformers import Qwen3OmniMoeForConditionalGeneration


class FirstTokenStreamer:
    def __init__(self, skip_prompt: bool = True):
        self.skip_prompt = skip_prompt
        self.first_token_time = None
        self.start_time = None
        self.end_time = None
        self.next_tokens_are_prompt = True
        self.generated_tokens_count = 0

    def put(self, value):
        if len(value.shape) > 1 and value.shape[0] > 1:
            raise ValueError("FirstTokenStreamer only supports batch size 1")
        elif len(value.shape) > 1:
            value = value[0]
        if self.skip_prompt and self.next_tokens_are_prompt:
            self.next_tokens_are_prompt = False
            return
        if self.first_token_time is None and self.start_time is not None:
            self.first_token_time = time.time() - self.start_time
        if isinstance(value, torch.Tensor):
            self.generated_tokens_count += value.numel()
        elif isinstance(value, (list, tuple)):
            self.generated_tokens_count += len(value)
        else:
            self.generated_tokens_count += 1

    def end(self):
        self.end_time = time.time()

    def reset(self):
        self.start_time = time.time()
        self.end_time = None
        self.first_token_time = None
        self.next_tokens_are_prompt = True
        self.generated_tokens_count = 0

    def get_tokens_per_second(self):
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
    return 0.0


def get_avg_kv_cache_length(past_kv):
    if past_kv is None:
        return 0.0
    if hasattr(past_kv, 'layers'):
        total_length, num_layers = 0, 0
        for layer_cache in past_kv.layers:
            if hasattr(layer_cache, 'keys') and layer_cache.keys is not None:
                total_length += layer_cache.keys.shape[-2]
                num_layers += 1
        return total_length / num_layers if num_layers > 0 else 0.0
    return past_kv.get_seq_length() if hasattr(past_kv, 'get_seq_length') else 0.0


def get_current_memory_gb(devices=None):
    if devices is None:
        devices = list(range(torch.cuda.device_count()))
    elif isinstance(devices, int):
        devices = [devices]
    return round(sum(torch.cuda.memory_allocated(d) for d in devices) / (1024 ** 3), 4)


def get_max_memory_gb(devices=None):
    if devices is None:
        devices = list(range(torch.cuda.device_count()))
    elif isinstance(devices, int):
        devices = [devices]
    return round(sum(torch.cuda.max_memory_allocated(d) for d in devices) / (1024 ** 3), 4)


def build_dialogs_from_dataset(ds) -> Dict[str, List[Dict]]:
    dialogs = defaultdict(list)
    for item in ds:
        dialogs[item['dialog_id']].append(item)
    for did in dialogs:
        dialogs[did].sort(key=lambda x: x['turn_id'])
    return dict(dialogs)


def build_qa_index_from_jsonl(jsonl_path: str) -> Dict[str, List[Dict]]:
    index = defaultdict(list)
    with open(jsonl_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                item = json.loads(line)
                index[item['dialog_id']].append(item)
    return dict(index)


def format_history_item_audio(item, human_speaker: str) -> Dict[str, Any]:
    role = "user" if item['speaker'] == human_speaker else "assistant"
    return {"role": role, "content": [{"type": "audio", "audio": item['audio']['array']}]}


def format_history_item_text(item, human_speaker: str) -> Dict[str, Any]:
    role = "user" if item['speaker'] == human_speaker else "assistant"
    return {"role": role, "content": [{"type": "text", "text": item['text']}]}


@torch.no_grad()
def advance_kv(model, processor, message, past_kv=None, use_audio_in_video=False, abs_cache_position_id=0):
    conv = [message]
    text = processor.apply_chat_template(conv, add_generation_prompt=False, tokenize=False)
    cached_length = past_kv.get_seq_length() if past_kv is not None else 0
    audio, image, video = process_mm_info(conv, use_audio_in_video=use_audio_in_video)
    inputs = processor(
        text=text, audio=audio, images=image, videos=video,
        return_tensors="pt", padding=True, use_audio_in_video=use_audio_in_video,
    ).to(model.thinker.device).to(model.thinker.dtype)
    seq_length = inputs["input_ids"].shape[-1]
    inputs["cache_position"] = torch.arange(cached_length, cached_length + seq_length, device=inputs["input_ids"].device)
    if past_kv is not None:
        cached_length = past_kv.get_seq_length()
        inputs["attention_mask"] = torch.ones(1, cached_length + seq_length, dtype=torch.long, device=inputs["input_ids"].device)
    else:
        inputs["attention_mask"] = torch.ones(1, seq_length, dtype=torch.long, device=inputs["input_ids"].device)
    inputs["image_grid_thw"] = None
    inputs["video_grid_thw"] = None
    outputs = model.thinker.forward(**inputs, use_cache=True, past_key_values=past_kv, max_new_tokens=1)
    return outputs.past_key_values, abs_cache_position_id + seq_length


@torch.no_grad()
def qa_generate_text(model, processor, question_text: str, past_kv=None,
                     max_new_tokens=256, streamer=None, abs_cache_position_id=0):
    conv = [{"role": "user", "content": [
        {"type": "text", "text": question_text},
        {"type": "text", "text": "Please answer the question after brief consideration, and keep your thought process extremely concise"},
    ]}]
    text = processor.apply_chat_template(conv, add_generation_prompt=True, tokenize=False)
    audios, images, videos = process_mm_info(conv, use_audio_in_video=False)
    inputs = processor(
        text=text, audio=audios, images=images, videos=videos,
        return_tensors="pt", padding=True, use_audio_in_video=False,
    ).to(model.thinker.device).to(model.thinker.dtype)
    seq_length = inputs["input_ids"].shape[-1]
    if past_kv is not None:
        cached_length = past_kv.get_seq_length()
        inputs["cache_position"] = torch.arange(cached_length, cached_length + seq_length, device=inputs["input_ids"].device)
        inputs["attention_mask"] = torch.ones(1, cached_length + seq_length, dtype=torch.long, device=inputs["input_ids"].device)
    else:
        inputs["attention_mask"] = torch.ones(1, seq_length, dtype=torch.long, device=inputs["input_ids"].device)
    generate_kwargs = {
        **inputs,
        "use_cache": True,
        "past_key_values": past_kv,
        "return_dict_in_generate": True,
        "thinker_return_dict_in_generate": True,
        "thinker_max_new_tokens": max_new_tokens,
        "use_audio_in_video": False,
        "return_audio": False,
    }
    if streamer is not None:
        streamer.reset()
        generate_kwargs["streamer"] = streamer
    thinker_result, _ = model.generate(**generate_kwargs)
    input_length = inputs["input_ids"].shape[1]
    answer_ids = thinker_result.sequences[:, input_length:]
    answer = processor.batch_decode(answer_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]
    first_token_time = streamer.first_token_time if streamer is not None else None
    tokens_per_second = streamer.get_tokens_per_second() if streamer is not None else None
    return answer, thinker_result.past_key_values, first_token_time, tokens_per_second


def main(args):
    if args.visible_devices:
        os.environ["CUDA_VISIBLE_DEVICES"] = args.visible_devices

    max_mem = {i: args.gpu_mem for i in range(torch.cuda.device_count())}
    max_mem["cpu"] = args.cpu_mem

    config = Qwen3OmniMoeConfig.from_pretrained(args.model_path)
    model = Qwen3OmniMoeForConditionalGeneration.from_pretrained(
        args.model_path, config=config, dtype="auto", device_map="auto",
        max_memory=max_mem, attn_implementation="sdpa",
    )
    processor = MyQwen3OmniMoeProcessor.from_pretrained(args.model_path)

    ds_content = load_from_disk(args.datasets_content)
    print(f"Content turns: {len(ds_content)}")

    dialogs = build_dialogs_from_dataset(ds_content)
    qa_index = build_qa_index_from_jsonl(args.datasets_qa)
    print(f"QA dialogs: {len(qa_index)}, total QA: {sum(len(v) for v in qa_index.values())}")

    dialog_ids = sorted(did for did in dialogs if did in qa_index)
    print(f"Dialogs with QA: {len(dialog_ids)}")

    os.makedirs(os.path.dirname(os.path.abspath(args.output_jsonl)), exist_ok=True)
    out_f = open(args.output_jsonl, "a", encoding="utf-8")
    initial_model_memory_gb = get_current_memory_gb()

    dialog_history_kv_cache = {}
    processed = 0

    for idx, dialog_id in enumerate(dialog_ids):
        if processed >= args.max_samples:
            break

        turns = dialogs[dialog_id]
        qa_samples = qa_index[dialog_id]
        human_speaker = turns[0]['speaker']

        print(f"[{idx}] dialog_id={dialog_id}, turns={len(turns)}, qa={len(qa_samples)}")

        if dialog_id not in dialog_history_kv_cache:
            if args.text_only:
                print("text_only")
                history_msgs = [format_history_item_text(t, human_speaker) for t in turns]
            else:
                history_msgs = [format_history_item_audio(t, human_speaker) for t in turns]

            history_total_duration = sum(_calculate_audio_duration(t['audio']['array']) for t in turns)

            past_kv = None
            abs_cache_position_id = 0
            if args.build_history:
                for msg_idx, msg in enumerate(history_msgs):
                    print(f"  history [{msg_idx}]: {turns[msg_idx]['text'][:50]}")
                    past_kv, abs_cache_position_id = advance_kv(
                        model, processor, msg, past_kv=past_kv,
                        abs_cache_position_id=abs_cache_position_id,
                    )
                    print(f"  KV avg len: {get_avg_kv_cache_length(past_kv):.1f}")

            dialog_history_kv_cache[dialog_id] = (
                copy.deepcopy(past_kv) if past_kv is not None else None,
                abs_cache_position_id,
                history_total_duration,
            )

        past_kv_clean, abs_cache_position_id, history_total_duration = dialog_history_kv_cache[dialog_id]

        for qa in qa_samples:
            past_kv = copy.deepcopy(past_kv_clean) if past_kv_clean is not None else None

            mem_before = get_current_memory_gb()
            streamer = FirstTokenStreamer(skip_prompt=True)

            print(f"  QA [{qa['question_id']}]: {qa['question'][:70]}")

            model_output, _, first_token_time, tokens_per_second = qa_generate_text(
                model=model, processor=processor,
                question_text=qa['question'],
                past_kv=past_kv,
                max_new_tokens=args.max_new_tokens,
                streamer=streamer,
                abs_cache_position_id=abs_cache_position_id,
            )

            mem_after = get_current_memory_gb()
            max_generate_memory_gb = max(mem_after, mem_before, get_max_memory_gb())

            out = {
                "dialog_id":              dialog_id,
                "session_id":             qa.get('session_id', ''),
                "question_id":            qa['question_id'],
                "sentence_id":            qa['sentence_id'],
                "turn_index":             qa.get('turn_index', -1),
                "question":               qa['question'],
                "correct_answer":         qa['correct_answer'],
                "options":                qa['options'],
                "model_output":           model_output,
                "history_turns":          len(turns),
                "history_total_duration": history_total_duration,
                "text_only":              args.text_only,
                "initial_model_memory_gb": initial_model_memory_gb,
                "max_generate_memory_gb":  max_generate_memory_gb,
                "first_token_time":       first_token_time,
                "tokens_per_second":      tokens_per_second,
                "past_kv_length":         past_kv_clean.get_seq_length() if past_kv_clean is not None else 0,
            }

            out_f.write(json.dumps(out, ensure_ascii=False) + "\n")
            out_f.flush()
            processed += 1
            print(f"  -> {model_output[:80]}  (processed={processed})\n")

            if processed >= args.max_samples:
                break

    out_f.close()
    print(f"Done. Total processed: {processed}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, default=os.environ.get("VOXZIP_MODEL_PATH", "Qwen3-Omni-30B-A3B-Instruct"))
    parser.add_argument("--datasets_content", type=str,
                        default="/mnt/dolphinfs/hdd_pool/docker/user/hadoop-fsprisk/telemarketing/jiawenxu02/iemocap_dataset/syn_merge_new_0521")
    parser.add_argument("--datasets_qa", type=str,
                        default="/mnt/dolphinfs/hdd_pool/docker/user/hadoop-fsprisk/telemarketing/jiawenxu02/iemocap_dataset/gen_qa/syn_qa/filter_by_session_25%_syn/merged_syn_qa_update_session_history_duration.jsonl")
    parser.add_argument("--output_jsonl", type=str,
                        default=os.environ.get("VOXZIP_OUTPUT_DIR", "/mnt/dolphinfs/hdd_pool/docker/user/hadoop-fsprisk/telemarketing/jiawenxu02/KVCompression/Qwen3omni/results/IEMOCAP/fullkv_update/filter_syn_text.jsonl"))
    parser.add_argument("--visible_devices", type=str, default="0,1")
    parser.add_argument("--max_samples", type=int, default=6000)
    parser.add_argument("--start_idx", type=int, default=0)
    parser.add_argument("--gpu_mem", type=str, default="80GiB")
    parser.add_argument("--cpu_mem", type=str, default="64GiB")
    parser.add_argument("--build_history", default=True, action="store_true")
    parser.add_argument("--max_new_tokens", type=int, default=512)
    parser.add_argument("--text_only", action="store_true", default=True,
                        help="History uses text instead of audio")
    args = parser.parse_args()
    main(args)
