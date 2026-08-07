


import argparse
import array
import copy
import json
import os
import time
from typing import List, Dict, Any
import pandas as pd

import torch
from datasets import load_from_disk
import numpy as np
import librosa
from transformers import Qwen3OmniMoeForConditionalGeneration
from utils.custom_processor import MyQwen3OmniMoeProcessor
from qwen_omni_utils import process_mm_info

system_prompts = {
    "race" : "Listen to this audio of a passage being read aloud, then answer the multiple-choice question based solely on the information from the audio.",
    "GTZAN" : "You are a helpful assistant that analyzes music audio to identify genres. Please listen to the audio carefully and classify the music genre."
}

def get_prompt(task_name ,question,question_raw, content, options) :
    # Convert task_name to lowercase and replace underscores with hyphens (unified format)
    #missing LibriSpeech ASR
    task_name_lower = task_name.lower().replace('_', '-') if task_name else ""

    if task_name_lower == "race":
        conv = [{
        "role": "system",
        "content": [
            {"type": "text", "text": "Listen to this audio of a passage being read aloud, then answer the multiple-choice question based solely on the information from the audio."}
        ]
        },
        {
            "role": "user",
            "content":
            [{"type": "text", "text": question}, {"type": "audio", "audio": content}]
        }]
    elif task_name_lower == "gtzan":
        conv = [{
        "role": "system",
        "content": [
            {"type": "text", "text": "You are a helpful assistant that analyzes music audio to identify genres. Please listen to the audio carefully and classify the music genre. "}
        ]
        },
        {
            "role": "user",
            "content":
            [{"type": "text", "text": f"Listen to this audio segment and identify the music genre based on what you hear. {options} Respond with only the letter of your answer (A, B, C, or D)."}, {"type": "audio", "audio": content}]
        }]
    elif task_name_lower == "desed":
        conv = [{
        "role": "system",
        "content": [
            {"type": "text", "text": "You are a helpful assistant that analyzes audio to detect and classify sound events. Please listen carefully and select the most appropriate answer from the given choices. "}
        ]
        },
        {
            "role": "user",
            "content":
            [{"type": "text", "text": f"Please listen to the audio and select the correct answer. Reply with only the letter (A, B, C, or D). question : {question_raw}, options: {options}"}, {"type": "audio", "audio": content}]
        }]
    elif task_name_lower == "had":
        conv = [{
        "role": "system",
        "content": [
            {"type": "text", "text": "You are a helpful assistant that analyzes audio to detect authenticity. Please listen to the audio carefully and determine if it is real or contains synthetic/fake content."}
        ]
        },
        {
            "role": "user",
            "content":
            [{"type": "text", "text": f"{question_raw}. {options}.\n Respond with only the letter of your answer (A or B)."}, {"type": "audio", "audio": content}]
        }]
    elif task_name_lower == "slue":
        conv = [{
        "role": "system",
        "content": [
            {"type": "text", "text": "You are a helpful assistant that analyzes audio to answer questions about named entities. Please listen to the audio and select the correct answer. Reply with only the letter (A, B, C, or D)."}
        ]
        },
        {
            "role": "user",
            "content":
            [{"type": "text", "text": f"{question_raw}. {options}.\n"}, {"type": "audio", "audio": content}]
        }]
    elif task_name_lower == "tau":
        conv = [{
        "role": "system",
        "content": [
            {"type": "text", "text": "You are a helpful assistant that analyzes urban soundscape audio to identify acoustic scenes. Please listen to the audio carefully and classify the scene type."}
        ]
        },
        {
            "role": "user",
            "content":
            [{"type": "text", "text": f"Listen to this audio and identify the acoustic scene. Choose the most appropriate option. {options}.\n Respond with only the letter of your answer (A, B, C, or D)."}, {"type": "audio", "audio": content}]
        }]
    elif task_name_lower == "voxceleb-gender": #VoxCeleb-Gender
        conv = [{
        "role": "system",
        "content": [
            {"type": "text", "text": "You are a helpful assistant that analyzes audio to identify speaker characteristics. Please Listen to this audio and identify the speaker's gender."}
        ]
        },
        {
            "role": "user",
            "content":
            [{"type": "text", "text": f"Is this a male or female voice? If it is a male, answer 'a'. If it is a female, answer 'b'. Answer with only 'a' or 'b'."}, {"type": "audio", "audio": content}]
        }]
    elif task_name_lower == "vesus": #VESUS
        conv = [{
        "role": "system",
        "content": [
            {"type": "text", "text": "You are a helpful assistant that analyzes audio to answer questions about emotions. Please listen to the audio carefully and select the correct answer."}
        ]
        },
        {
            "role": "user",
            "content":
            [{"type": "text", "text": f"{question} \n {options} \n please select the correct answer(A, B, C or D). "}, {"type": "audio", "audio": content}]
        }]
    elif task_name_lower == "voxceleb-age": #VoxCeleb-Age
        conv = [{
        "role": "system",
        "content": [
            {"type": "text", "text": "You are a helpful assistant that analyzes speaker demographics. Please listen to this audio and identify the speaker's age group. Choose the most appropriate option: (a) Young Adult (18-30), (b) Early Career (31-40), (c) Mid Career (41-50), (d) Senior (51-70), (e) Elderly (71+). Answer with only the letter (a, b, c, d, or e)."}
        ]
        },
        {
            "role": "user",
            "content":
            [{"type": "text", "text": f"{question} \n {options} \n pPlease select the correct answer (A, B, C, D, or E). "}, {"type": "audio", "audio": content}]
        }]
    else:
        pass
    return conv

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


def get_current_memory_gb(devices=None):
    """Get current GPU memory usage (GB)

    Args:
        devices: optional, the device(s) to query. Can be:
            - None: sum over all GPUs by default
            - int: a single device index, e.g. 0, 1, 2
            - List[int]: a list of device indices, e.g. [0, 1, 2]

    Returns:
        Sum of memory usage across the specified devices (GB)
    """
    if devices is None:
        devices = list(range(torch.cuda.device_count()))
    elif isinstance(devices, int):
        devices = [devices]

    total_memory = 0
    for device_id in devices:
        total_memory += torch.cuda.memory_allocated(device=device_id)
    return round(total_memory / (1024 ** 3), 4)


def get_max_memory_gb(devices=None):
    """Get peak GPU memory usage (GB)

    Args:
        devices: optional, the device(s) to query. Can be:
            - None: sum over all GPUs by default
            - int: a single device index, e.g. 0, 1, 2
            - List[int]: a list of device indices, e.g. [0, 1, 2]

    Returns:
        Sum of peak memory usage across the specified devices (GB)
    """
    if devices is None:
        # Return the sum over all GPUs by default
        devices = list(range(torch.cuda.device_count()))
    elif isinstance(devices, int):
        # Single device, convert to a list
        devices = [devices]
    # When devices is already a list, use it directly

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
    labels = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H']  # support up to 8 options

    for i, option in enumerate(option_list):
        if i < len(labels):
            formatted_options.append(f"{labels[i]}: {option}")
        else:
            # If there are more than 8 options, use numbers
            formatted_options.append(f"{i+1}: {option}")

    return "\n".join(formatted_options)


@torch.no_grad()
def qa_generate(
    model,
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
):
    # If content is a string path, first load it as a numpy array
    if isinstance(content, str):
        if not os.path.exists(content):
            raise FileNotFoundError(f"Audio file not found: {content}")
        content, _ = librosa.load(content, sr=16000)
        print(f"Loaded audio from path, shape: {content.shape}, duration: {len(content)/16000:.2f}s")
    elif not isinstance(content, np.ndarray):
        raise ValueError(f"content must be either a file path (str) or numpy array, got {type(content)}")
    history_total_duration = len(content) / 16000
    # Format options into A/B/C/D format
    formatted_options = format_options(options)
    question_raw = question
    question = question + "\n\nPlease choose one from the following options:\n" + formatted_options + "Respond with only the letter of your answer (A, B, C, or D)"
    conv =  get_prompt(task_name, question,question_raw, content, formatted_options)

    text = processor.apply_chat_template(conv, add_generation_prompt=True, tokenize=False)
    audios, images, videos = process_mm_info(conv, use_audio_in_video=use_audio_in_video)
    print("text in qa_generate:\n")
    print(text)
    if past_kv is not None:
        if hasattr(past_kv, 'get_seq_length'):
            cached_length = past_kv.get_seq_length()
        else:
            cached_length = past_kv[0][0].shape[-2] if past_kv and len(past_kv) > 0 and len(past_kv[0]) > 0 else 0

        print(f"Debug qa_generate: cached_length={cached_length}, text_new length={len(text)}, audio length={len(question) if input_mode == 'audio' else 0}")

        inputs = processor(
            text=text,  # only the text of the new message
            audio=audios,  # only the audio of the new message
            images=images,
            videos=videos,
            return_tensors="pt",
            padding=True,
            use_audio_in_video=use_audio_in_video,
        ).to(model.thinker.device).to(model.thinker.dtype)
        seq_length = inputs["input_ids"].shape[-1]  # number of tokens of the new message
        inputs["cache_position"] = torch.arange(cached_length, cached_length + seq_length, device=inputs["input_ids"].device)
        print(f"Debug qa_generate: input_ids shape={inputs['input_ids'].shape}, seq_length={seq_length}")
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

    # Create attention_mask: batch_size=1, all tokens are valid, create an all-1 mask directly
    seq_length = inputs["input_ids"].shape[-1]

    if past_kv is not None:
        cached_length = past_kv.get_seq_length() if hasattr(past_kv, 'get_seq_length') else (past_kv[0][0].shape[-2] if past_kv and len(past_kv) > 0 and len(past_kv[0]) > 0 else 0)
        # batch_size=1, all tokens are valid
        inputs["attention_mask"] = torch.ones(1, cached_length + seq_length, dtype=torch.long, device=inputs["input_ids"].device)
    else:
        # batch_size=1, all tokens are valid
        inputs["attention_mask"] = torch.ones(1, seq_length, dtype=torch.long, device=inputs["input_ids"].device)

    generate_kwargs = {
        **inputs,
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

    input_length = inputs["input_ids"].shape[1]
    answer_ids = thinker_result.sequences[:,input_length:]

    # Debug info: check the lengths of input and output
    if past_kv is not None:
        cached_length = past_kv.get_seq_length() if hasattr(past_kv, 'get_seq_length') else (past_kv[0][0].shape[-2] if past_kv and len(past_kv) > 0 and len(past_kv[0]) > 0 else 0)
        print(f"Debug: cached_length={cached_length}, input_length={input_length}, sequences_length={thinker_result.sequences.shape[1]}, answer_length={answer_ids.shape[1]}")

    answer = processor.batch_decode(
        answer_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False
    )[0]

    first_token_time = streamer.first_token_time if streamer is not None else None
    tokens_per_second = streamer.get_tokens_per_second() if streamer is not None else None
    return answer, thinker_result.past_key_values, first_token_time, tokens_per_second, history_total_duration


def main(args):
    if args.visible_devices:
        os.environ["CUDA_VISIBLE_DEVICES"] = args.visible_devices

    max_mem = {i: args.gpu_mem for i in range(torch.cuda.device_count())}
    max_mem["cpu"] = args.cpu_mem

    model = Qwen3OmniMoeForConditionalGeneration.from_pretrained(
        args.model_path,
        dtype="auto",
        device_map="auto",
        max_memory=max_mem,
        attn_implementation="sdpa",
    )
    processor = MyQwen3OmniMoeProcessor.from_pretrained(args.model_path)


    csv_path = "/mnt/dolphinfs/hdd_pool/docker/user/hadoop-fsprisk/telemarketing/jiawenxu02/KVCompression/Qwen3omni/AudioMarathon/test.csv"
    datasets = pd.read_csv(csv_path)
    datasets = datasets[datasets['dataset_name'] == args.task_name]
    print("all qa samples: ", len(datasets))

    out_f = open(args.output_jsonl, "a", encoding="utf-8")
    initial_model_memory_gb = get_current_memory_gb()

    # Compute the target number of samples: max_samples or the maximum sample count of the dataset (starting from start_idx)
    total_available = len(datasets) - args.start_idx
    target_samples = min(args.max_samples, total_available)
    processed_count = 0  # number of samples actually processed (samples whose audio file exists)

    for idx,  (_, sample) in enumerate(datasets.iterrows()):
        if idx < args.start_idx:
            continue
        # If enough samples have been processed, stop
        if processed_count >= target_samples:
            break

        question = sample['question']
        audio_path = sample['audio_path']
        options = sample['options']
        answer = sample['answer']
        duration = sample['duration']

        audio_path = os.path.join(args.audio_dir, audio_path)

        # Check whether the audio file exists; if not, skip it
        if not os.path.exists(audio_path):
            print(f"Warning: Audio file not found at index {idx}, skipping: {audio_path}")
            continue

        print(f"testing on sample {idx} (processed: {processed_count + 1}/{target_samples})")
        history_total_duration = 0
        # Record memory before generation
        after_data_memory_gb = get_current_memory_gb()
        mem_before = get_current_memory_gb()

        streamer = FirstTokenStreamer(skip_prompt=True)
        print("question: ", question)
        model_output, past_kv, first_token_time, tokens_per_second, history_total_duration = qa_generate(
            model=model,
            processor=processor,
            question=question,
            content = audio_path,
            options = options,
            input_mode="audio",
            use_audio_in_video=False,
            max_new_tokens=args.max_new_tokens,
            streamer=streamer,
            task_name = args.task_name
        )
        # Compute the past_kv length (with exception handling)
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
            "history_total_duration": history_total_duration,
            "first_token_time": first_token_time,
            "tokens_per_second": tokens_per_second,
            "past_kv_length" : past_kv_length
        }

        out_f.write(json.dumps(out, ensure_ascii=False) + "\n")
        out_f.flush()  # flush after each write to ensure real-time write to disk
        processed_count += 1  # number of successfully processed samples +1
        print(f"sample: {idx}, output has written to jsonl. (processed: {processed_count}/{target_samples})\n")

    out_f.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, default="Qwen3-Omni-30B-A3B-Thinking")
    parser.add_argument("--output_jsonl", type=str, default=os.environ.get("VOXZIP_OUTPUT_DIR", "/mnt/dolphinfs/hdd_pool/docker/user/hadoop-fsprisk/telemarketing/jiawenxu02/KVCompression/Qwen3omni/results/AudioMarathon/Qwen3-thinking/audio-only/GTZAN_fullkv-thinking.jsonl"))
    parser.add_argument("--max_samples", type=int, default=500, help="maximum number of samples to process")
    parser.add_argument("--start_idx", type=int, default=50, help="start testing from this QA sample index (0-based)")
    parser.add_argument("--visible_devices", type=str, default="4,5")
    parser.add_argument("--gpu_mem", type=str, default="80GiB")
    parser.add_argument("--cpu_mem", type=str, default="64GiB")
    parser.add_argument("--build_history",default=True, action="store_true", help="whether to warm up the KV cache turn by turn over the history")
    parser.add_argument("--max_new_tokens", type=int, default=2000, help="maximum number of new tokens to generate")
    parser.add_argument("--max_duration", type=float, default=None, help="maximum history audio duration (seconds), filtered from the end")
    parser.add_argument("--task_name", type=str, default="GTZAN", help="task name")
    parser.add_argument("--audio_dir", type=str, default=os.environ.get("VOXZIP_AUDIOMARATHON_DATA", "/mnt/dolphinfs/hdd_pool/docker/user/hadoop-fsprisk/telemarketing/jiawenxu02/KVCompression/Qwen3omni/AudioMarathon"), help="audio folder")
    args = parser.parse_args()
    main(args)

# /mnt/dolphinfs/hdd_pool/docker/user/hadoop-fsprisk/telemarketing/jiawenxu02/KVCompression/Qwen3omni/AudioMarathon
# /mnt/dolphinfs/hdd_pool/docker/user/hadoop-fsprisk/telemarketing/jiawenxu02/KVCompression/Qwen3omni/AudioMarathon/test.csv
# VESUS->25
