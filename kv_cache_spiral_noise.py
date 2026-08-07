import argparse
import json
import os
import time
from typing import List, Dict, Any
import pandas as pd
import torch
import numpy as np
import librosa
from kv_compression.snapkv.snapkv_qwen3_omni import SnapKVQwen3OmniMoeForConditionalGeneration
from utils.custom_processor import MyQwen3OmniMoeProcessor
from qwen_omni_utils import process_mm_info
from kv_compression.cam.CAM_qwen3_omni import CAMQwen3OmniMoeForConditionalGeneration
from kv_compression.streamingLLM.streaming_qwen3_omni import StreamingQwen3OmniMoeForConditionalGeneration
from kv_compression.pyramid.pyramid_kv import PyramidKVQwen3OmniMoeForConditionalGeneration
from kv_compression.l2norm_cluster.l2norm_qwen3_omni import L2NormQwen3OmniMoeForConditionalGeneration
from kv_compression.segKV.h2o_frame_contin import H2O_frame_contin_Qwen3OmniMoeForConditionalGeneration
from kv_compression.segKV.chunkkv import ChunkKVQwen3OmniMoeForConditionalGeneration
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

@torch.no_grad()
def qa_generate(
    model,
    processor,
    question,
    content,  # audio file path or numpy array
    options,
    past_kv=None,
    input_mode="audio",
    use_audio_in_video=False,
    max_new_tokens: int = 256,
    streamer=None,
    task_name=None,
    noise_snr_db=None,
):
    # If content is a string path, read it into a numpy array first
    if isinstance(content, str):
        if not os.path.exists(content):
            raise FileNotFoundError(f"Audio file not found: {content}")
        content, _ = librosa.load(content, sr=16000)
    # Add white noise (optional)
    if noise_snr_db is not None:
        content = add_white_noise(content, snr_db=noise_snr_db)
        print(f"[noise] added white noise at SNR={noise_snr_db} dB")

    formatted_options = format_options(options)
    question_text = (
        question
        + "\n\nPlease choose one from the following options:\n"
        + formatted_options
        + "\nRespond with only the letter of your answer (A, B, C, or D)."
    )

    conv = [
        {
            "role": "system",
            "content": [
                {
                    "type": "text",
                    "text": "You are a helpful audio QA assistant. Please listen to the audio and answer the multiple-choice question by selecting one of the given choices.",
                }
            ],
        },
        {
            "role": "user",
            "content": [
                {"type": "audio", "audio": content},
                {"type": "text", "text": question_text},
            ],
        },
    ]
    text = processor.apply_chat_template(conv, add_generation_prompt=True, tokenize=False)
    audios, images, videos = process_mm_info(conv, use_audio_in_video=use_audio_in_video)
    print(text)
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
    inputs["cache_position"] = torch.arange(0, seq_length, device=inputs["input_ids"].device)
    # inputs["abs_cache_position"] = torch.arange(0, seq_length, device=inputs["input_ids"].device)
    inputs["attention_mask"] = torch.ones(1, seq_length, dtype=torch.long, device=inputs["input_ids"].device)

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
    if past_kv is not None:
        cached_length = past_kv.get_seq_length() if hasattr(past_kv, "get_seq_length") else (past_kv[0][0].shape[-2] if past_kv and len(past_kv) > 0 and len(past_kv[0]) > 0 else 0)
        print(f"Debug: cached_length={cached_length}, input_length={input_length}, sequences_length={thinker_result.sequences.shape[1]}, answer_length={answer_ids.shape[1]}")

    answer = processor.batch_decode(
        answer_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False
    )[0]

    first_token_time = streamer.first_token_time if streamer is not None else None
    tokens_per_second = streamer.get_tokens_per_second() if streamer is not None else None
    return answer, thinker_result.past_key_values, first_token_time, tokens_per_second

def parse_spiral_choices(choices: list) -> tuple:
    """
    Parse the choices list in the spiral dataset (e.g. ['A. xxx', 'B. yyy', 'C. zzz', 'D. www'])
    and return (choice_a, choice_b, choice_c, choice_d) plus the options string ('|'-separated).
    """
    label_map = {}
    for item in choices:
        item = item.strip()
        if item and len(item) >= 3 and item[1] == '.':
            label = item[0].upper()  # 'A', 'B', 'C', 'D'
            text = item[2:].strip()
            label_map[label] = text
    choice_a = label_map.get('A', '')
    choice_b = label_map.get('B', '')
    choice_c = label_map.get('C', '')
    choice_d = label_map.get('D', '')
    options_list = [v for v in [choice_a, choice_b, choice_c, choice_d] if v]
    options = " | ".join(options_list)
    return choice_a, choice_b, choice_c, choice_d, options


def parse_spiral_correct_answer(correct_answer: str) -> str:
    """
    Extract the letter label from the correct_answer field of the spiral dataset
    (e.g. 'A. A holographic choir').
    """
    if not correct_answer:
        return correct_answer
    correct_answer = correct_answer.strip()
    if len(correct_answer) >= 2 and correct_answer[1] == '.':
        return correct_answer[0].upper()
    return correct_answer


def main(args):
    if args.visible_devices:
        os.environ["CUDA_VISIBLE_DEVICES"] = args.visible_devices

    max_mem = {i: args.gpu_mem for i in range(torch.cuda.device_count())}
    max_mem["cpu"] = args.cpu_mem

    from transformers import Qwen3OmniMoeConfig
    if args.snapkv:
        print("using snapkv")
        config = Qwen3OmniMoeConfig.from_pretrained(args.model_path)
        config.max_capacity_prompt = args.max_capacity_prompt
        config.window_size = args.window_size
        model = SnapKVQwen3OmniMoeForConditionalGeneration.from_pretrained(
            args.model_path,
            config=config,
            dtype="auto",
            device_map="auto",
            max_memory=max_mem,
            attn_implementation="sdpa",
        )
    elif args.h2o:
        print("using h2o")
        config = Qwen3OmniMoeConfig.from_pretrained(args.model_path)
        config.heavy_budget = args.heavy_budget
        config.recent_budget = args.recent_budget
        model = H2OQwen3OmniMoeForConditionalGeneration.from_pretrained(
            args.model_path,
            config=config,
            dtype="auto",
            device_map="auto",
            max_memory=max_mem,
            attn_implementation="sdpa",
        )
    elif args.cam:
        print("using cam")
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
    elif args.sllm:
        print("using streamingLLM")
        config = Qwen3OmniMoeConfig.from_pretrained(args.model_path)
        config.start_size = args.start_size
        config.recent_size = args.recent_size
        model = StreamingQwen3OmniMoeForConditionalGeneration.from_pretrained(
            args.model_path,
            config=config,
            dtype="auto",
            device_map="auto",
            max_memory=max_mem,
            attn_implementation="sdpa",
        )
    elif args.pyramid:
        print("using pyramidkv")
        config = Qwen3OmniMoeConfig.from_pretrained(args.model_path)
        config.max_capacity_prompt = args.max_capacity_prompt
        config.window_size = args.window_size
        model = PyramidKVQwen3OmniMoeForConditionalGeneration.from_pretrained(
            args.model_path,
            config=config,
            dtype="auto",
            device_map="auto",
            max_memory=max_mem,
            attn_implementation="sdpa",
        )
    elif args.chunkkv:
        print("using chunkkvs")
        config = Qwen3OmniMoeConfig.from_pretrained(args.model_path)
        config.max_capacity_prompt = args.max_capacity_prompt
        config.window_size = args.window_size
        config.segment_size = args.segment_size
        model = ChunkKVQwen3OmniMoeForConditionalGeneration.from_pretrained(
            args.model_path,
            config=config,
            dtype="auto",
            device_map="auto",
            max_memory=max_mem,
            attn_implementation="sdpa",
        )
    elif args.l2norm:
        print("using l2norm")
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
    elif args.seg_kv:
        print("using seg_kv")
        config = Qwen3OmniMoeConfig.from_pretrained(args.model_path)
        config.segment_size = args.segment_size
        config.heavy_budget = args.heavy_budget
        config.recent_budget = args.recent_budget
        model = H2O_frame_contin_Qwen3OmniMoeForConditionalGeneration.from_pretrained(
            args.model_path,
            config=config,
            dtype="auto",
            device_map="auto",
            max_memory=max_mem,
            attn_implementation="sdpa",
        )
    else:
        print("using vanilla model (no compression)")
        from transformers import Qwen3OmniMoeForConditionalGeneration
        config = Qwen3OmniMoeConfig.from_pretrained(args.model_path)
        model = Qwen3OmniMoeForConditionalGeneration.from_pretrained(
            args.model_path,
            config=config,
            dtype="auto",
            device_map="auto",
            max_memory=max_mem,
            attn_implementation="sdpa",
        )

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

        # Parse options
        choice_a, choice_b, choice_c, choice_d, options = parse_spiral_choices(choices)

        # Parse the correct answer into a letter label
        answer_gt_abcd = parse_spiral_correct_answer(correct_answer)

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
            processor=processor,
            question=question,
            content=audio_path,
            options=options,
            input_mode="audio",
            use_audio_in_video=False,
            max_new_tokens=args.max_new_tokens,
            streamer=streamer,
            task_name=task_name,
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
    parser.add_argument("--model_path", type=str, default="Qwen3-Omni-30B-A3B-Thinking")
    parser.add_argument("--output_jsonl", type=str, default=os.environ.get("VOXZIP_OUTPUT_DIR", "/mnt/dolphinfs/hdd_pool/docker/user/hadoop-fsprisk/telemarketing/jiawenxu02/KVCompression/Qwen3omni/results/SPIRAL/noise_fullkv_20db.jsonl"))
    parser.add_argument("--audio_root_path", type=str, default=os.environ.get("VOXZIP_SPIRAL_DATA", "/mnt/dolphinfs/hdd_pool/docker/user/hadoop-fsprisk/telemarketing/jiawenxu02/KVCompression/Qwen3omni/spiral_datasets/wavs"))
    parser.add_argument("--data_path", type=str, default=os.environ.get("VOXZIP_SPIRAL_DATA", "/mnt/dolphinfs/hdd_pool/docker/user/hadoop-fsprisk/telemarketing/jiawenxu02/KVCompression/Qwen3omni/spiral_datasets/data_h.jsonl"))
    parser.add_argument("--max_samples", type=int, default=20000, help="Maximum number of samples to process")
    parser.add_argument("--start_idx", type=int, default=0, help="Index of the QA sample to start testing from (0-based)")
    parser.add_argument("--visible_devices", type=str, default="0,1")
    parser.add_argument("--gpu_mem", type=str, default="80GiB")
    parser.add_argument("--cpu_mem", type=str, default="64GiB")
    parser.add_argument("--max_new_tokens", type=int, default=3000, help="Maximum number of new tokens to generate")

    # SnapKV parameters
    parser.add_argument("--snapkv", default=False, help="Whether to enable SnapKV compression")
    parser.add_argument("--max_capacity_prompt", type=int, default=450, help="SnapKV/PyramidKV/L2Norm maximum budget")
    parser.add_argument("--window_size", type=int, default=16, help="SnapKV/PyramidKV window size")

    # H2O parameters
    parser.add_argument("--h2o", default=False, help="Whether to enable H2O compression")
    parser.add_argument("--heavy_budget", type=int, default=250, help="H2O/D2O heavy-hitter budget")
    parser.add_argument("--recent_budget", type=int, default=50, help="H2O/D2O recent budget")

    # CAM parameters
    parser.add_argument("--cam", default=False, help="Whether to enable CAM compression")
    parser.add_argument("--start_size", type=int, default=16, help="CAM/StreamingLLM start size")
    parser.add_argument("--recent_size", type=int, default=1000, help="CAM/StreamingLLM recent size")

    # StreamingLLM parameters
    parser.add_argument("--sllm", default=False, help="Whether to enable StreamingLLM compression")

    # PyramidKV parameters
    parser.add_argument("--pyramid", default=False, help="Whether to enable PyramidKV compression")

    # L2Norm parameters
    parser.add_argument("--l2norm", default=False, help="Whether to enable L2Norm compression")

    # TOVA parameters
    parser.add_argument("--cache_size", type=int, default=120, help="TOVA cache size")


    parser.add_argument("--seg_kv", default=False)
    parser.add_argument("--segment_size", default=40, type=int)

    parser.add_argument("--chunkkv", default=False)

    parser.add_argument("--noise_snr_db", type=float, default=10,
                        help="SNR (dB) of the white noise added to the audio. "
                             "If not passed, no noise is added; 20 dB is light noise (default recommended), "
                             "10 dB is noticeable noise, 0 dB means signal and noise are equally strong")

    args = parser.parse_args()

    main(args)