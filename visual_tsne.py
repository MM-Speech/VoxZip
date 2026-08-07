"""
Qwen3-Omni multi-turn dialogue QA evaluation (H2O KV compression version)

Logic:
1) Read datasets_content (history) and datasets_qa (QA) by session
2) Forward each history turn (no generation), accumulating the KV cache (using H2O compression)
3) Append the question onto the existing KV and call generate to get the answer
4) Write results to JSONL
"""

from transformers import WhisperForConditionalGeneration,WhisperProcessor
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
from kv_compression.embedding_compression.audio2text_kv_cache import Audio2text_KV_Cache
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

def get_asr2(model, raw_audio, threshold=0.3, filter_non_english=False):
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

        # result = _filter_asr_result_by_threshold(
        #     result,
        #     threshold,
        #     filter_non_english=filter_non_english,
        # )

        str += result["text"]
        results.append(result)
    return str, results

def fuse_text_audio_embeddings(text_embedding, audio_embedding):
    """
    Fuse the audio embedding into the text embedding.
    The first 3 and last 2 special tokens keep the original text embedding; the middle part fuses audio information.

    Args:
        text_embedding: (1, text_seq_len, hidden)
        audio_embedding: (audio_seq_len, hidden) or (1, audio_seq_len, hidden)

    Returns:
        fused_embedding: (1, text_seq_len, hidden)
    """
    # Ensure the batch dimension is 1
    if audio_embedding.dim() == 2:
        audio_embedding = audio_embedding.unsqueeze(0)  # (1, audio_seq_len, hidden)

    batch_size, text_seq_len, hidden = text_embedding.shape
    _, audio_seq_len, _ = audio_embedding.shape

    # The first 3 and last 2 are special tokens; the middle is the actual text
    special_start = 4
    special_end = 3
    actual_text_len = text_seq_len - special_start - special_end

    if actual_text_len <= 0:
        raise ValueError(f"The text sequence length ({text_seq_len}) must be greater than 5 (3 start tokens + 2 end tokens)")

    # Create the fused embedding (copy the original text embedding)
    fused_embedding = text_embedding.clone()

    # Case where the audio sequence length is smaller than the actual text length
    if audio_seq_len < actual_text_len:
        # Directly add the audio to the first audio_seq_len positions of the text
        print("audio_seq_len < actual_text_len, added the embedding directly")
        fused_embedding[:, special_start:special_start+audio_seq_len, :] +=audio_embedding
    else:
        # Case where the audio sequence length is >= the actual text length
        # Compute the number of audio embeddings corresponding to each actual text embedding
        n = audio_seq_len // actual_text_len
        remainder = audio_seq_len % actual_text_len

        # Average the audio embeddings
        if remainder == 0:
            # Exact division
            audio_reshaped = audio_embedding.reshape(batch_size, actual_text_len, n, hidden)
            audio_mean = audio_reshaped.mean(dim=2)  # (1, actual_text_len, hidden)
        else:
            # With a remainder, distribute the extra evenly to the earlier positions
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

        # Add the averaged audio embedding to the middle actual text part
        fused_embedding[:, special_start:text_seq_len-special_end, :] += audio_mean

    return fused_embedding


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


def format_history_item(item, only_text=False) -> Dict[str, Any]:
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
    content_text = item['text']
    audio_content = item['audio']['array']
    if only_text:
        return {"role": role, "content": [{"type": "text", "text": content_text}]}
    else:
        return {"role": role, "content": [{"type" : "audio", "audio" : audio_content}]}


@torch.no_grad()
def advance_kv(model, whisper_model ,whisper_processor,processor, message: Dict[str, Any], past_kv=None, use_audio_in_video=False, abs_cache_position_id = 0, kv_compression = False, asr_thresold = 0.3, filter_english = False):

    text = message['text']
    # text,asr_result = get_asr2(whisper_model, message['audio']['array'], asr_thresold, filter_english)

    user = "assistant"
    start_token =  "<|im_start|>assistant\n<|audio_start|>"
    if message['speaker'] == "human":
        user = "user"
        start_token = "<|im_start|>user\n<|audio_start|>"
    end_token = "<|audio_end|><|im_end|>\n"

    text = start_token + text + end_token
    print("text : \n",text)
    conv_audio = [{"role" : user,  "content" : [{"type" : "audio", "audio" : message['audio']['array']}]}]
    audio,_,_ = process_mm_info(conv_audio, use_audio_in_video=False)

    audio_input = processor(text = text, audio = audio, images=None, videos=None)
    text_input = processor(text = text, audio = None ,images= None, videos = None)

    input_ids = torch.tensor(text_input['input_ids'])

    audio_embedding = model.thinker.get_audio_features(
                input_features=audio_input['input_features'].to(model.dtype),
                feature_attention_mask=audio_input['feature_attention_mask'],
            )
    text_embedding = model.thinker.get_input_embeddings()(input_ids)

    fusion_embeddings = fuse_text_audio_embeddings(text_embedding, audio_embedding)



    text_input['input_ids'] = torch.tensor(text_input['input_ids'])
    seq_length = text_input["input_ids"].shape[-1]

    # Create attention_mask: based on the compressed sequence length
    if past_kv is not None:
        cached_length = past_kv.get_seq_length()
        text_input["attention_mask"] = torch.ones(1, cached_length + seq_length, dtype=torch.long, device=text_input["input_ids"].device)
    else:
        cached_length = 0
        text_input["attention_mask"] = torch.ones(1, seq_length, dtype=torch.long, device=text_input["input_ids"].device)
    if kv_compression:
        text_input["abs_cache_position"] = torch.arange(abs_cache_position_id, abs_cache_position_id + seq_length,dtype=torch.long, device=text_input["input_ids"].device)

    text_input["cache_position"] = torch.arange(cached_length, cached_length + seq_length, dtype=torch.long, device=text_input["input_ids"].device)
    text_input["image_grid_thw"] = None
    text_input["video_grid_thw"] = None

    text_input['inputs_embeds'] = fusion_embeddings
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
    question,  # text
    question_audio=None,
    past_kv=None,
    input_mode="audio",
    use_audio_in_video=False,
    max_new_tokens: int = 256,
    streamer=None,
    abs_cache_position_id=0,
    kv_compression = False,
    options = None
):
    if options is not None:
        question = question + " " + options
    print(question)
    # conv = [{"role": "user", "content": [{"type": "text", "text": "**important** : Please answer the question after brief consideration, and keep your thought process extremely concise\n\n" + question + "```\n no thinking, answer the question directly\n```\n\n"}]}]
    conv = [{"role": "user", "content": [{"type": "text", "text": question}]}]
    text = processor.apply_chat_template(conv, add_generation_prompt=True, tokenize=False)
    audios, images, videos = process_mm_info(conv, use_audio_in_video=use_audio_in_video)
    print(text)
    # Get the model device
    model_device = model.thinker.device
    model_dtype = model.thinker.dtype
    
    if past_kv is not None:
        cached_length = past_kv.get_seq_length()

        print("cache_length:",cached_length)
        print(type(cached_length))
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
        # cache_position based on the compressed sequence length
        inputs["cache_position"] = torch.arange(cached_length, cached_length + seq_length, dtype=torch.long,device=model_device)
        # Move all input tensors to the model device, but keep input_ids as torch.long
        print("cache_position: \n",inputs["cache_position"])
        inputs = {
            k: (v.to(model_device) if k == "input_ids" else v.to(model_device)) 
            if v is not None and torch.is_tensor(v) else v 
            for k, v in inputs.items()
        }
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
        # Convert input_ids back to torch.long type
        if "input_ids" in inputs:
            inputs["input_ids"] = inputs["input_ids"].to(torch.long)
        seq_length = inputs["input_ids"].shape[-1]
        inputs["cache_position"] = torch.arange(0, seq_length, device=model_device, dtype=torch.long)

    # Create attention_mask: based on the compressed sequence length
    seq_length = inputs["input_ids"].shape[-1]
    
    if past_kv is not None:
        cached_length = past_kv.get_seq_length()
        inputs["attention_mask"] = torch.ones(1, cached_length + seq_length, dtype=torch.long, device=model_device)
    else:
        inputs["attention_mask"] = torch.ones(1, seq_length, dtype=torch.long, device=model_device)
    
    if kv_compression:
        inputs["abs_cache_position"] = torch.arange(abs_cache_position_id, abs_cache_position_id + seq_length, dtype=torch.long ,device=model_device)
    print(inputs['cache_position'])
    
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

    whisper_model = whisper.load_model(args.whisper_path)
    whisper_processor = WhisperProcessor.from_pretrained("/mnt/dolphinfs/hdd_pool/docker/user/hadoop-fsprisk/telemarketing/jiawenxu02/KVCompression/Qwen3omni/whisper-base")

    config = Qwen3OmniMoeConfig.from_pretrained(args.model_path)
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
        question_audio = sample['Question_wav']['array'] # audio, currently unused
        history_duration = sample.get('HistoryDuration', None)
        options = sample.get('Options', None)
        
        if session_id not in session_history_kv_cache:
            print(f"new session {session_id}, building history kv")
            if hasattr(model, 'reset_kv_cache_scores'):
                model.reset_kv_cache_scores()
            raw_history = build_history_for_session(ds_content, session_id, args.max_duration)
            abs_cache_position_id = 0 

            history_total_duration = sum(_calculate_audio_duration(it['audio']['array'], 16000) for it in raw_history)
            
            # Build the history KV cache
            past_kv = None
            if args.build_history:
                for msg_idx, msg in enumerate(raw_history):
                    past_kv, abs_cache_position_id = advance_kv(
                        model, whisper_model , whisper_processor,processor, msg, 
                        past_kv=past_kv, 
                        abs_cache_position_id=abs_cache_position_id,
                        use_audio_in_video=False,
                        kv_compression=args.kv_compression,
                        asr_thresold=args.asr_thresold,
                        filter_english=args.filter_english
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
        past_kv, abs_cache_position_id, history_total_duration = session_history_kv_cache[session_id]
        if past_kv is not None:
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
        model_output, _, first_token_time, tokens_per_second = qa_generate(
            model=model,
            processor=processor,
            question=question,
            question_audio = question_audio,
            past_kv=past_kv,  # start from the clean history KV cache
            input_mode="audio",
            use_audio_in_video=False,
            max_new_tokens=args.max_new_tokens,
            streamer=streamer,
            abs_cache_position_id=abs_cache_position_id,
            kv_compression=args.kv_compression,
            options = options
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
        }

        out_f.write(json.dumps(out, ensure_ascii=False) + "\n")
        out_f.flush()
        processed += 1
        print("sample: ", idx, "output has written to jsonl. \n")

    out_f.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, default=os.environ.get("VOXZIP_MODEL_PATH", "Qwen3-Omni-30B-A3B-Instruct"))
    parser.add_argument("--whisper_path", type=str, default=os.environ.get("VOXZIP_WHISPER_WEIGHT", "/mnt/dolphinfs/hdd_pool/docker/user/hadoop-fsprisk/telemarketing/jiawenxu02/KVCompression/Qwen3omni/weights/large-v3-turbo.pt"))
    parser.add_argument("--datasets_content", type=str, default=os.environ.get("VOXZIP_DATA_DIR", "/mnt/dolphinfs/hdd_pool/docker/user/hadoop-fsprisk/telemarketing/jiawenxu02/KVCompression/data/Vox-Infinity/Ultra-Multi-Turn-Dialogues"))
    parser.add_argument("--datasets_qa", type=str, default=os.environ.get("VOXZIP_DATA_DIR", "/mnt/dolphinfs/hdd_pool/docker/user/hadoop-fsprisk/telemarketing/jiawenxu02/KVCompression/data/Vox-Infinity-QA/Ultra-Multi-Turn-Dialogues"))
    parser.add_argument("--output_jsonl", type=str, default=os.environ.get("VOXZIP_OUTPUT_DIR", "/mnt/dolphinfs/hdd_pool/docker/user/hadoop-fsprisk/telemarketing/jiawenxu02/KVCompression/Qwen3omni/results/Vox/embed_compression/Ultra/audio2text_time/average_1_1_15%.jsonl"))
    parser.add_argument("--asr_thresold", type=float, default=0.3)
    parser.add_argument("--filter_english", default=False)
    parser.add_argument("--max_samples", type=int, default=500)
    parser.add_argument("--start_idx", type=int, default=0)
    parser.add_argument("--visible_devices", type=str, default="1,4")
    parser.add_argument("--gpu_mem", type=str, default="80GiB")
    parser.add_argument("--cpu_mem", type=str, default="64GiB")
    parser.add_argument("--build_history", default=True, action="store_true")
    parser.add_argument("--max_new_tokens", type=int, default=5000)
    parser.add_argument("--max_duration", type=float, default=None)

    parser.add_argument("--kv_compression",default=True)
    parser.add_argument("--hh_score", default=False)

    parser.add_argument("--heavy_budget",type=int, default=400)
    parser.add_argument("--recent_budget",type=int, default=120)

    parser.add_argument("--embed_compression", default=True,help="embedding compression")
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
