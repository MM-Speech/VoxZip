import copy
import re
from typing import Any, Optional

import numpy as np
import torch

from transformers import BatchFeature
from transformers.models.qwen3_omni_moe.processing_qwen3_omni_moe import (
    Qwen3OmniMoeProcessor,
    Qwen3OmniMoeProcessorKwargs,
)


def _get_feat_extract_output_lengths(input_lengths):
    """
    Computes the output length of the convolutional layers and the output length of the audio encoder
    """

    input_lengths_leave = input_lengths % 100
    feat_lengths = (input_lengths_leave - 1) // 2 + 1
    output_lengths = ((feat_lengths - 1) // 2 + 1 - 1) // 2 + 1 + (input_lengths // 100) * 13
    return output_lengths

class MyQwen3OmniMoeProcessor(Qwen3OmniMoeProcessor):
    r"""
    Constructs a Qwen2.5Omni processor.
    [`Qwen3OmniMoeProcessor`] offers all the functionalities of [`Qwen2VLImageProcessor`], [`WhisperFeatureExtractor`], and [`Qwen2TokenizerFast`]. See the
    [`~Qwen3OmniMoeProcessor.__call__`] and [`~Qwen3OmniMoeProcessor.decode`] for more information.

    Args:
        image_processor ([`Qwen2VLImageProcessor`], *optional*):
            The image processor.
        video_processor ([`Qwen2VLVideoProcessor`], *optional*):
            The video processor.
        feature_extractor ([`WhisperFeatureExtractor`], *optional*):
            The audio feature extractor.
        tokenizer ([`Qwen2TokenizerFast`], *optional*):
            The text tokenizer.
        chat_template (`Optional[str]`, *optional*):
            The Jinja template to use for formatting the conversation. If not provided, the default chat template is used.
    """

    attributes = ["image_processor", "video_processor", "feature_extractor", "tokenizer"]
    image_processor_class = "AutoImageProcessor"
    video_processor_class = "AutoVideoProcessor"
    feature_extractor_class = "WhisperFeatureExtractor"
    tokenizer_class = ("Qwen2Tokenizer", "Qwen2TokenizerFast")
    def __call__(
        self,
        text,
        images,
        videos,
        audio,
        **kwargs,
    ) -> BatchFeature:
        """
        Main method to prepare for the model one or several sequences(s) and audio(s). This method forwards the `text`
        and `kwargs` arguments to Qwen2TokenizerFast's [`~Qwen2TokenizerFast.__call__`] if `text` is not `None` to encode
        the text. To prepare the audio(s), this method forwards the `audio` and `kwargs` arguments to
        WhisperFeatureExtractor's [`~WhisperFeatureExtractor.__call__`] if `audio` is not `None`. To prepare the vision inputs,
        this method forwards the `vision_infos` and `kwargs` arguments to Qwen2VLImageProcessor's [`~Qwen2VLImageProcessor.__call__`]
        if `vision_infos` is not `None`. Please refer to the doctsring
        of the above two methods for more information.

        Args:
            text (`str`, `List[str]`, `List[List[str]]`):
                The sequence or batch of sequences to be encoded. Each sequence can be a string or a list of strings
                (pretokenized string). If the sequences are provided as list of strings (pretokenized), you must set
                `is_split_into_words=True` (to lift the ambiguity with a batch of sequences).
            images (`PIL.Image.Image`, `np.ndarray`, `torch.Tensor`, `List[PIL.Image.Image]`, `List[np.ndarray]`, `List[torch.Tensor]`):
                The image or batch of images to be prepared. Each image can be a PIL image, NumPy array or PyTorch
                tensor. Both channels-first and channels-last formats are supported.
            videos (`np.ndarray`, `torch.Tensor`, `List[np.ndarray]`, `List[torch.Tensor]`):
                The image or batch of videos to be prepared. Each video can be a 4D NumPy array or PyTorch
                tensor, or a nested list of 3D frames. Both channels-first and channels-last formats are supported.
            audio (`np.ndarray`, `List[np.ndarray]`):
                The audio or batch of audio to be prepared. Each audio can be a NumPy array.
        """

        if text is None:
            raise ValueError("You need to specify either a `text` input to process.")

        output_kwargs = self._merge_kwargs(
            Qwen3OmniMoeProcessorKwargs,
            tokenizer_init_kwargs=self.tokenizer.init_kwargs,
            **kwargs,
        )

        seconds_per_chunk = output_kwargs["videos_kwargs"].pop("seconds_per_chunk")
        position_id_per_seconds = output_kwargs["videos_kwargs"].pop("position_id_per_seconds")
        use_audio_in_video = output_kwargs["videos_kwargs"].pop("use_audio_in_video")
        fps = output_kwargs["videos_kwargs"].get("fps", 1.0)
        audio_inputs = {"input_features": [], "feature_attention_mask": []}
        if audio is not None:
            # audio is a list, audio[0] is a numpy array
            audio_array = audio[0] if isinstance(audio, list) else audio
            total_audio_length = len(audio_array)
            time_step = 0
            audios = []
            while time_step * 16000 < total_audio_length:
                start_idx = time_step * 16000
                end_idx = min(start_idx + 30 * 16000, total_audio_length)
                audio_segment = audio_array[start_idx:end_idx]
                audios.append(audio_segment)
                time_step += 30
            min_audio_length = 400
            for audio_seg in audios:
                if len(audio_seg) < min_audio_length:
                    continue
                audio_inputs_item = self.feature_extractor(audio_seg, **output_kwargs["audio_kwargs"])
                audio_inputs["input_features"].append(audio_inputs_item["input_features"])
                audio_inputs["feature_attention_mask"].append(audio_inputs_item["attention_mask"])
            
            # Convert the list to torch.Tensor, then concatenate
            if len(audio_inputs["input_features"]) > 0:
                # Convert each element to torch.Tensor (if not already)
                input_features_list = []
                for i, feat in enumerate(audio_inputs["input_features"]):
                    if isinstance(feat, np.ndarray):
                        feat = torch.from_numpy(feat)
                    elif not isinstance(feat, torch.Tensor):
                        feat = torch.tensor(feat)
                    # Ensure shape is (batch, time, feature_dim)
                    if len(feat.shape) == 2:
                        # If it is (time, feature_dim), add the batch dimension
                        feat = feat.unsqueeze(0)
                    elif len(feat.shape) == 1:
                        # If it is only 1D, it needs to be reshaped
                        raise ValueError(f"Unexpected feature shape: {feat.shape}")
                    input_features_list.append(feat)
                    # print(f"Segment {i} input_features shape: {feat.shape}")
                
                attention_mask_list = []
                for i, mask in enumerate(audio_inputs["feature_attention_mask"]):
                    if isinstance(mask, np.ndarray):
                        mask = torch.from_numpy(mask)
                    elif not isinstance(mask, torch.Tensor):
                        mask = torch.tensor(mask)
                    # Ensure shape is (batch, time)
                    if len(mask.shape) == 1:
                        # If it is (time,), add the batch dimension
                        mask = mask.unsqueeze(0)
                    attention_mask_list.append(mask)
                    # print(f"Segment {i} attention_mask shape: {mask.shape}")
                
                print("input_features_list", len(input_features_list))
                audio_inputs["input_features"] = torch.cat(input_features_list, dim=-1)
                audio_inputs["feature_attention_mask"] = torch.cat(attention_mask_list, dim=-1)
                output_kwargs["audio_kwargs"]["padding"] = True  # Setting to True to avoid default truncation
                audio_lengths = iter(_get_feat_extract_output_lengths(audio_inputs["feature_attention_mask"].sum(-1)))
            else:
                # all audio segments were too short (< 400 samples) — treat as no audio
                audio_inputs = {}
                audio_lengths = iter([])

        else:
            audio_inputs = {}
            audio_lengths = iter([])

        if images is not None:
            raise ValueError("Images are not supported yet")
        else:
            images_inputs = {}
            image_grid_thw = iter([])

        if videos is not None:
            raise ValueError("Videos are not supported yet")
        else:
            videos_inputs = {}
            video_grid_thw = iter([])
            video_second_per_grid = iter([])

            
        if not isinstance(text, list):
            text = [text]

        text = self.replace_multimodal_special_tokens(
            text,
            audio_lengths,
            image_grid_thw,
            video_grid_thw,
            video_second_per_grid=video_second_per_grid,
            use_audio_in_video=use_audio_in_video,
            position_id_per_seconds=position_id_per_seconds,
            seconds_per_chunk=seconds_per_chunk,
        )

        texts_inputs = self.tokenizer(text, **output_kwargs["text_kwargs"])

        return BatchFeature(
            data={**texts_inputs, **images_inputs, **videos_inputs, **audio_inputs},
            tensor_type=kwargs.get("return_tensors"),
        )

    def replace_multimodal_special_tokens(
        self,
        text,
        audio_lengths,
        image_grid_thw,
        video_grid_thw,
        video_second_per_grid,
        use_audio_in_video,
        position_id_per_seconds,
        seconds_per_chunk,
    ):
        # Extend mm token length
        merge_length_image = self.image_processor.merge_size**2
        merge_length_video = self.video_processor.merge_size**2

        processed_text = []
        for sample in text:
            positions = []
            special_tokens = [re.escape(tok) for tok in [self.audio_token, self.image_token, self.video_token]]
            pattern = "|".join(special_tokens)
            positions = sorted([(match.start(), match.group()) for match in re.finditer(pattern, sample)])
            positions.sort(key=lambda x: x[0])

            for _, special_token in positions:
                if special_token == self.audio_token:
                    try:
                        n = next(audio_lengths)
                    except StopIteration:
                        n = 0  # no corresponding audio (segment too short or text_only), remove this token directly
                    sample = sample.replace(self.audio_token, "<|audio_placeholder|>" * n, 1)
                elif special_token == self.image_token:
                    raise ValueError("special token video should not be used")
                elif special_token == self.video_token:
                    raise ValueError("special token video should not be used")

            sample = sample.replace("<|audio_placeholder|>", self.audio_token)
            sample = sample.replace("<|image_placeholder|>", self.image_token)
            sample = sample.replace("<|video_placeholder|>", self.video_token)
            processed_text.append(sample)
        return processed_text

__all__ = ["Qwen3OmniMoeProcessorNoTrunc"]


