"""
ChunkKV / SegKV KV Cache Compression for Qwen3Omni.
Based on the local window-attention selection mechanism of SnapKV plus a segment-level
(chunk/segment) retention policy.

Core idea (cf. SnapKV arxiv 2404.14469 & SegKV arxiv 2511.14293):
  - compress the KV cache once during prefilling; do not modify it during decode
  - attend the last window_size queries against the historical keys to obtain an
    importance score for each historical token
  - smooth the scores locally (kernel_size) with avgpool / maxpool
  - unlike SnapKV, instead of selecting top-k tokens directly, partition into
    segments of segment_size and select top-k segments (keep or drop whole segments),
    achieving block-level KV compression
  - the final kept set is: k_past_compress (important segments from the history) + k_cur (the window)
"""

import math
from typing import Optional, Tuple, Callable, Union, Any

import torch
from torch import nn
import torch.nn.functional as F
import torch.utils.checkpoint

try:
    from typing import Unpack  # Python 3.11+
except ImportError:
    from typing_extensions import Unpack  # Python 3.10 and earlier

from transformers.modeling_outputs import BaseModelOutputWithPast, ModelOutput
from transformers.cache_utils import Cache, DynamicCache
from transformers.masking_utils import create_causal_mask
from transformers.modeling_flash_attention_utils import FlashAttentionKwargs
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from transformers.models.qwen3_omni_moe.modeling_qwen3_omni_moe import (
    apply_rotary_pos_emb,
    Qwen3OmniMoeThinkerTextRMSNorm,
    eager_attention_forward,
    repeat_kv,
)
from transformers.models.qwen3_omni_moe.modeling_qwen3_omni_moe import (
    Qwen3OmniMoeThinkerForConditionalGeneration,
    Qwen3OmniMoeThinkerCausalLMOutputWithPast,
    Qwen3OmniMoeThinkerTextModel,
    Qwen3OmniMoeForConditionalGeneration,
    load_balancing_loss_func,
)


class ChunkKVCluster:
    """
    Chunk-level KV Cache compressor (ChunkKV / SegKV).

    Difference from SnapKVCluster:
      SnapKV selects top-k at the single-token level;
      ChunkKV partitions into segments of segment_size tokens and keeps or drops
      whole segments.

    Parameters:
        window_size        : number of trailing tokens kept directly, also the query window
                             used to compute importance scores
        max_capacity_prompt: maximum total number of tokens kept after compression (including the window)
        kernel_size        : kernel size for pooling the importance scores
        pooling            : 'avgpool' or 'maxpool'
        segment_size       : number of tokens per segment (the segment granularity)
    """

    def __init__(
        self,
        window_size: int = 300,
        max_capacity_prompt: int = 700,
        kernel_size: int = 5,
        pooling: str = "avgpool",
        segment_size: int = 4,
    ):
        self.window_size = window_size
        self.max_capacity_prompt = max_capacity_prompt
        assert self.max_capacity_prompt - self.window_size > 0, (
            "max_capacity_prompt must be greater than window_size"
        )
        self.kernel_size = kernel_size
        self.pooling = pooling
        self.segment_size = segment_size

    def reset(
        self,
        window_size: int = 64,
        max_capacity_prompt: int = 256 + 64,
        kernel_size: int = 5,
        pooling: str = "avgpool",
        segment_size: int = 4,
    ):
        self.window_size = window_size
        self.max_capacity_prompt = max_capacity_prompt
        assert self.max_capacity_prompt - self.window_size > 0
        self.kernel_size = kernel_size
        self.pooling = pooling
        self.segment_size = segment_size

    def update_kv(
        self,
        key_states: torch.Tensor,
        query_states: torch.Tensor,
        value_states: torch.Tensor,
        attention_mask,
        num_key_value_groups: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Compress the KV cache during the prefilling stage.

        Args:
            key_states          : [bsz, num_kv_heads, seq_len, head_dim]
            query_states        : [bsz, num_attn_heads, seq_len, head_dim]
            value_states        : [bsz, num_kv_heads, seq_len, head_dim]
            attention_mask      : the passed-in attention mask (may be None)
            num_key_value_groups: num_attn_heads // num_kv_heads

        Returns:
            the compressed (key_states, value_states)
        """
        bsz, num_heads, q_len, head_dim = query_states.shape
        actual_window_size = min(self.window_size, q_len)

        # sequence not long enough, no compression needed
        if key_states.shape[-2] < self.max_capacity_prompt:
            return key_states, value_states

        # ---- Step 1: compute attention scores of the window queries against all keys ----
        # first expand kv heads to attn heads (GQA case)
        if num_key_value_groups > 1:
            key_states_repeat = repeat_kv(key_states, num_key_value_groups)
        else:
            key_states_repeat = key_states

        # attn_weights: [bsz, num_attn_heads, actual_window_size, seq_len]
        attn_weights = torch.matmul(
            query_states[..., -actual_window_size:, :],
            key_states_repeat.transpose(2, 3),
        ) / math.sqrt(head_dim)

        # if GQA, merge the attn_heads dimension back to kv_heads (sum)
        if num_key_value_groups > 1:
            bsz_, num_attn_heads, sq, sk = attn_weights.shape
            num_kv_heads = key_states.shape[1]
            num_groups = num_attn_heads // num_kv_heads
            if num_groups != num_key_value_groups:
                raise ValueError("num_groups != num_key_value_groups")
            attn_weights = attn_weights.view(bsz_, num_kv_heads, num_groups, sq, sk)
            attn_weights = attn_weights.sum(dim=2)  # [bsz, num_kv_heads, sq, sk]

        # apply a causal mask within the window (lower-right block)
        mask = torch.full(
            (actual_window_size, actual_window_size),
            torch.finfo(attn_weights.dtype).min,
            device=attn_weights.device,
        )
        mask_cond = torch.arange(mask.size(-1), device=attn_weights.device)
        mask.masked_fill_(mask_cond < (mask_cond + 1).view(mask.size(-1), 1), 0)
        attn_weights[:, :, -actual_window_size:, -actual_window_size:] += mask[None, None, :, :]

        attn_weights = nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(
            query_states.dtype
        )

        # ---- Step 2: sum over the window queries to get the per-token importance score in the history (non-window part) ----
        # attn_weights_sum: [bsz, num_kv_heads, hist_len]
        hist_len = key_states.shape[-2] - actual_window_size
        attn_weights_sum = attn_weights[:, :, -actual_window_size:, :hist_len].sum(dim=-2)

        # ---- Step 3: pooling smoothing ----
        if self.pooling == "avgpool":
            attn_cache = F.avg_pool1d(
                attn_weights_sum,
                kernel_size=self.kernel_size,
                padding=self.kernel_size // 2,
                stride=1,
            )
        elif self.pooling == "maxpool":
            attn_cache = F.max_pool1d(
                attn_weights_sum,
                kernel_size=self.kernel_size,
                padding=self.kernel_size // 2,
                stride=1,
            )
        else:
            raise ValueError(f"unsupported pooling: {self.pooling}")

        # ---- Step 4: select top-k segments (ChunkKV core) ----
        # subtract the window from the budget to get the number of tokens that can be kept in the history
        hist_budget = self.max_capacity_prompt - actual_window_size  # number of tokens kept in the history

        # attn_cache: [bsz, num_kv_heads, hist_len]
        # partition into segments of segment_size
        seg_size = self.segment_size
        num_segments = hist_len // seg_size           # number of complete segments that can be formed
        effective_len = num_segments * seg_size       # number of tokens that can be fully segmented
        tail_len = hist_len - effective_len           # number of tail tokens that do not fill a segment

        # maximum number of complete segments to keep
        max_full_segs = hist_budget // seg_size

        key_states_hist = key_states[:, :, :hist_len, :]    # [bsz, nkv, hist_len, hn]
        value_states_hist = value_states[:, :, :hist_len, :]

        if num_segments == 0 or max_full_segs == 0:
            # zero complete segments, directly keep the tail (less than one segment) + window
            k_past_compress = key_states_hist[:, :, effective_len:, :]   # tail
            v_past_compress = value_states_hist[:, :, effective_len:, :]
        else:
            # compute the average importance score of each segment over the divisible part
            # attn_cache_eff: [bsz, num_kv_heads, effective_len]
            attn_cache_eff = attn_cache[:, :, :effective_len]
            # seg_scores: [bsz, num_kv_heads, num_segments]
            seg_scores = attn_cache_eff.view(bsz, key_states.shape[1], num_segments, seg_size).mean(dim=-1)

            segs_to_keep = min(num_segments, max_full_segs)
            # top_seg_indices: [bsz, num_kv_heads, segs_to_keep] — segment numbers (unsorted)
            _, top_seg_indices = seg_scores.topk(segs_to_keep, dim=-1)
            # sort to preserve temporal order
            top_seg_indices, _ = top_seg_indices.sort(dim=-1)

            # expand to token-level indices: [bsz, num_kv_heads, segs_to_keep * seg_size]
            seg_offsets = torch.arange(seg_size, device=key_states.device)  # [seg_size]
            # top_seg_indices: [bsz, nkv, segs_to_keep, 1] * seg_size + [seg_size]
            token_indices = (
                top_seg_indices.unsqueeze(-1) * seg_size + seg_offsets.view(1, 1, 1, -1)
            ).reshape(bsz, key_states.shape[1], -1)  # [bsz, nkv, segs_to_keep * seg_size]

            # gather: [bsz, nkv, segs_to_keep * seg_size, head_dim]
            token_indices_expanded = token_indices.unsqueeze(-1).expand(-1, -1, -1, head_dim)
            k_selected = key_states_hist.gather(dim=2, index=token_indices_expanded)
            v_selected = value_states_hist.gather(dim=2, index=token_indices_expanded)

            # also need to concatenate the tail tokens that do not fill a segment (if any)
            if tail_len > 0:
                k_tail = key_states_hist[:, :, effective_len:, :]
                v_tail = value_states_hist[:, :, effective_len:, :]
                k_past_compress = torch.cat([k_selected, k_tail], dim=2)
                v_past_compress = torch.cat([v_selected, v_tail], dim=2)
            else:
                k_past_compress = k_selected
                v_past_compress = v_selected

        # ---- Step 5: concatenate the window part ----
        k_cur = key_states[:, :, -actual_window_size:, :]
        v_cur = value_states[:, :, -actual_window_size:, :]
        key_states = torch.cat([k_past_compress, k_cur], dim=2)
        value_states = torch.cat([v_past_compress, v_cur], dim=2)

        return key_states, value_states


def init_chunkkv(self):
    """Lazily initialize ChunkKVCluster and attach it to the attention module"""
    if not hasattr(self, "kv_cluster"):
        if not hasattr(self.config, "window_size"):
            self.config.window_size = 64
        if not hasattr(self.config, "max_capacity_prompt"):
            self.config.max_capacity_prompt = 2048
        if not hasattr(self.config, "kernel_size"):
            self.config.kernel_size = 5
        if not hasattr(self.config, "pooling"):
            self.config.pooling = "avgpool"
        if not hasattr(self.config, "segment_size"):
            self.config.segment_size = 4
    self.kv_cluster = ChunkKVCluster(
        window_size=self.config.window_size,
        max_capacity_prompt=self.config.max_capacity_prompt,
        kernel_size=self.config.kernel_size,
        pooling=self.config.pooling,
        segment_size=self.config.segment_size,
    )


class ChunkKVQwen3OmniMoeThinkerTextAttention(nn.Module):
    """Multi-headed attention with ChunkKV (SegKV) KV Cache compression"""

    def __init__(self, config, layer_idx):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.head_dim = getattr(config, "head_dim", config.hidden_size // config.num_attention_heads)
        self.num_key_value_groups = config.num_attention_heads // config.num_key_value_heads
        self.scaling = self.head_dim ** -0.5
        self.attention_dropout = config.attention_dropout
        self.is_causal = True

        self.q_proj = nn.Linear(
            config.hidden_size, config.num_attention_heads * self.head_dim, bias=config.attention_bias
        )
        self.k_proj = nn.Linear(
            config.hidden_size, config.num_key_value_heads * self.head_dim, bias=config.attention_bias
        )
        self.v_proj = nn.Linear(
            config.hidden_size, config.num_key_value_heads * self.head_dim, bias=config.attention_bias
        )
        self.o_proj = nn.Linear(
            config.num_attention_heads * self.head_dim, config.hidden_size, bias=config.attention_bias
        )
        self.q_norm = Qwen3OmniMoeThinkerTextRMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = Qwen3OmniMoeThinkerTextRMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.sliding_window = None

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple,
        attention_mask: Optional[torch.Tensor],
        past_key_values: Optional[Cache] = None,
        cache_position: Optional[torch.LongTensor] = None,
        **kwargs: Unpack[FlashAttentionKwargs],
    ) -> tuple:
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)

        is_prefill = hidden_states.shape[-2] > 1
        # lazily initialize the ChunkKV cluster
        if not hasattr(self, "kv_cluster"):
            init_chunkkv(self)

        query_states = self.q_norm(self.q_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
        key_states = self.k_norm(self.k_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
        value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

        cos, sin = position_embeddings
        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)

        # update the KV cache
        if past_key_values is not None:
            cache_kwargs = {"sin": sin, "cos": cos, "cache_position": cache_position}
            key_states, value_states = past_key_values.update(
                key_states, value_states, self.layer_idx, cache_kwargs
            )

            # prefilling stage: perform ChunkKV compression before the attention computation
            if is_prefill and key_states.shape[-2] > self.kv_cluster.max_capacity_prompt:
                key_states, value_states = self.kv_cluster.update_kv(
                    key_states, query_states, value_states, attention_mask, self.num_key_value_groups
                )
                past_key_values.layers[self.layer_idx].keys = key_states
                past_key_values.layers[self.layer_idx].values = value_states

        # handle the 4D attention_mask
        if attention_mask is not None and attention_mask.ndim == 4:
            attention_mask = attention_mask[:, :, :, : key_states.shape[-2]]
            if attention_mask.shape[2] > query_states.shape[2]:
                attention_mask = attention_mask[:, :, : query_states.shape[2], :]

        # call the attention interface
        attention_interface: Callable = eager_attention_forward
        if self.config._attn_implementation != "eager":
            attention_interface = ALL_ATTENTION_FUNCTIONS[self.config._attn_implementation]

        attn_output, attn_weights = attention_interface(
            self,
            query_states,
            key_states,
            value_states,
            attention_mask,
            dropout=0.0 if not self.training else self.attention_dropout,
            scaling=self.scaling,
            sliding_window=self.sliding_window,
            **kwargs,
        )

        attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        attn_output = self.o_proj(attn_output)
        return attn_output, attn_weights


class ChunkKVQwen3OmniMoeThinkerTextModel(Qwen3OmniMoeThinkerTextModel):
    """
    Qwen3OmniMoeThinkerTextModel with ChunkKV Cache compression support.
    Rewrites the forward method to ensure attention_mask uses relative-position position_ids.
    """

    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[Cache] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        use_cache: Optional[bool] = None,
        cache_position: Optional[torch.LongTensor] = None,
        visual_pos_masks: Optional[torch.Tensor] = None,
        deepstack_visual_embeds: Optional[list] = None,
        **kwargs: Unpack[FlashAttentionKwargs],
    ):
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")

        if use_cache and past_key_values is None and not torch.jit.is_tracing():
            past_key_values = DynamicCache(config=self.config)

        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)

        if cache_position is None:
            past_seen_tokens = past_key_values.get_seq_length() if past_key_values is not None else 0
            cache_position = torch.arange(
                past_seen_tokens, past_seen_tokens + inputs_embeds.shape[1], device=inputs_embeds.device
            )

        if position_ids is None:
            position_ids = cache_position.view(1, 1, -1).expand(3, inputs_embeds.shape[0], -1)
        elif position_ids.ndim == 2:
            position_ids = position_ids[None, ...].expand(3, position_ids.shape[0], -1)

        if position_ids.ndim == 3 and position_ids.shape[0] == 4:
            text_position_ids = position_ids[0]
            position_ids = position_ids[1:]
        else:
            text_position_ids = position_ids[0]

        # key change: compute attention_mask with relative-position position_ids
        batch_size = inputs_embeds.shape[0]
        relative_position_ids = cache_position.view(1, -1).expand(batch_size, -1)

        attention_mask = create_causal_mask(
            config=self.config,
            input_embeds=inputs_embeds,
            attention_mask=attention_mask,
            cache_position=cache_position,
            past_key_values=past_key_values,
            position_ids=relative_position_ids,
        )

        hidden_states = inputs_embeds
        position_embeddings = self.rotary_emb(hidden_states, position_ids)

        for layer_idx, decoder_layer in enumerate(self.layers):
            layer_outputs = decoder_layer(
                hidden_states,
                attention_mask=attention_mask,
                position_ids=text_position_ids,
                past_key_values=past_key_values,
                cache_position=cache_position,
                position_embeddings=position_embeddings,
                **kwargs,
            )
            hidden_states = layer_outputs

            if deepstack_visual_embeds is not None and layer_idx in range(len(deepstack_visual_embeds)):
                hidden_states = self._deepstack_process(
                    hidden_states,
                    visual_pos_masks,
                    deepstack_visual_embeds[layer_idx],
                )

        hidden_states = self.norm(hidden_states)

        return BaseModelOutputWithPast(
            last_hidden_state=hidden_states,
            past_key_values=past_key_values,
        )


class ChunkKVQwen3OmniMoeThinkerForConditionalGeneration(Qwen3OmniMoeThinkerForConditionalGeneration):
    """
    Qwen3OmniMoeThinkerForConditionalGeneration with ChunkKV KV Cache compression support.
    Adds absolute-position tracking to support correct RoPE encoding after compression.
    """

    def __init__(self, config):
        super().__init__(config)

    def _update_model_kwargs_for_generation(
        self,
        outputs: ModelOutput,
        model_kwargs: dict,
        is_encoder_decoder: bool = False,
        num_new_tokens: int = 1,
    ) -> dict:
        model_kwargs = super()._update_model_kwargs_for_generation(
            outputs, model_kwargs, is_encoder_decoder, num_new_tokens
        )
        if model_kwargs.get("use_cache", True):
            if "abs_cache_position" not in model_kwargs:
                raise ValueError("abs_cache_position is not set")
            else:
                model_kwargs["abs_cache_position"] = model_kwargs["abs_cache_position"][-1:] + num_new_tokens
        return model_kwargs

    def prepare_inputs_for_generation(
        self,
        input_ids,
        past_key_values=None,
        attention_mask=None,
        inputs_embeds=None,
        cache_position=None,
        position_ids=None,
        use_cache=True,
        **kwargs,
    ):
        model_inputs = super().prepare_inputs_for_generation(
            input_ids,
            past_key_values=past_key_values,
            attention_mask=attention_mask,
            inputs_embeds=inputs_embeds,
            cache_position=cache_position,
            position_ids=position_ids,
            use_cache=use_cache,
            **kwargs,
        )

        if past_key_values is not None and use_cache:
            actual_cache_length = past_key_values.get_seq_length()
            num_new_tokens = inputs_embeds.shape[1] if inputs_embeds is not None else input_ids.shape[1]
            device = input_ids.device if input_ids is not None else inputs_embeds.device
            model_inputs["cache_position"] = torch.arange(
                actual_cache_length,
                actual_cache_length + num_new_tokens,
                dtype=torch.long,
                device=device,
            )
            if "abs_cache_position" not in model_inputs:
                raise ValueError("abs_cache_position is not set")

        return model_inputs

    def forward(
        self,
        input_ids=None,
        input_features=None,
        pixel_values=None,
        pixel_values_videos=None,
        image_grid_thw=None,
        video_grid_thw=None,
        attention_mask=None,
        feature_attention_mask=None,
        audio_feature_lengths=None,
        position_ids=None,
        past_key_values=None,
        inputs_embeds=None,
        rope_deltas=None,
        labels=None,
        use_cache=None,
        output_router_logits: Optional[bool] = None,
        use_audio_in_video=None,
        cache_position=None,
        abs_cache_position=None,
        video_second_per_grid=None,
        return_dict: Optional[bool] = None,
        **kwargs,
    ) -> Union[tuple, Qwen3OmniMoeThinkerCausalLMOutputWithPast]:
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict
        output_router_logits = (
            output_router_logits if output_router_logits is not None
            else self.config.text_config.output_router_logits
        )

        if inputs_embeds is None:
            inputs_embeds = self.get_input_embeddings()(input_ids)

        visual_embeds_multiscale = None
        visual_pos_masks = None

        if input_features is not None and input_ids.shape[-1] > 0:
            audio_features = self.get_audio_features(
                input_features,
                feature_attention_mask=feature_attention_mask,
                audio_feature_lengths=audio_feature_lengths,
            )
            audio_features = audio_features.to(inputs_embeds.device, inputs_embeds.dtype)
            _, _, audio_mask = self.get_placeholder_mask(input_ids, inputs_embeds=inputs_embeds)
            inputs_embeds = inputs_embeds.masked_scatter(audio_mask, audio_features)

        if pixel_values is not None:
            image_embeds, image_embeds_multiscale = self.get_image_features(pixel_values, image_grid_thw)
            image_embeds = image_embeds.to(inputs_embeds.device, inputs_embeds.dtype)
            image_mask, _, _ = self.get_placeholder_mask(
                input_ids, inputs_embeds=inputs_embeds, image_features=image_embeds
            )
            inputs_embeds = inputs_embeds.masked_scatter(image_mask, image_embeds)
            visual_pos_masks = image_mask
            visual_embeds_multiscale = image_embeds_multiscale

        if pixel_values_videos is not None:
            video_embeds, video_embeds_multiscale = self.get_video_features(pixel_values_videos, video_grid_thw)
            video_embeds = video_embeds.to(inputs_embeds.device, inputs_embeds.dtype)
            _, video_mask, _ = self.get_placeholder_mask(
                input_ids, inputs_embeds=inputs_embeds, video_features=video_embeds
            )
            inputs_embeds = inputs_embeds.masked_scatter(video_mask, video_embeds)
            if visual_embeds_multiscale is None:
                visual_embeds_multiscale = video_embeds_multiscale
                visual_pos_masks = video_mask
            else:
                visual_pos_masks = video_mask | image_mask
                visual_embeds_multiscale_joint = ()
                image_mask_joint = image_mask[visual_pos_masks]
                video_mask_joint = video_mask[visual_pos_masks]
                for img_embed, vid_embed in zip(visual_embeds_multiscale, video_embeds_multiscale):
                    embed_joint = img_embed.new_zeros(visual_pos_masks.sum(), img_embed.shape[-1])
                    embed_joint[image_mask_joint, :] = img_embed
                    embed_joint[video_mask_joint, :] = vid_embed
                    visual_embeds_multiscale_joint = visual_embeds_multiscale_joint + (embed_joint,)
                visual_embeds_multiscale = visual_embeds_multiscale_joint

        if feature_attention_mask is not None:
            audio_feature_lengths = torch.sum(feature_attention_mask, dim=1)
        else:
            audio_feature_lengths = None

        # compute position_ids with the absolute position (for RoPE)
        rope_cache_position = abs_cache_position if abs_cache_position is not None else cache_position
        if position_ids is None:
            if attention_mask is not None:
                if (
                    cache_position is None
                    or (cache_position is not None and cache_position[0] == 0)
                    or self.rope_deltas is None
                ):
                    delta0 = (1 - attention_mask).sum(dim=-1).unsqueeze(1)
                    position_ids, rope_deltas = self.get_rope_index(
                        input_ids, image_grid_thw, video_grid_thw,
                        attention_mask, use_audio_in_video,
                        audio_feature_lengths, video_second_per_grid,
                    )
                    rope_deltas = rope_deltas - delta0
                    self.rope_deltas = rope_deltas
                else:
                    batch_size, seq_length = input_ids.shape
                    delta = rope_cache_position[0] + self.rope_deltas if rope_cache_position is not None else 0
                    position_ids = torch.arange(seq_length, device=input_ids.device)
                    position_ids = position_ids.view(1, -1).expand(batch_size, -1)
                    position_ids = position_ids.add(delta)
                    position_ids = position_ids.unsqueeze(0).expand(3, -1, -1)

        outputs = self.model(
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            output_router_logits=output_router_logits,
            cache_position=cache_position,
            deepstack_visual_embeds=visual_embeds_multiscale,
            visual_pos_masks=visual_pos_masks,
            **{k: v for k, v in kwargs.items() if k not in ["deepstack_visual_embeds", "visual_pos_masks"]},
        )

        hidden_states = outputs[0]
        logits = self.lm_head(hidden_states)

        loss = None
        if labels is not None:
            loss = self.loss_function(
                logits=logits,
                labels=labels,
                vocab_size=self.config.get_text_config().vocab_size,
            )

        aux_loss = None
        if output_router_logits and hasattr(outputs, "router_logits"):
            aux_loss = load_balancing_loss_func(
                outputs.router_logits,
                self.num_experts,
                self.num_experts_per_tok,
                attention_mask,
            )
            if labels is not None and aux_loss is not None:
                loss = loss + self.router_aux_loss_coef * aux_loss.to(loss.device) if loss is not None else aux_loss

        if not return_dict:
            output = (logits,) + outputs[1:]
            return ((loss,) + output) if loss is not None else output

        return Qwen3OmniMoeThinkerCausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            aux_loss=aux_loss,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            rope_deltas=self.rope_deltas,
        )


def _copy_attention_weights_fast(old_attn, new_attn):
    """Efficiently copy the weights of an attention layer"""
    param_mappings = {
        "q_proj.weight": "q_proj.weight",
        "q_proj.bias": "q_proj.bias",
        "k_proj.weight": "k_proj.weight",
        "k_proj.bias": "k_proj.bias",
        "v_proj.weight": "v_proj.weight",
        "v_proj.bias": "v_proj.bias",
        "o_proj.weight": "o_proj.weight",
        "o_proj.bias": "o_proj.bias",
        "q_norm.weight": "q_norm.weight",
        "k_norm.weight": "k_norm.weight",
    }
    old_params = dict(old_attn.named_parameters())
    new_params = dict(new_attn.named_parameters())
    for old_name, new_name in param_mappings.items():
        if old_name in old_params and new_name in new_params:
            old_param = old_params[old_name]
            new_param = new_params[new_name]
            if old_param.shape == new_param.shape:
                new_param.data.copy_(old_param.data)


class ChunkKVQwen3OmniMoeForConditionalGeneration(Qwen3OmniMoeForConditionalGeneration):

    def __init__(self, config):
        # set ChunkKV parameters into config
        config.max_capacity_prompt = getattr(config, "max_capacity_prompt", 700)
        config.window_size = getattr(config, "window_size", 300)
        config.kernel_size = getattr(config, "kernel_size", 5)
        config.pooling = getattr(config, "pooling", "avgpool")
        config.segment_size = getattr(config, "segment_size", 40)

        if hasattr(config, "thinker_config"):
            config.thinker_config.max_capacity_prompt = config.max_capacity_prompt
            config.thinker_config.window_size = config.window_size
            config.thinker_config.kernel_size = config.kernel_size
            config.thinker_config.pooling = config.pooling
            config.thinker_config.segment_size = config.segment_size
            if hasattr(config.thinker_config, "text_config"):
                config.thinker_config.text_config.max_capacity_prompt = config.max_capacity_prompt
                config.thinker_config.text_config.window_size = config.window_size
                config.thinker_config.text_config.kernel_size = config.kernel_size
                config.thinker_config.text_config.pooling = config.pooling
                config.thinker_config.text_config.segment_size = config.segment_size

        super().__init__(config)

        if hasattr(self.thinker, "model"):
            self.thinker.model.__class__ = ChunkKVQwen3OmniMoeThinkerTextModel

        if hasattr(self.thinker, "model") and hasattr(self.thinker.model, "layers"):
            device = next(self.thinker.parameters()).device if list(self.thinker.parameters()) else None
            text_config = self.thinker.model.config

            for layer_idx, layer in enumerate(self.thinker.model.layers):
                if hasattr(layer, "self_attn"):
                    old_attn = layer.self_attn
                    attn_layer_idx = getattr(old_attn, "layer_idx", layer_idx)
                    new_attn = ChunkKVQwen3OmniMoeThinkerTextAttention(text_config, attn_layer_idx)
                    if (
                        hasattr(old_attn, "q_proj")
                        and hasattr(old_attn.q_proj, "weight")
                        and old_attn.q_proj.weight.numel() > 0
                    ):
                        _copy_attention_weights_fast(old_attn, new_attn)
                    if device is not None:
                        new_attn = new_attn.to(device)
                    layer.self_attn = new_attn

            self.thinker.__class__ = ChunkKVQwen3OmniMoeThinkerForConditionalGeneration

    def reset_kv_cache(self):
        """Reset the kv_cluster state of all attention layers (for a new session)"""
        if hasattr(self.thinker, "model") and hasattr(self.thinker.model, "layers"):
            for layer in self.thinker.model.layers:
                if hasattr(layer, "self_attn") and hasattr(layer.self_attn, "kv_cluster"):
                    # re-initialize the cluster
                    init_chunkkv(layer.self_attn)

