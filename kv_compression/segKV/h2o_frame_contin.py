"""
H2O Frame-Continuous KV Cache Compression for Qwen3Omni.
VoxZip frame-continuous variant: H2O heavy-hitter selection where the historical
tokens are grouped into fixed-size segments (frames) and whole frames are kept or
evicted together, combined with per-layer multimodal-entropy / prefill-score stats.
"""

import math
from typing import Optional, Tuple

import pdb
import torch
from torch import nn
import torch.utils.checkpoint
from transformers.modeling_outputs import BaseModelOutputWithPast
from transformers.cache_utils import DynamicCache
from transformers.masking_utils import create_causal_mask
import torch.nn.functional as F
from typing import List, Optional, Tuple, Union
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple, Callable, Union, Any
try:
    from typing import Unpack  # Python 3.11+
except ImportError:
    from typing_extensions import Unpack  # Python 3.10 and earlier
from transformers.modeling_outputs import ModelOutput
from transformers.cache_utils import Cache
from transformers.modeling_flash_attention_utils import FlashAttentionKwargs
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from transformers.models.qwen3_omni_moe.modeling_qwen3_omni_moe import (
    apply_rotary_pos_emb,
    Qwen3OmniMoeThinkerTextRMSNorm,
)
from transformers.models.qwen3_omni_moe.modeling_qwen3_omni_moe import (
    Qwen3OmniMoeThinkerForConditionalGeneration,
    Qwen3OmniMoeThinkerCausalLMOutputWithPast,
    Qwen3OmniMoeThinkerTextModel,
    Qwen3OmniMoeForConditionalGeneration,
    load_balancing_loss_func,
)

class H2OKVCache:
    """H2O KV Cache manager for Qwen3Omni - LayerWise version"""

    def __init__(
        self,
        heavy_budget: int = 1024,
        recent_budget: int = 512,
        k_seq_dim: int = 2,
        v_seq_dim: int = 2,
    ):
        """
        Args:
            heavy_budget: number of heavy-hitter tokens to keep
            recent_budget: number of recent tokens to keep
            k_seq_dim: sequence-dimension index of the key
            v_seq_dim: sequence-dimension index of the value
        """
        self.heavy_budget = heavy_budget
        self.recent_budget = recent_budget
        self.k_seq_dim = k_seq_dim
        self.v_seq_dim = v_seq_dim
        self.hh_score = None  # [num_heads, seq_len] - accumulated attention scores
        self.pre_hh_score = None
        self._first_call = True
        self.cache_size = heavy_budget + recent_budget

    def __call__(self, past_key_values: Optional[Tuple[torch.Tensor, torch.Tensor]], attn_score_cache: torch.Tensor, layer_hh_budget=None, layer_recent_budget=None, prefill_size=None, segment_size=4):
        self.layer_hh_budget = layer_hh_budget
        self.layer_recent_budget = layer_recent_budget
        self.prefill_size = prefill_size
        self.cache_size = self.layer_hh_budget + self.layer_recent_budget

        self._update_hh_score(attn_score_cache)

        if past_key_values is None:
            return None

        key_states, value_states = past_key_values
        seq_len = key_states.size(self.k_seq_dim)

        if seq_len <= self.cache_size:
            return past_key_values

        bsz, num_heads, _, head_dim = key_states.shape

        # For each head, select heavy hitters from historical tokens (excluding recent)
        if seq_len > self.recent_budget:
            # perform frame splitting: aggregate scores by frame, then keep or evict "whole frames"
            hist_len = seq_len - self.recent_budget
            segment_groups = hist_len // segment_size
            effective_len = segment_groups * segment_size

            if segment_groups == 0 or self.heavy_budget <= 0:
                keep_topk = torch.empty((num_heads, 0), dtype=torch.long, device=key_states.device)
            else:
                # only do heavy-hitter on the frame-divisible historical part; the tail (less than one frame) goes to recent
                select_hh_scores = self.hh_score[:, :effective_len]  # [num_heads, effective_len]

                # [num_heads, segment_groups, segment_size]
                hh_seg_score = select_hh_scores.view(num_heads, segment_groups, segment_size)
                # total score per frame: [num_heads, segment_groups]
                hh_seg_sum = hh_seg_score.sum(dim=-1)

                # how many "whole frames" each head keeps: a frame is either fully kept or fully evicted
                max_full_frames = self.heavy_budget // segment_size  # each frame contributes segment_size tokens
                if max_full_frames == 0:
                    keep_topk = torch.empty((num_heads, 0), dtype=torch.long, device=key_states.device)
                else:
                    frames_per_head = min(segment_groups, max_full_frames)

                    # for each head, select the top frames_per_head frames by total score, keep whole frames
                    _, top_frames = torch.topk(hh_seg_sum, k=frames_per_head, dim=-1)  # [num_heads, frames_per_head]

                    # vectorized optimization: generate all indices at once, avoiding a Python loop
                    # top_frames: [num_heads, frames_per_head]
                    # generate segment_size consecutive indices for each selected frame
                    device = key_states.device
                    # generate in-frame offsets: [segment_size]
                    frame_offsets = torch.arange(segment_size, device=device)  # [0, 1, ..., segment_size-1]
                    # compute the start position of each frame: [num_heads, frames_per_head]
                    frame_starts = top_frames * segment_size  # [num_heads, frames_per_head]
                    # broadcast-add to get all indices: [num_heads, frames_per_head, segment_size]
                    # frame_starts[:, :, None] expands to [num_heads, frames_per_head, 1]
                    # frame_offsets[None, None, :] expands to [1, 1, segment_size]
                    all_indices = frame_starts.unsqueeze(-1) + frame_offsets.unsqueeze(0).unsqueeze(0)
                    # [num_heads, frames_per_head * segment_size]
                    all_indices = all_indices.reshape(num_heads, -1)
                    # sort (within-frame is already ordered, but cross-frame concatenation needs sorting)
                    keep_topk = torch.sort(all_indices, dim=-1).values  # [num_heads, frames_per_head * segment_size]
        else:
            keep_topk = torch.empty((num_heads, 0), dtype=torch.long, device=key_states.device)

        # Keep recent tokens (same for all heads)
        keep_recent = torch.arange(
            seq_len - self.recent_budget, seq_len, device=key_states.device
        ).repeat(num_heads, 1)  # [num_heads, recent_budget]

        # Combine indices for each head
        keep_idx = torch.cat([keep_topk, keep_recent], dim=-1)  # [num_heads, cache_budget]

        # Create mask and select tokens
        # Qwen3Omni format: [b, np, sk, hn]
        # Each head selects tokens independently
        mask = torch.zeros(self.hh_score.shape, dtype=torch.bool, device=key_states.device)  # [num_heads, seq_len]
        mask = mask.scatter(-1, keep_idx, 1)  # Set selected positions to True

        # Extract selected tokens using mask
        compressed_keys = []
        compressed_values = []

        for head_idx in range(num_heads):
            head_mask = mask[head_idx]  # [seq_len]
            head_keep_idx = torch.where(head_mask)[0]  # [cache_budget] - indices for this head

            # Select tokens for this head
            k_head = key_states[:, head_idx, :, :]  # [b, sk, hn]
            v_head = value_states[:, head_idx, :, :]  # [b, sk, hn]

            k_compressed = k_head[:, head_keep_idx, :]  # [b, cache_budget, hn]
            v_compressed = v_head[:, head_keep_idx, :]  # [b, cache_budget, hn]

            compressed_keys.append(k_compressed.unsqueeze(1))  # [b, 1, cache_budget, hn]
            compressed_values.append(v_compressed.unsqueeze(1))  # [b, 1, cache_budget, hn]

        # Concatenate heads
        k_compressed = torch.cat(compressed_keys, dim=1)  # [b, np, cache_budget, hn]
        v_compressed = torch.cat(compressed_values, dim=1)  # [b, np, cache_budget, hn]

        # Update hh_score
        if self.hh_score is not None:
            self.hh_score = self.hh_score[mask].view(num_heads, self.cache_size)

        return (k_compressed, v_compressed)

    def _update_hh_score(self, attn_score_cache: torch.Tensor):
        """
        Update accumulated attention scores
        Args:
            attn_score_cache: [b, np, sq, sk] - attention probabilities
        """
        # Sum over batch and query dimensions: [b, np, sq, sk] -> [np, sk]
        if len(attn_score_cache.shape) == 4:
            num_new_tokens = attn_score_cache.shape[2]  # sq
            attn_score_cache = attn_score_cache.sum(0).sum(1)  # [np, sk]
        elif len(attn_score_cache.shape) == 2:
            if self.hh_score is None:
                # First time: all tokens are new
                num_new_tokens = attn_score_cache.shape[-1]
            else:
                # Calculate new tokens from length difference
                num_new_tokens = attn_score_cache.shape[-1] - self.hh_score.shape[-1]
                # Ensure num_new_tokens is positive (should be >= 0)
                if num_new_tokens < 0:
                    # Cache was compressed or reset, treat all as new
                    num_new_tokens = attn_score_cache.shape[-1]

        if self.hh_score is None:
            self.hh_score = attn_score_cache  # [np, sk]
        else:
            # print("shape of attention_score_cache : ", attn_score_cache.shape)
            # print("hh_score cache: ", self.hh_score.shape)
            # print("num_new_tokens : ", num_new_tokens)
            # Add to existing scores (excluding new tokens)
            if attn_score_cache.shape[-1] > self.hh_score.shape[-1]:
                # New tokens added
                if attn_score_cache.shape[-1] - num_new_tokens != self.hh_score.shape[-1]:
                    # Handle case where cache was compressed
                    self.hh_score = self.pre_hh_score if self.pre_hh_score is not None else self.hh_score
                # print(attn_score_cache.shape, self.hh_score.shape)
                attn_score_cache[:, :-num_new_tokens] += self.hh_score
                # Append new token scores
                if num_new_tokens > 1:
                    self.pre_hh_score = self.hh_score
                self.hh_score = attn_score_cache
            elif attn_score_cache.shape[-1] < self.hh_score.shape[-1]:
                # A new session starts: attn_score_cache is shorter than hh_score (likely a new sequence)
                self.hh_score = attn_score_cache
                self.pre_hh_score = None
            else:
                # Should not happen, but handle gracefully
                print(f"Warning: attn_score_cache.shape[-1] < self.hh_score.shape[-1], "
                      f"attn_score_cache.shape[-1]: {attn_score_cache.shape[-1]}, "
                      f"self.hh_score.shape[-1]: {self.hh_score.shape[-1]}")
                self.pre_hh_score = self.hh_score
                self.hh_score = attn_score_cache

    def _clean_scores(self):
        """Reset scores (useful for new sequences)"""
        self.hh_score = None
        self.pre_hh_score = None



def repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    batch, num_key_value_heads, slen, head_dim = hidden_states.shape
    if n_rep == 1:
        return hidden_states
    hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_key_value_heads, n_rep, slen, head_dim)
    return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)


def use_gqa_in_sdpa(attention_mask: Optional[torch.Tensor], key: torch.Tensor) -> bool:
    """Check whether GQA (Grouped Query Attention) can be used"""
    from transformers.utils import is_torch_npu_available, is_torch_xpu_available
    from transformers.utils.import_utils import is_torch_greater_or_equal

    _is_torch_greater_or_equal_than_2_5 = is_torch_greater_or_equal("2.5", accept_dev=True)
    _is_torch_greater_or_equal_than_2_8 = is_torch_greater_or_equal("2.8", accept_dev=True)
    _is_torch_xpu_available = is_torch_xpu_available()
    _is_torch_npu_available = is_torch_npu_available()

    if _is_torch_xpu_available:
        return _is_torch_greater_or_equal_than_2_8 and not isinstance(key, torch.fx.Proxy)
    if _is_torch_npu_available:
        return False
    return _is_torch_greater_or_equal_than_2_5 and attention_mask is None and not isinstance(key, torch.fx.Proxy)


class SdpaAttentionWithProbs(nn.Module):
    """SDPA Attention with chunked attention_probs computation for H2O"""

    def __init__(self, config, layer_idx):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.head_dim = getattr(config, "head_dim", config.hidden_size // config.num_attention_heads)
        self.num_key_value_groups = config.num_attention_heads // config.num_key_value_heads
        self.scaling = self.head_dim**-0.5
        self.attention_dropout = config.attention_dropout
        self.is_causal = True

    def forward(
        self,
        query_states: torch.Tensor,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Compute context_layer with PyTorch SDPA, and explicitly compute attention_probs by hand for H2O.
        """
        # handle GQA following the original sdpa_attention_forward logic
        # keep the original key_states and value_states (for computing attention_probs)
        original_key_states = key_states
        original_value_states = value_states

        sdpa_kwargs = {}
        use_gqa = use_gqa_in_sdpa(attention_mask, key_states)
        if not use_gqa:
            key_states = repeat_kv(key_states, self.num_key_value_groups)
            value_states = repeat_kv(value_states, self.num_key_value_groups)
        else:
            sdpa_kwargs = {"enable_gqa": True}

        # handle the 4D attention_mask (following the original implementation)
        if attention_mask is not None and attention_mask.ndim == 4:
            attention_mask = attention_mask[:, :, :, : key_states.shape[-2]]
            if attention_mask.shape[2] > query_states.shape[2]:
                attention_mask = attention_mask[:, :, :query_states.shape[2], :]
                #new add code here
            k_len, q_len = key_states.shape[-2], query_states.shape[-2]
            if (not self.training) and (attention_mask.shape[-1] != k_len or attention_mask.shape[-2] != q_len):
                # inference stage: if the mask length is wrong, just open it up (fully visible)
                dt = torch.bool if attention_mask.dtype == torch.bool else query_states.dtype
                attention_mask = torch.zeros((query_states.shape[0], 1, q_len, k_len), device=query_states.device, dtype=dt)
            else:
                attention_mask = attention_mask[:, :, :, :k_len]
                if attention_mask.shape[2] > q_len:
                    attention_mask = attention_mask[:, :, :q_len, :]
        # handle is_causal (following the original implementation)
        is_causal = None
        if is_causal is None:
            is_causal = query_states.shape[2] > 1 and attention_mask is None and getattr(self, "is_causal", True)

        # handle JIT tracing (following the original implementation)
        if torch.jit.is_tracing() and isinstance(is_causal, torch.Tensor):
            is_causal = is_causal.item()

        # handle the NPU special case (following the original implementation)
        from transformers.utils import is_torch_npu_available
        if is_torch_npu_available():
            if attention_mask is not None and attention_mask.dtype != torch.bool:
                attention_mask = torch.logical_not(attention_mask.bool()).to(query_states.device)
        # print(f"shape of query_states: {query_states.shape}, shape of key_states: {key_states.shape}, shape of value_states: {value_states.shape}")

        # ========= compute context with SDPA (following the original implementation) =========
        attn_output = torch.nn.functional.scaled_dot_product_attention(
            query_states,
            key_states,
            value_states,
            attn_mask=attention_mask,
            dropout_p=self.attention_dropout if self.training else 0.0,
            scale=self.scaling,
            is_causal=is_causal,
            **sdpa_kwargs,
        )

        # context: [b, np, sq, hn] -> [b, sq, np, hn]
        context_layer = attn_output.transpose(1, 2).contiguous()

        # ========= additionally compute attention_probs explicitly (chunked along the query dimension to reduce peak memory) =========
        # only used for H2O heavy-hitter statistics, can be computed under no_grad to save memory
        # note: when computing probs, the expanded key_states must be used (consistent with SDPA)
        with torch.no_grad():
            # if GQA is supported, we need to manually expand key_states for computing probs
            # if GQA is not supported, key_states has already been expanded
            if use_gqa:
                # when GQA is supported, expand for computing probs
                probs_key_states = repeat_kv(original_key_states, self.num_key_value_groups)
            else:
                # when GQA is not supported, key_states has already been expanded
                probs_key_states = key_states

            # query_states, probs_key_states: [b, np, sq/sk, hn]
            bsz, num_heads, sq, head_dim = query_states.shape
            sk = probs_key_states.shape[2]

            key_t = probs_key_states.transpose(-2, -1)  # [b, np, hn, sk]

            chunk_size = getattr(self.config, "sdpa_attn_chunk_size", 256)
            probs_chunks = []

            for start in range(0, sq, chunk_size):
                end = min(start + chunk_size, sq)
                q_chunk = query_states[:, :, start:end, :]  # [b, np, s', hn]

                # compute scores by scaling: [b, np, s', sk]
                scores = torch.matmul(q_chunk, key_t) * self.scaling

                # build / apply a mask consistent with the original attention semantics
                # note: this must stay consistent with the original eager_attention_forward logic
                if attention_mask is not None:
                    # if there is an attention_mask, use it (the 4D case has already been handled)
                    if attention_mask.ndim == 4:
                        attn_mask_chunk = attention_mask[:, :, start:end, :sk]  # [b,1,s',sk]
                    else:
                        attn_mask_chunk = attention_mask[:, start:end, :sk] if attention_mask.ndim == 3 else None
                    if attn_mask_chunk is not None:
                        # in attention_mask, True means masked, needs to be converted to -inf
                        scores = scores + attn_mask_chunk
                elif is_causal and sq == sk:
                    # causal mask: for each absolute position i (start<=i<end), only j<=i is visible
                    row_idx = torch.arange(start, end, device=scores.device)
                    col_idx = torch.arange(sk, device=scores.device)
                    # True means masked (j > i)
                    mask_2d = col_idx.unsqueeze(0) > row_idx.unsqueeze(1)  # [s', sk]
                    attn_mask_chunk = mask_2d.view(1, 1, end - start, sk)  # [1,1,s',sk]
                    scores = scores.masked_fill(attn_mask_chunk, float("-inf"))

                probs = F.softmax(scores, dim=-1)  # [b, np, s', sk]
                probs = probs.type_as(value_states)
                probs_chunks.append(probs)

            attention_probs = torch.cat(probs_chunks, dim=2)  # [b, np, sq, sk]

        return context_layer, attention_probs


class D2OQwen3OmniMoeThinkerTextAttention(nn.Module):
    """Multi-headed attention with H2O KV Cache compression"""

    def __init__(self, config, layer_idx):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.head_dim = getattr(config, "head_dim", config.hidden_size // config.num_attention_heads)
        self.num_key_value_groups = config.num_attention_heads // config.num_key_value_heads
        self.hh_size = config.heavy_budget
        self.recent_size = config.recent_budget
        self.scaling = self.head_dim**-0.5
        self.attention_dropout = config.attention_dropout
        self.is_causal = True
        # this D2O variant for Qwen3Omni uses "absolute budget", no longer relies on ratio
        self.hh_ratio = getattr(config, 'hh_ratio', None)
        self.recent_ratio = getattr(config, 'recent_ratio', None)
        self.alpha = getattr(config, 'alpha', 0.5)
        self.belta = getattr(config, 'belta', 0.5)
        self.segment_size = getattr(config, 'segment_size', 4)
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
        self.q_norm = Qwen3OmniMoeThinkerTextRMSNorm(
            self.head_dim, eps=config.rms_norm_eps
        )
        self.k_norm = Qwen3OmniMoeThinkerTextRMSNorm(
            self.head_dim, eps=config.rms_norm_eps
        )
        self.sliding_window = None

        # H2O KV Cache manager
        self.kv_cache = H2OKVCache(
            heavy_budget=self.hh_size,
            recent_budget=self.recent_size,
            k_seq_dim=2,
            v_seq_dim=2
        )

        # SDPA Attention with probs computation
        self.sdpa_attention = SdpaAttentionWithProbs(config, layer_idx)

        self.total_hh_budget = config.heavy_budget  # global heavy budget
        self.total_recent_budget = config.recent_budget  # global recent budget
        self.layer_hh_budget = config.heavy_budget  # heavy budget of the current layer (initialized to the global value)
        self.layer_recent_budget = config.recent_budget  # recent budget of the current layer (initialized to the global value)
        self.multimodal_entropy = 0  # initialization
        self.prfill_size = 0  # initialization
        self.prefill_score = None
        self.layer_nums = config.num_hidden_layers

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: Optional[torch.Tensor],
        past_key_values: Optional[Cache] = None,
        cache_position: Optional[torch.LongTensor] = None,
        **kwargs: Unpack[FlashAttentionKwargs],
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)

        query_states = self.q_norm(self.q_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
        key_states = self.k_norm(self.k_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
        value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

        cos, sin = position_embeddings
        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)
        if past_key_values is not None:
            past_seen_tokens = past_key_values.layers[self.layer_idx].keys.shape[-2] if past_key_values.layers[self.layer_idx].keys is not None else 0
        else:
            past_seen_tokens = 0
        cache_position = torch.arange(
                past_seen_tokens, past_seen_tokens + query_states.shape[2], device=query_states.device
            )
        batch_size = query_states.shape[0]
        relative_position_ids = cache_position.view(1, -1).expand(batch_size, -1)

        # handle past_key_values
        if past_key_values is not None:
            # sin and cos are specific to RoPE models; cache_position needed for the static cache
            cache_kwargs = {"sin": sin, "cos": cos, "cache_position": cache_position}
            key_states, value_states = past_key_values.update(key_states, value_states, self.layer_idx, cache_kwargs)



        attention_mask = create_causal_mask(
            config=self.config,
            input_embeds=query_states,
            attention_mask=attention_mask,
            cache_position=cache_position,
            past_key_values=past_key_values,
            position_ids=relative_position_ids,  # use relative positions instead of absolute positions
        )
        # compute attention with SDPA, and obtain attention_probs at the same time
        attn_output, attn_weights = self.sdpa_attention(
            query_states,
            key_states,
            value_states,
            attention_mask=attention_mask,
        )

        # Get sequence length info
        q_len = attn_weights.shape[-2]  # query length

        if q_len != 1:  # prefilling stage
            # Compute multimodal_entropy in prefilling stage
            attn_weights_draw = attn_weights.detach().clone()
            # Compress to num_key_value_heads if needed
            if attn_weights_draw.shape[1] != self.config.num_key_value_heads:
                bsz, num_attn_heads, sq, sk = attn_weights_draw.shape
                num_kv_heads = self.config.num_key_value_heads
                num_groups = num_attn_heads // num_kv_heads
                attn_weights_draw = attn_weights_draw.view(bsz, num_kv_heads, num_groups, sq, sk).sum(dim=2)

            attn_sum = attn_weights_draw.sum(dim=-2)  # [bsz, num_kv_heads, sk]
            attn_variance = attn_sum.var(dim=-1).mean(dim=0)  # [sk]

            if attn_variance.numel() > 1:
                attn_variance_min = attn_variance.min()
                attn_variance_max = attn_variance.max()
                if attn_variance_max > attn_variance_min:
                    normalized_variance = (attn_variance - attn_variance_min) / (attn_variance_max - attn_variance_min + 1e-6)
                    self.multimodal_entropy = normalized_variance.mean(dim=0)
                else:
                    self.multimodal_entropy = 0.0
            else:
                self.multimodal_entropy = 0.0

            # Save prefill_score
            if attn_weights.shape[1] != self.config.num_key_value_heads:
                bsz, num_attn_heads, sq, sk = attn_weights.shape
                num_kv_heads = self.config.num_key_value_heads
                num_groups = num_attn_heads // num_kv_heads
                attn_weights_compressed_for_score = attn_weights.view(bsz, num_kv_heads, num_groups, sq, sk).sum(dim=2)
            else:
                attn_weights_compressed_for_score = attn_weights
            self.prefill_score = attn_weights_compressed_for_score.detach().clone().sum(0).sum(1)  # [num_kv_heads, sk]

            # Record prefill_size
            flag = True
            if past_key_values is not None:
                if hasattr(past_key_values, 'layers') and self.layer_idx < len(past_key_values.layers):
                    layer_cache = past_key_values.layers[self.layer_idx]
                    if hasattr(layer_cache, 'keys'):
                        self.prfill_size = layer_cache.keys.shape[-2]
                        if flag:
                            # print('self.prfill_size', self.prfill_size)
                            flag = False

        if past_key_values is not None:
            # past_key_values is usually a DynamicCache containing a layers list
            if hasattr(past_key_values, 'layers') and self.layer_idx < len(past_key_values.layers):
                layer_cache = past_key_values.layers[self.layer_idx]
                if hasattr(layer_cache, 'keys') and hasattr(layer_cache, 'values'):
                    current_kv = (layer_cache.keys, layer_cache.values)
                    # the number of heads of attention_probs is num_attention_heads (expanded)
                    # but the number of heads of the KV cache is num_key_value_heads (not expanded), so attention_probs needs to be compressed back to num_key_value_heads
                    if attn_weights.shape[1] != current_kv[0].shape[1]:
                        # attn_weights: [b, num_attention_heads, sq, sk]
                        # needs to be compressed to [b, num_key_value_heads, sq, sk]
                        bsz, num_attn_heads, sq, sk = attn_weights.shape
                        num_kv_heads = current_kv[0].shape[1]
                        num_groups = num_attn_heads // num_kv_heads
                        # reshape to [b, num_kv_heads, num_groups, sq, sk], then sum
                        attn_weights_reshaped = attn_weights.view(bsz, num_kv_heads, num_groups, sq, sk)
                        attn_weights_compressed = attn_weights_reshaped.sum(dim=2)  # [b, num_kv_heads, sq, sk]
                    else:
                        attn_weights_compressed = attn_weights

                    # D2O compression with three branches
                    compressed_kv = None

                    if q_len != 1 and self.layer_hh_budget != 0:
                        # In prefilling stage, compress if current length exceeds budget
                        cache_size = self.layer_hh_budget + self.layer_recent_budget
                        attention_score = attn_weights_compressed.detach().clone().sum(0).sum(1)  # [num_kv_heads, sk]
                        # if self.layer_idx != 0 and self.layer_idx != 1 and self.layer_idx != self.layer_nums - 1:
                        #     compressed_kv = self.kv_cache(current_kv, attention_score, self.layer_hh_budget, self.layer_recent_budget, self.prfill_size)
                        compressed_kv = self.kv_cache(current_kv, attention_score, self.layer_hh_budget, self.layer_recent_budget, self.prfill_size, self.segment_size)
                    # if self.layer_idx != 0:
                    #     compressed_kv = self.kv_cache(current_kv, attn_weights_compressed, self.layer_hh_budget, self.layer_recent_budget, self.prfill_size)
                        if compressed_kv is not None:
                            layer_cache.keys = compressed_kv[0]
                            layer_cache.values = compressed_kv[1]
                    else:
                        compressed_kv = self.kv_cache(current_kv, attn_weights_compressed, self.layer_hh_budget, self.layer_recent_budget, self.prfill_size)
                        if compressed_kv is not None:
                            layer_cache.keys = compressed_kv[0]
                            layer_cache.values = compressed_kv[1]
            else:
                raise ValueError("past_key_values is not a DynamicCache")


        attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        attn_output = self.o_proj(attn_output)
        return attn_output, attn_weights


class D2OQwen3OmniMoeThinkerTextModel(Qwen3OmniMoeThinkerTextModel):
    """
    Qwen3OmniMoeThinkerTextModel with H2O KV Cache compression support.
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
        deepstack_visual_embeds: Optional[list[torch.Tensor]] = None,
        **kwargs: Unpack[FlashAttentionKwargs],
    ):


        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")

        # torch.jit.trace() doesn't support cache objects in the output
        if use_cache and past_key_values is None and not torch.jit.is_tracing():
            past_key_values = DynamicCache(config=self.config)

        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)

        if cache_position is None:
            past_seen_tokens = past_key_values.get_seq_length() if past_key_values is not None else 0
            cache_position = torch.arange(
                past_seen_tokens, past_seen_tokens + inputs_embeds.shape[1], device=inputs_embeds.device
            )

        # the hard coded `3` is for temporal, height and width.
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
        # because create_causal_mask uses cache_position and past_key_values (relative positions)
        batch_size = inputs_embeds.shape[0]
        relative_position_ids = cache_position.view(1, -1).expand(batch_size, -1)

        attention_mask = create_causal_mask(
            config=self.config,
            input_embeds=inputs_embeds,
            attention_mask=attention_mask,
            cache_position=cache_position,
            past_key_values=past_key_values,
            position_ids=relative_position_ids,  # use relative positions instead of absolute positions
        )

        hidden_states = inputs_embeds

        # create position embeddings to be shared across the decoder layers
        position_embeddings = self.rotary_emb(hidden_states, position_ids)
        # decoder layers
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

            # add visual features to the hidden states of first several layers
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


class D2OQwen3OmniMoeThinkerForConditionalGeneration(Qwen3OmniMoeThinkerForConditionalGeneration):
    """
    Qwen3OmniMoeThinkerForConditionalGeneration with H2O KV Cache compression support.
    Adds absolute-position tracking to support correct RoPE encoding after compression.
    """

    def __init__(self, config):
        super().__init__(config)

    def _update_model_kwargs_for_generation(
        self,
        outputs: ModelOutput,
        model_kwargs: dict[str, Any],
        is_encoder_decoder: bool = False,
        num_new_tokens: int = 1,
    ) -> dict[str, Any]:
        """Rewritten to update both relative and absolute positions"""
        # first call the parent method to update the basic model_kwargs
        model_kwargs = super()._update_model_kwargs_for_generation(
            outputs, model_kwargs, is_encoder_decoder, num_new_tokens
        )

        # update the absolute position: always increments, unaffected by compression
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
        """Rewritten to set the absolute position and update the relative position"""
        # call the parent method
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

            if inputs_embeds is not None:
                num_new_tokens = inputs_embeds.shape[1]
            else:
                num_new_tokens = input_ids.shape[1]

            # update the relative position (based on the compressed cache length)
            device = input_ids.device if input_ids is not None else inputs_embeds.device
            model_inputs["cache_position"] = torch.arange(
                actual_cache_length,
                actual_cache_length + num_new_tokens,
                dtype=torch.long,
                device=device
            )
            if "abs_cache_position" not in model_inputs:
                # check whether abs_cache_position is set, since it is needed to compute RoPE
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
        abs_cache_position=None,  # newly added parameter
        video_second_per_grid=None,
        return_dict: Optional[bool] = None,
        **kwargs,
    ) -> Union[tuple, Qwen3OmniMoeThinkerCausalLMOutputWithPast]:
        """Rewritten forward to compute position_ids with abs_cache_position (for RoPE)"""

        return_dict = return_dict if return_dict is not None else self.config.use_return_dict
        output_router_logits = (
            output_router_logits if output_router_logits is not None else self.config.text_config.output_router_logits
        )

        # handle inputs_embeds (copied from the original code)
        if inputs_embeds is None:
            inputs_embeds = self.get_input_embeddings()(input_ids)

        visual_embeds_multiscale = None
        visual_pos_masks = None
        # Merge text, audios, image and video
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
                        input_ids,
                        image_grid_thw,
                        video_grid_thw,
                        attention_mask,
                        use_audio_in_video,
                        audio_feature_lengths,
                        video_second_per_grid,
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

        # call the model, passing only inputs_embeds (not input_ids)
        outputs = self.model(
            attention_mask=attention_mask,
            position_ids=position_ids,  # use position_ids based on the absolute position (for RoPE)
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            output_router_logits=output_router_logits,
            cache_position=cache_position,  # use relative positions (for attention_mask)
            deepstack_visual_embeds=visual_embeds_multiscale,
            visual_pos_masks=visual_pos_masks,
            **{k: v for k, v in kwargs.items() if k not in ["deepstack_visual_embeds", "visual_pos_masks"]},
        )

        hidden_states = outputs[0]
        logits = self.lm_head(hidden_states)

        loss = None
        if labels is not None:
            # compute the loss with the parent's loss_function
            loss = self.loss_function(
                logits=logits,
                labels=labels,
                vocab_size=self.config.get_text_config().vocab_size
            )

        # handle router logits and aux_loss (if needed)
        aux_loss = None
        if output_router_logits and hasattr(outputs, 'router_logits'):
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
    """
    Efficiently copy the weights of an attention layer (direct parameter copy, much faster than load_state_dict).
    """
    # copy parameters directly, avoiding the overhead of building a state_dict
    param_mappings = {
        'q_proj.weight': 'q_proj.weight',
        'q_proj.bias': 'q_proj.bias',
        'k_proj.weight': 'k_proj.weight',
        'k_proj.bias': 'k_proj.bias',
        'v_proj.weight': 'v_proj.weight',
        'v_proj.bias': 'v_proj.bias',
        'o_proj.weight': 'o_proj.weight',
        'o_proj.bias': 'o_proj.bias',
        'q_norm.weight': 'q_norm.weight',
        'k_norm.weight': 'k_norm.weight',
    }

    # build the parameter dict in one shot
    old_params = dict(old_attn.named_parameters())
    new_params = dict(new_attn.named_parameters())

    for old_name, new_name in param_mappings.items():
        if old_name in old_params and new_name in new_params:
            old_param = old_params[old_name]
            new_param = new_params[new_name]
            if old_param.shape == new_param.shape:
                new_param.data.copy_(old_param.data)


class H2O_frame_contin_Qwen3OmniMoeForConditionalGeneration(Qwen3OmniMoeForConditionalGeneration):

    def __init__(self, config):
        # setting H2O parameters to config
        config.heavy_budget = getattr(config, 'heavy_budget', 1024)
        config.recent_budget = getattr(config, 'recent_budget', 512)
        if hasattr(config, 'thinker_config'):
            config.thinker_config.heavy_budget = config.heavy_budget
            config.thinker_config.recent_budget = config.recent_budget
            if hasattr(config.thinker_config, 'text_config'):
                config.thinker_config.text_config.heavy_budget = config.heavy_budget
                config.thinker_config.text_config.recent_budget = config.recent_budget

        super().__init__(config)

        # replace thinker.model to H2O version (using rewritten forward method)
        if hasattr(self.thinker, 'model'):
            self.thinker.model.__class__ = D2OQwen3OmniMoeThinkerTextModel

        # replace attention layers in thinker to H2O version (weights will be automatically loaded when from_pretrained)
        if hasattr(self.thinker, 'model') and hasattr(self.thinker.model, 'layers'):
            device = next(self.thinker.parameters()).device if list(self.thinker.parameters()) else None
            # use model's config (text_config), because attention layers need text_config
            text_config = self.thinker.model.config

            for layer_idx, layer in enumerate(self.thinker.model.layers):
                if hasattr(layer, 'self_attn'):
                    old_attn = layer.self_attn
                    attn_layer_idx = getattr(old_attn, 'layer_idx', layer_idx)
                    new_attn = D2OQwen3OmniMoeThinkerTextAttention(text_config, attn_layer_idx)
                    # if weights are already initialized, copy them; otherwise they are auto-loaded at from_pretrained
                    if hasattr(old_attn, 'q_proj') and hasattr(old_attn.q_proj, 'weight') and old_attn.q_proj.weight.numel() > 0:
                        _copy_attention_weights_fast(old_attn, new_attn)
                    if device is not None:
                        new_attn = new_attn.to(device)
                    layer.self_attn = new_attn

            # change the thinker's type to the H2O version (keep the original structure, only replace methods)
            self.thinker.__class__ = D2OQwen3OmniMoeThinkerForConditionalGeneration

    def reset_kv_cache_scores(self):
        """Reset the kv_cache state of all attention layers (for a new session)"""
        if hasattr(self.thinker, 'model') and hasattr(self.thinker.model, 'layers'):
            for layer in self.thinker.model.layers:
                if hasattr(layer, 'self_attn') and hasattr(layer.self_attn, 'kv_cache'):
                    layer.self_attn.kv_cache._clean_scores()
                    # reset all D2O-related states, ensuring the new session starts from a clean state
                    if hasattr(layer.self_attn, 'multimodal_entropy'):
                        layer.self_attn.multimodal_entropy = 0
                    if hasattr(layer.self_attn, 'prfill_size'):
                        layer.self_attn.prfill_size = 0
                    if hasattr(layer.self_attn, 'prefill_score'):
                        layer.self_attn.prefill_score = None
                    # reset to the initial budget (a new session needs to recompute the dynamic allocation)
                    if hasattr(layer.self_attn, 'layer_hh_budget'):
                        layer.self_attn.layer_hh_budget = layer.self_attn.total_hh_budget
                    if hasattr(layer.self_attn, 'layer_recent_budget'):
                        layer.self_attn.layer_recent_budget = layer.self_attn.total_recent_budget
                    # reset the kv_cache budget
                    if hasattr(layer.self_attn, 'kv_cache'):
                        layer.self_attn.kv_cache.hh_size = layer.self_attn.total_hh_budget
                        layer.self_attn.kv_cache.recent_size = layer.self_attn.total_recent_budget
                        layer.self_attn.kv_cache.cache_size = layer.self_attn.total_hh_budget + layer.self_attn.total_recent_budget

