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


class PyramidKVCluster():
    def __init__(self, num_hidden_layers = 32, window_size = 300, max_capacity_prompt = 256 + 64, kernel_size = 5, pooling = 'avgpool', beta = 20, num_layers = 80, layer_idx=None, merge = None):
        
        self.layer_idx = layer_idx
        self.num_hidden_layers = num_hidden_layers
        
        self.steps = -1
        self.beta = beta
        
        self.window_size = window_size
        print("window_size:", window_size)
        self.max_capacity_prompt = max_capacity_prompt
        assert self.max_capacity_prompt - self.window_size > 0
        self.kernel_size = kernel_size
        self.pooling = pooling
        self.merge = merge

    def reset(self, window_size = 64, max_capacity_prompt = 256 + 64, kernel_size = 5, pooling = 'avgpool', merge = None):
        self.window_size = window_size
        self.max_capacity_prompt = max_capacity_prompt
        assert self.max_capacity_prompt - self.window_size > 0
        self.kernel_size = kernel_size
        self.pooling = pooling
        self.merge = merge

    def update_kv(self, key_states, query_states, value_states, attention_mask, num_key_value_groups):

        # check if prefix phase
        # assert key_states.shape[-2] == query_states.shape[-2]
        bsz, num_heads, q_len, head_dim = query_states.shape
        if num_key_value_groups > 1:
            key_states_repeat = repeat_kv(key_states, num_key_value_groups)
        # TODO
        # window_sizes = 32
        min_num = (self.max_capacity_prompt - self.window_size) // self.beta
        max_num = (self.max_capacity_prompt - self.window_size) * 2 - min_num
        
        steps = (max_num - min_num) // (self.num_hidden_layers - 1)
        max_capacity_prompt = max_num - self.layer_idx * steps
        # max_capacity_prompt = self.max_capacity_prompt
        print(f"PyramidKV max_capacity_prompt {max_capacity_prompt}, in layer {self.layer_idx}")
        if key_states.shape[-2] < max_capacity_prompt:
            return key_states, value_states
        else:
            actual_window_size = min(self.window_size, q_len)
            attn_weights = torch.matmul(query_states[..., -actual_window_size:, :], key_states_repeat.transpose(2, 3)) / math.sqrt(head_dim)

            if num_key_value_groups > 1:
                bsz, num_attn_heads, sq, sk = attn_weights.shape
                num_kv_heads = key_states.shape[1]
                num_groups = num_attn_heads // num_kv_heads  # should equal 8
                if(num_groups != num_key_value_groups):
                    raise ValueError('num_groups != num_key_value_groups')
                attn_weights = attn_weights.view(bsz, num_kv_heads, num_groups, sq, sk)
                attn_weights = attn_weights.sum(dim=2)

            mask = torch.full((actual_window_size, actual_window_size), torch.finfo(attn_weights.dtype).min, device=attn_weights.device)
            mask_cond = torch.arange(mask.size(-1), device=attn_weights.device)
            mask.masked_fill_(mask_cond < (mask_cond + 1).view(mask.size(-1), 1), 0)
            mask = mask.to(attn_weights.device)
            attention_mask = mask[None, None, :, :]

            attn_weights[:, :, -actual_window_size:, -actual_window_size:] += attention_mask

            attn_weights = nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query_states.dtype)
            attn_weights_sum = attn_weights[:, :, -actual_window_size:, : -actual_window_size].sum(dim = -2)
            if self.pooling == 'avgpool':
                attn_cache = F.avg_pool1d(attn_weights_sum, kernel_size = self.kernel_size, padding=self.kernel_size//2, stride=1)
            elif self.pooling == 'maxpool':
                attn_cache = F.max_pool1d(attn_weights_sum, kernel_size = self.kernel_size, padding=self.kernel_size//2, stride=1)
            else:
                raise ValueError('Pooling method not supported')
            if max_capacity_prompt - actual_window_size <= 0:
                actual_window_size = (int) (max_capacity_prompt * 0.3)
                print(f"PyramidKV actual_window_size {actual_window_size}, in layer {self.layer_idx}")
            indices = attn_cache.topk(max_capacity_prompt - actual_window_size, dim=-1).indices
            indices = indices.unsqueeze(-1).expand(-1, -1, -1, head_dim)
            # [bsz, num_heads, max_capacity_prompt - window_size, head_dim]， dim 2  is max_capacity_prompt - window_size
            k_past_compress = key_states[:, :, :-actual_window_size, :].gather(dim = 2, index = indices)
            v_past_compress = value_states[:, :, :-actual_window_size, :].gather(dim = 2, index = indices)
            k_cur = key_states[:, :, -actual_window_size:, :]
            v_cur = value_states[:, :, -actual_window_size:, :]
            key_states = torch.cat([k_past_compress, k_cur], dim = 2)
            value_states = torch.cat([v_past_compress, v_cur], dim = 2)
            return key_states, value_states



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
        Compute context_layer using PyTorch SDPA, while explicitly computing attention_probs manually for H2O use.
        """
        # Handle GQA following the original sdpa_attention_forward logic
        # Save the original key_states and value_states (used to compute attention_probs)
        original_key_states = key_states
        original_value_states = value_states

        sdpa_kwargs = {}
        use_gqa = use_gqa_in_sdpa(attention_mask, key_states)
        if not use_gqa:
            key_states = repeat_kv(key_states, self.num_key_value_groups)
            value_states = repeat_kv(value_states, self.num_key_value_groups)
        else:
            sdpa_kwargs = {"enable_gqa": True}

        # Handle 4D attention_mask (following the original implementation)
        if attention_mask is not None and attention_mask.ndim == 4:
            attention_mask = attention_mask[:, :, :, : key_states.shape[-2]]
            if attention_mask.shape[2] > query_states.shape[2]:
                attention_mask = attention_mask[:, :, :query_states.shape[2], :]
                #new add code here
            k_len, q_len = key_states.shape[-2], query_states.shape[-2]
            if (not self.training) and (attention_mask.shape[-1] != k_len or attention_mask.shape[-2] != q_len):
                # Inference stage: if mask length is wrong, just relax it (fully visible)
                dt = torch.bool if attention_mask.dtype == torch.bool else query_states.dtype
                attention_mask = torch.zeros((query_states.shape[0], 1, q_len, k_len), device=query_states.device, dtype=dt)
            else:
                attention_mask = attention_mask[:, :, :, :k_len]
                if attention_mask.shape[2] > q_len:
                    attention_mask = attention_mask[:, :, :q_len, :]
        # Handle is_causal (following the original implementation)
        is_causal = None
        if is_causal is None:
            is_causal = query_states.shape[2] > 1 and attention_mask is None and getattr(self, "is_causal", True)

        # Handle JIT tracing (following the original implementation)
        if torch.jit.is_tracing() and isinstance(is_causal, torch.Tensor):
            is_causal = is_causal.item()

        # Handle NPU special case (following the original implementation)
        from transformers.utils import is_torch_npu_available
        if is_torch_npu_available():
            if attention_mask is not None and attention_mask.dtype != torch.bool:
                attention_mask = torch.logical_not(attention_mask.bool()).to(query_states.device)
        # print(f"shape of query_states: {query_states.shape}, shape of key_states: {key_states.shape}, shape of value_states: {value_states.shape}")

        # ========= Compute context with SDPA (following the original implementation) =========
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

        # ========= Additionally compute an explicit copy of attention_probs (chunked over the query dimension to reduce peak memory) =========
        # Only used for H2O heavy-hitter statistics; can be computed under no_grad to save memory
        # Note: when computing probs, the expanded key_states must be used (consistent with SDPA)
        with torch.no_grad():
            # If GQA is supported, we need to manually expand key_states for computing probs
            # If GQA is not supported, key_states has already been expanded
            if use_gqa:
                # When GQA is supported, expand for computing probs
                probs_key_states = repeat_kv(original_key_states, self.num_key_value_groups)
            else:
                # When GQA is not supported, key_states has already been expanded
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

                # Compute scores by scaling: [b, np, s', sk]
                scores = torch.matmul(q_chunk, key_t) * self.scaling

                # Build / apply a mask consistent with the original attention semantics
                # Note: this must stay consistent with the original eager_attention_forward logic
                if attention_mask is not None:
                    # If there is an attention_mask, use it (4D case already handled)
                    if attention_mask.ndim == 4:
                        attn_mask_chunk = attention_mask[:, :, start:end, :sk]  # [b,1,s',sk]
                    else:
                        attn_mask_chunk = attention_mask[:, start:end, :sk] if attention_mask.ndim == 3 else None
                    if attn_mask_chunk is not None:
                        # In attention_mask, True means masked, needs to be converted to -inf
                        scores = scores + attn_mask_chunk
                elif is_causal and sq == sk:
                    # Causal mask: for each absolute position i (start<=i<end), only j<=i is visible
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
        self.scaling = self.head_dim**-0.5
        self.attention_dropout = config.attention_dropout
        self.is_causal = True
        # This D2O version for Qwen3Omni uses "absolute budget" and no longer relies on ratio
        self.hh_ratio = getattr(config, 'hh_ratio', None)
        self.recent_ratio = getattr(config, 'recent_ratio', None)
        self.alpha = getattr(config, 'alpha', 0.5)
        self.belta = getattr(config, 'belta', 0.5)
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
        self.kv_cache = PyramidKVCluster(
            window_size = self.config.window_size,
            max_capacity_prompt = self.config.max_capacity_prompt,
            num_hidden_layers=self.config.num_hidden_layers,
            layer_idx=self.layer_idx
        )

        # SDPA Attention with probs computation
        self.sdpa_attention = SdpaAttentionWithProbs(config, layer_idx)
        self.layer_nums = config.num_hidden_layers
        # PyramidKV-style fixed allocation parameters
        self.beta = getattr(config, 'pyramid_beta', 20)  # similar to the beta parameter of PyramidKV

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
        is_prefill = hidden_states.shape[-2] > 1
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

        # Handle past_key_values
        if past_key_values is not None:
            # sin and cos are specific to RoPE models; cache_position needed for the static cache
            cache_kwargs = {"sin": sin, "cos": cos, "cache_position": cache_position}
            key_states, value_states = past_key_values.update(key_states, value_states, self.layer_idx, cache_kwargs)

            if key_states.shape[-2] > self.kv_cache.max_capacity_prompt:
                # Compress the KV cache
                key_states, value_states = self.kv_cache.update_kv(key_states, query_states, value_states, attention_mask, self.num_key_value_groups)
                # Directly replace this layer's cache (because update_kv already returns the fully compressed cache)
                past_key_values.layers[self.layer_idx].keys = key_states
                past_key_values.layers[self.layer_idx].values = value_states
        
        
        attention_mask = create_causal_mask(
            config=self.config,
            input_embeds=query_states,
            attention_mask=attention_mask,
            cache_position=cache_position,
            past_key_values=past_key_values,
            position_ids=relative_position_ids,  # use relative positions instead of absolute positions
        )
        # Compute attention with SDPA, while obtaining attention_probs
        attn_output, attn_weights = self.sdpa_attention(
            query_states,
            key_states,
            value_states,
            attention_mask=attention_mask,
        )       
        
        attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        attn_output = self.o_proj(attn_output)
        return attn_output, attn_weights


class D2OQwen3OmniMoeThinkerTextModel(Qwen3OmniMoeThinkerTextModel):
    """
    Qwen3OmniMoeThinkerTextModel with H2O KV Cache compression support.
    Rewrites the forward method to ensure attention_mask uses relative-position position_ids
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

        # Key change: compute attention_mask using relative-position position_ids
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
    Adds absolute position tracking to support correct RoPE encoding after compression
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
        # First call the parent method to update the basic model_kwargs
        model_kwargs = super()._update_model_kwargs_for_generation(
            outputs, model_kwargs, is_encoder_decoder, num_new_tokens
        )
        
        # Update absolute position: always increments, unaffected by compression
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
        """Rewritten to set absolute position and update relative position"""
        # Call the parent method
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
            
            # Update relative position (based on the compressed cache length)
            device = input_ids.device if input_ids is not None else inputs_embeds.device
            model_inputs["cache_position"] = torch.arange(
                actual_cache_length,
                actual_cache_length + num_new_tokens,
                dtype=torch.long,
                device=device
            )
            if "abs_cache_position" not in model_inputs:
                #Check whether abs_cache_position is set, since it is needed to compute RoPE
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
        """Rewrite forward to use abs_cache_position to compute position_ids (for RoPE)"""
        
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict
        output_router_logits = (
            output_router_logits if output_router_logits is not None else self.config.text_config.output_router_logits
        )

        # Handle inputs_embeds (copied from the original code)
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

        # Use absolute position to compute position_ids (for RoPE)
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
        
        # Call the model, passing only inputs_embeds (not input_ids)
        outputs = self.model(
            attention_mask=attention_mask,
            position_ids=position_ids,  # use position_ids based on absolute position (for RoPE)
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            output_router_logits=output_router_logits,
            cache_position=cache_position,  # use relative position (for attention_mask)
            deepstack_visual_embeds=visual_embeds_multiscale,
            visual_pos_masks=visual_pos_masks,
            **{k: v for k, v in kwargs.items() if k not in ["deepstack_visual_embeds", "visual_pos_masks"]},
        )
        
        hidden_states = outputs[0]
        logits = self.lm_head(hidden_states)
        
        loss = None
        if labels is not None:
            # Compute loss using the parent's loss_function
            loss = self.loss_function(
                logits=logits, 
                labels=labels, 
                vocab_size=self.config.get_text_config().vocab_size
            )
        
        # Handle router logits and aux_loss (if needed)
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
    Efficiently copy the attention layer weights (direct parameter copy, much faster than load_state_dict)
    """
    # Copy parameters directly to avoid the overhead of building a state_dict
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
    
    # Build the parameter dictionaries in one shot
    old_params = dict(old_attn.named_parameters())
    new_params = dict(new_attn.named_parameters())
    
    for old_name, new_name in param_mappings.items():
        if old_name in old_params and new_name in new_params:
            old_param = old_params[old_name]
            new_param = new_params[new_name]
            if old_param.shape == new_param.shape:
                new_param.data.copy_(old_param.data)


class PyramidKVQwen3OmniMoeForConditionalGeneration(Qwen3OmniMoeForConditionalGeneration):
    
    def __init__(self, config):
        # setting H2O parameters to config
        config.window_size = getattr(config, 'window_size', 300)
        config.max_capacity_prompt = getattr(config, 'max_capacity_prompt', 1024)
        # PyramidKV-style fixed allocation parameters
        config.pyramid_beta = getattr(config, 'pyramid_beta', 20)
        if hasattr(config, 'thinker_config'):
            config.thinker_config.window_size = config.window_size
            config.thinker_config.max_capacity_prompt = config.max_capacity_prompt
            config.thinker_config.pyramid_beta = config.pyramid_beta
            if hasattr(config.thinker_config, 'text_config'):
                config.thinker_config.text_config.window_size = config.window_size
                config.thinker_config.text_config.max_capacity_prompt = config.max_capacity_prompt
                config.thinker_config.text_config.pyramid_beta = config.pyramid_beta
        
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
                    # If weights are already initialized, copy them; otherwise they will be loaded automatically at from_pretrained
                    if hasattr(old_attn, 'q_proj') and hasattr(old_attn.q_proj, 'weight') and old_attn.q_proj.weight.numel() > 0:
                        _copy_attention_weights_fast(old_attn, new_attn)
                    if device is not None:
                        new_attn = new_attn.to(device)
                    layer.self_attn = new_attn
            
            # Change the thinker's type to the H2O version (keep the original structure, only replace methods)
            self.thinker.__class__ = D2OQwen3OmniMoeThinkerForConditionalGeneration
    
    def reset_kv_cache_scores(self):
        """Reset the kv_cache state of all attention layers (for a new session)"""
        if hasattr(self.thinker, 'model') and hasattr(self.thinker.model, 'layers'):
            for layer in self.thinker.model.layers:
                if hasattr(layer, 'self_attn') and hasattr(layer.self_attn, 'kv_cache'):
                    pass