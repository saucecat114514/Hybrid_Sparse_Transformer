from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch
from torch import nn
from torch.nn import functional as F

from hybrid_sparse_transformer.config import GateConfig, ModelConfig
from hybrid_sparse_transformer.models.gates import HeadwiseG1Gate
from hybrid_sparse_transformer.models.masked_linear import MaskedLinear
from hybrid_sparse_transformer.models.rotary import RotaryEmbedding, apply_rotary_pos_emb


class CausalSelfAttentionWithG1(nn.Module):
    def __init__(self, model_config: ModelConfig, gate_config: GateConfig) -> None:
        super().__init__()
        if model_config.n_embd % model_config.n_head != 0:
            raise ValueError("n_embd must be divisible by n_head")

        self.n_head = model_config.n_head
        self.n_embd = model_config.n_embd
        self.head_dim = model_config.n_embd // model_config.n_head
        self.dropout = model_config.dropout
        self.gate_enabled = gate_config.enabled
        self.max_seq_len = model_config.max_position_embeddings or model_config.block_size
        self.use_rope = model_config.position_encoding == "rope"

        if self.use_rope and self.head_dim % 2 != 0:
            raise ValueError("RoPE requires an even attention head dimension.")

        self.q_proj = nn.Linear(model_config.n_embd, model_config.n_embd, bias=model_config.bias)
        self.k_proj = nn.Linear(model_config.n_embd, model_config.n_embd, bias=model_config.bias)
        self.v_proj = nn.Linear(model_config.n_embd, model_config.n_embd, bias=model_config.bias)
        self.o_proj = MaskedLinear(
            model_config.n_embd,
            model_config.n_embd,
            bias=model_config.bias,
            mask_group="attn_output",
        )

        self.attn_dropout = nn.Dropout(model_config.dropout)
        self.resid_dropout = nn.Dropout(model_config.dropout)
        self.gate = (
            HeadwiseG1Gate(
                num_heads=model_config.n_head,
                head_dim=self.head_dim,
                bias_init=gate_config.bias_init,
                eps=gate_config.eps,
            )
            if gate_config.enabled
            else None
        )
        self.rotary_emb = (
            RotaryEmbedding(
                dim=self.head_dim,
                max_position_embeddings=self.max_seq_len,
                base=model_config.rope_base,
            )
            if self.use_rope
            else None
        )

    def _split_heads(self, tensor: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len, _ = tensor.shape
        return tensor.view(batch_size, seq_len, self.n_head, self.head_dim).transpose(1, 2)

    def _merge_heads(self, tensor: torch.Tensor) -> torch.Tensor:
        batch_size, _, seq_len, _ = tensor.shape
        return tensor.transpose(1, 2).contiguous().view(batch_size, seq_len, self.n_embd)

    def _manual_attention(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        scale = 1.0 / math.sqrt(self.head_dim)
        scores = torch.matmul(query, key.transpose(-2, -1)) * scale
        seq_len = query.size(-2)
        causal_mask = torch.ones(seq_len, seq_len, device=query.device, dtype=torch.bool).tril()
        scores = scores.masked_fill(~causal_mask.view(1, 1, seq_len, seq_len), float("-inf"))
        attn_weights = F.softmax(scores, dim=-1)
        attn_weights = self.attn_dropout(attn_weights)
        attn_output = torch.matmul(attn_weights, value)
        return attn_output, attn_weights

    def forward(
        self,
        hidden_states: torch.Tensor,
        return_aux_stats: bool = False,
        return_attn_weights: bool = False,
    ) -> Tuple[torch.Tensor, Dict[str, object]]:
        query = self._split_heads(self.q_proj(hidden_states))
        key = self._split_heads(self.k_proj(hidden_states))
        value = self._split_heads(self.v_proj(hidden_states))

        if self.rotary_emb is not None:
            cos, sin = self.rotary_emb(query.size(-2), device=query.device, dtype=query.dtype)
            query, key = apply_rotary_pos_emb(query, key, cos, sin)

        aux: Dict[str, object] = {}
        if return_attn_weights or not hasattr(F, "scaled_dot_product_attention"):
            attn_output, attn_weights = self._manual_attention(query, key, value)
            if return_attn_weights:
                aux["attn_weights"] = attn_weights.detach()
        else:
            attn_output = F.scaled_dot_product_attention(
                query,
                key,
                value,
                attn_mask=None,
                dropout_p=self.dropout if self.training else 0.0,
                is_causal=True,
            )

        if self.gate is not None:
            attn_output, gate_stats = self.gate(query, attn_output, return_stats=return_aux_stats)
            if return_aux_stats:
                aux.update(gate_stats)

        attn_output = self._merge_heads(attn_output)
        attn_output = self.o_proj(attn_output)
        attn_output = self.resid_dropout(attn_output)
        return attn_output, aux
