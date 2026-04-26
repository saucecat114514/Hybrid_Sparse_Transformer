from __future__ import annotations

from typing import Dict, Tuple

import torch
from torch import nn

from hybrid_sparse_transformer.config import GateConfig, ModelConfig
from hybrid_sparse_transformer.models.attention import CausalSelfAttentionWithG1
from hybrid_sparse_transformer.models.mlp import MLP


class TransformerBlock(nn.Module):
    def __init__(self, model_config: ModelConfig, gate_config: GateConfig) -> None:
        super().__init__()
        self.ln_1 = nn.LayerNorm(model_config.n_embd, bias=model_config.bias)
        self.attn = CausalSelfAttentionWithG1(model_config, gate_config)
        self.ln_2 = nn.LayerNorm(model_config.n_embd, bias=model_config.bias)
        self.mlp = MLP(model_config)

    def forward(
        self,
        hidden_states: torch.Tensor,
        return_aux_stats: bool = False,
        return_attn_weights: bool = False,
    ) -> Tuple[torch.Tensor, Dict[str, object]]:
        attn_output, attn_aux = self.attn(
            self.ln_1(hidden_states),
            return_aux_stats=return_aux_stats,
            return_attn_weights=return_attn_weights,
        )
        hidden_states = hidden_states + attn_output
        hidden_states = hidden_states + self.mlp(self.ln_2(hidden_states))
        return hidden_states, attn_aux
