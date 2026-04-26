from __future__ import annotations

import torch
from torch import nn

from hybrid_sparse_transformer.config import ModelConfig
from hybrid_sparse_transformer.models.masked_linear import MaskedLinear


class MLP(nn.Module):
    def __init__(self, model_config: ModelConfig) -> None:
        super().__init__()
        hidden_dim = int(model_config.n_embd * model_config.mlp_ratio)
        self.fc_in = MaskedLinear(
            model_config.n_embd,
            hidden_dim,
            bias=model_config.bias,
            mask_group="mlp",
        )
        self.fc_out = MaskedLinear(
            hidden_dim,
            model_config.n_embd,
            bias=model_config.bias,
            mask_group="mlp",
        )
        self.activation = nn.GELU()
        self.dropout = nn.Dropout(model_config.dropout)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        hidden_states = self.fc_in(hidden_states)
        hidden_states = self.activation(hidden_states)
        hidden_states = self.fc_out(hidden_states)
        hidden_states = self.dropout(hidden_states)
        return hidden_states
