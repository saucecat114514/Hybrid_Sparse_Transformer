from __future__ import annotations

from typing import Dict, Tuple

import torch
from torch import nn


class HeadwiseG1Gate(nn.Module):
    """Applies a query-dependent scalar gate to each attention head output."""

    def __init__(self, num_heads: int, head_dim: int, bias_init: float = 2.0, eps: float = 1.0e-6) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.eps = eps

        self.gate_vector = nn.Parameter(torch.empty(num_heads, head_dim))
        self.gate_bias = nn.Parameter(torch.full((num_heads,), float(bias_init)))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.normal_(self.gate_vector, mean=0.0, std=0.02)

    def _rms_normalize(self, query_states: torch.Tensor) -> torch.Tensor:
        rms = torch.rsqrt(query_states.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return query_states * rms

    def forward(
        self,
        query_states: torch.Tensor,
        attn_output: torch.Tensor,
        return_stats: bool = True,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        normalized_query = self._rms_normalize(query_states)
        logits = torch.einsum("bhtd,hd->bht", normalized_query, self.gate_vector) + self.gate_bias.view(1, -1, 1)
        gates = torch.sigmoid(logits).unsqueeze(-1)
        gated_output = attn_output * gates

        stats: Dict[str, float] = {}
        if return_stats:
            detached = gates.detach()
            stats = {
                "gate_mean": float(detached.mean().item()),
                "gate_std": float(detached.std(unbiased=False).item()),
                "gate_min": float(detached.min().item()),
                "gate_max": float(detached.max().item()),
                "gate_closed_frac": float((detached < 0.1).float().mean().item()),
                "gate_lt_0p70_frac": float((detached < 0.70).float().mean().item()),
                "gate_lt_0p80_frac": float((detached < 0.80).float().mean().item()),
                "gate_var": float(detached.var(unbiased=False).item()),
                "gate_per_head_mean": detached.mean(dim=(0, 2, 3)).cpu().tolist(),
            }
        return gated_output, stats
