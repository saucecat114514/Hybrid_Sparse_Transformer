from __future__ import annotations

from typing import Optional

import torch
from torch import nn
from torch.nn import functional as F


class MaskedLinear(nn.Module):
    """Linear layer with a fixed binary mask over the weight matrix."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        mask_group: str = "mlp",
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.mask_group = mask_group

        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        if bias:
            self.bias = nn.Parameter(torch.empty(out_features))
        else:
            self.register_parameter("bias", None)

        self.register_buffer("weight_mask", torch.ones(out_features, in_features, dtype=torch.bool))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.kaiming_uniform_(self.weight, a=5 ** 0.5)
        if self.bias is not None:
            fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.weight)
            bound = 1 / fan_in ** 0.5 if fan_in > 0 else 0.0
            nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        masked_weight = self.weight * self.weight_mask.to(dtype=self.weight.dtype)
        return F.linear(inputs, masked_weight, self.bias)

    def set_mask(self, mask: torch.Tensor) -> None:
        if mask.shape != self.weight.shape:
            raise ValueError(f"Mask shape {mask.shape} does not match weight shape {self.weight.shape}")
        self.weight_mask.copy_(mask.to(device=self.weight_mask.device, dtype=torch.bool))

    @torch.no_grad()
    def apply_mask_(self) -> None:
        self.weight.mul_(self.weight_mask.to(dtype=self.weight.dtype))

    def mask_density(self) -> float:
        return float(self.weight_mask.float().mean().item())

    def active_params(self) -> int:
        return int(self.weight_mask.sum().item())

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"bias={self.bias is not None}, mask_group={self.mask_group!r}"
        )
