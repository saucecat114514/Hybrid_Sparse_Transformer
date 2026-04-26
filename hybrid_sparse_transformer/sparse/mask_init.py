from __future__ import annotations

from collections import OrderedDict
from typing import Dict, Iterable, Mapping, MutableMapping

import torch
from torch import nn

from hybrid_sparse_transformer.config import SparseConfig
from hybrid_sparse_transformer.models.masked_linear import MaskedLinear
from hybrid_sparse_transformer.sparse.allocation import allocate_erk, allocate_uniform


def collect_prunable_modules(model: nn.Module, targets: Iterable[str]) -> "OrderedDict[str, MaskedLinear]":
    target_set = set(targets)
    modules: "OrderedDict[str, MaskedLinear]" = OrderedDict()
    for name, module in model.named_modules():
        if isinstance(module, MaskedLinear) and module.mask_group in target_set:
            modules[name] = module
    return modules


def _exact_random_mask(shape, sparsity: float, generator: torch.Generator) -> torch.Tensor:
    numel = 1
    for dim in shape:
        numel *= dim
    n_keep = int(round((1.0 - sparsity) * numel))
    n_keep = max(0, min(numel, n_keep))

    flat_mask = torch.zeros(numel, dtype=torch.bool)
    if n_keep == numel:
        flat_mask.fill_(True)
    elif n_keep > 0:
        keep_indices = torch.randperm(numel, generator=generator)[:n_keep]
        flat_mask[keep_indices] = True
    return flat_mask.view(*shape)


def build_exact_random_masks(
    modules: Mapping[str, MaskedLinear],
    sparse_config: SparseConfig,
) -> Dict[str, torch.Tensor]:
    shapes = {name: tuple(module.weight.shape) for name, module in modules.items()}
    if sparse_config.method == "uniform":
        allocation = allocate_uniform(
            shapes,
            global_sparsity=sparse_config.global_sparsity,
            min_density=sparse_config.min_density,
            target_overrides=sparse_config.target_overrides,
        )
    elif sparse_config.method == "erk":
        allocation = allocate_erk(
            shapes,
            global_sparsity=sparse_config.global_sparsity,
            min_density=sparse_config.min_density,
            erk_power_scale=sparse_config.erk_power_scale,
            target_overrides=sparse_config.target_overrides,
        )
    else:
        raise ValueError(f"Unsupported sparsity method: {sparse_config.method}")

    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(sparse_config.seed))
    masks = {
        name: _exact_random_mask(module.weight.shape, allocation[name], generator=generator)
        for name, module in modules.items()
    }
    return masks


def attach_masks_(modules: Mapping[str, MaskedLinear], masks: Mapping[str, torch.Tensor]) -> None:
    for name, module in modules.items():
        module.set_mask(masks[name])


@torch.no_grad()
def zero_masked_optimizer_state_(module: MaskedLinear, optimizer: torch.optim.Optimizer) -> None:
    state = optimizer.state.get(module.weight)
    if not state:
        return
    mask = module.weight_mask.to(dtype=module.weight.dtype, device=module.weight.device)
    for value in state.values():
        if torch.is_tensor(value) and value.shape == module.weight.shape:
            value.mul_(mask)


@torch.no_grad()
def apply_masks_(modules: Mapping[str, MaskedLinear], optimizer: torch.optim.Optimizer | None = None) -> None:
    for module in modules.values():
        module.apply_mask_()
        if optimizer is not None:
            zero_masked_optimizer_state_(module, optimizer)


def summarize_masks(modules: Mapping[str, MaskedLinear]) -> Dict[str, object]:
    items = {}
    total_active = 0
    total_params = 0
    for name, module in modules.items():
        active = int(module.weight_mask.sum().item())
        total = module.weight_mask.numel()
        items[name] = {
            "shape": list(module.weight.shape),
            "mask_group": module.mask_group,
            "active_params": active,
            "total_params": total,
            "density": active / total if total > 0 else 0.0,
        }
        total_active += active
        total_params += total
    return {
        "modules": items,
        "total_active_params": total_active,
        "total_prunable_params": total_params,
        "global_density": total_active / total_params if total_params > 0 else 0.0,
    }
