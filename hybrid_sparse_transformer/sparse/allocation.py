from __future__ import annotations

from typing import Dict, Mapping, Tuple

import numpy as np


def allocate_uniform(
    shapes: Mapping[str, Tuple[int, ...]],
    global_sparsity: float,
    min_density: float = 0.0,
    target_overrides: Mapping[str, float] | None = None,
) -> Dict[str, float]:
    overrides = dict(target_overrides or {})
    max_sparsity = 1.0 - min_density
    allocation: Dict[str, float] = {}
    for name in shapes:
        sparsity = overrides.get(name, global_sparsity)
        allocation[name] = min(max(sparsity, 0.0), max_sparsity)
    return allocation


def allocate_erk(
    shapes: Mapping[str, Tuple[int, ...]],
    global_sparsity: float,
    min_density: float = 0.0,
    erk_power_scale: float = 1.0,
    target_overrides: Mapping[str, float] | None = None,
) -> Dict[str, float]:
    if not shapes:
        return {}
    if not 0.0 <= global_sparsity < 1.0:
        raise ValueError("global_sparsity must be in [0, 1)")

    overrides = dict(target_overrides or {})
    dense_layers = set()
    max_sparsity = 1.0 - min_density

    def n_zeros(numel: int, sparsity: float) -> int:
        return int(np.floor(numel * sparsity))

    raw_probabilities: Dict[str, float] = {}
    eps = 0.0
    while True:
        divisor = 0.0
        rhs = 0.0
        raw_probabilities.clear()
        for name, shape in shapes.items():
            numel = int(np.prod(shape))
            if name in overrides:
                rhs += numel - n_zeros(numel, overrides[name])
                continue
            if name in dense_layers:
                rhs += numel
                continue
            rhs += numel - n_zeros(numel, global_sparsity)
            raw_prob = (np.sum(shape) / np.prod(shape)) ** erk_power_scale
            raw_probabilities[name] = raw_prob
            divisor += raw_prob * numel

        if divisor == 0.0:
            break
        eps = rhs / divisor
        max_prob = max(raw_probabilities.values(), default=0.0)
        if eps * max_prob <= 1.0:
            break
        for name, raw_prob in raw_probabilities.items():
            if raw_prob == max_prob:
                dense_layers.add(name)

    allocation: Dict[str, float] = {}
    for name, shape in shapes.items():
        if name in overrides:
            sparsity = overrides[name]
        elif name in dense_layers:
            sparsity = 0.0
        else:
            density = eps * raw_probabilities[name]
            sparsity = 1.0 - density
        allocation[name] = min(max(sparsity, 0.0), max_sparsity)
    return allocation
