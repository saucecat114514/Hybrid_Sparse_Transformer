from __future__ import annotations

from collections import deque
from typing import Deque, Dict, Iterable, List, Mapping, Sequence

import numpy as np
import torch
from torch import nn

from hybrid_sparse_transformer.models.gates import HeadwiseG1Gate
from hybrid_sparse_transformer.models.masked_linear import MaskedLinear


def count_parameters(model: torch.nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters())


def parameter_audit(model: torch.nn.Module) -> Dict[str, object]:
    """Return a reproducible parameter breakdown used by the paper audit tables.

    The counted "active parameter" budget intentionally excludes embeddings, LM head,
    norm affine parameters, and generic bias terms. For sparse layers, the active count
    follows the fixed binary mask that participates in computation.
    """
    breakdown = {
        "included_dense_weights": 0,
        "included_sparse_weights_total": 0,
        "included_sparse_weights_active": 0,
        "included_gate_vectors": 0,
        "excluded_embeddings": 0,
        "excluded_lm_head": 0,
        "excluded_norm": 0,
        "excluded_bias": 0,
        "excluded_other": 0,
    }
    seen = set()
    for module_name, module in model.named_modules():
        for param_name, parameter in module.named_parameters(recurse=False):
            if id(parameter) in seen:
                continue
            seen.add(id(parameter))
            full_name = f"{module_name}.{param_name}" if module_name else param_name

            if isinstance(module, nn.Embedding):
                breakdown["excluded_embeddings"] += parameter.numel()
                continue
            if full_name.startswith("lm_head."):
                breakdown["excluded_lm_head"] += parameter.numel()
                continue
            if isinstance(module, nn.LayerNorm):
                breakdown["excluded_norm"] += parameter.numel()
                continue
            if param_name == "bias":
                breakdown["excluded_bias"] += parameter.numel()
                continue
            if isinstance(module, HeadwiseG1Gate) and param_name == "gate_vector":
                breakdown["included_gate_vectors"] += parameter.numel()
                continue
            if isinstance(module, MaskedLinear) and param_name == "weight":
                breakdown["included_sparse_weights_total"] += parameter.numel()
                breakdown["included_sparse_weights_active"] += int(module.weight_mask.sum().item())
                continue
            if isinstance(module, nn.Linear) and param_name == "weight":
                breakdown["included_dense_weights"] += parameter.numel()
                continue

            breakdown["excluded_other"] += parameter.numel()

    active_params = (
        breakdown["included_dense_weights"]
        + breakdown["included_sparse_weights_active"]
        + breakdown["included_gate_vectors"]
    )
    counted_total_params = (
        breakdown["included_dense_weights"]
        + breakdown["included_sparse_weights_total"]
        + breakdown["included_gate_vectors"]
    )
    excluded_total = (
        breakdown["excluded_embeddings"]
        + breakdown["excluded_lm_head"]
        + breakdown["excluded_norm"]
        + breakdown["excluded_bias"]
        + breakdown["excluded_other"]
    )
    return {
        "total_params": count_parameters(model),
        "counted_total_params": counted_total_params,
        "active_params": active_params,
        "excluded_params": excluded_total,
        "breakdown": breakdown,
    }


def count_active_parameters(model: torch.nn.Module) -> int:
    return int(parameter_audit(model)["active_params"])


def summarize_gate_stats(layer_stats: Sequence[Mapping[str, object]]) -> Dict[str, float]:
    gate_entries = [layer for layer in layer_stats if "gate_mean" in layer]
    if not gate_entries:
        return {}
    summary = {}
    for key in ["gate_mean", "gate_std", "gate_min", "gate_max", "gate_closed_frac"]:
        summary[key] = float(np.mean([float(layer[key]) for layer in gate_entries]))
    return summary


def compute_sink_metrics(attn_weights: torch.Tensor, sink_index: int = 0) -> Dict[str, float]:
    if attn_weights.numel() == 0:
        return {}
    sink_mass = attn_weights[..., sink_index].mean().item()
    max_mass = attn_weights.max(dim=-1).values.mean().item()
    entropy = (-attn_weights.clamp_min(1.0e-9) * attn_weights.clamp_min(1.0e-9).log()).sum(dim=-1).mean().item()
    return {
        "sink_mass": float(sink_mass),
        "attn_max_mass": float(max_mass),
        "attn_entropy": float(entropy),
    }


def compute_spike_metrics(losses: Sequence[float], window_size: int = 50, z_threshold: float = 3.0) -> Dict[str, float]:
    if len(losses) < 2:
        return {"spike_count": 0.0, "spike_rate": 0.0}
    spike_count = 0
    for idx in range(1, len(losses)):
        start = max(0, idx - window_size)
        window = losses[start:idx]
        if len(window) < 5:
            continue
        mean = float(np.mean(window))
        std = float(np.std(window))
        if std > 0 and losses[idx] > mean + z_threshold * std:
            spike_count += 1
    return {
        "spike_count": float(spike_count),
        "spike_rate": float(spike_count / max(1, len(losses) - 1)),
    }


class SpikeMonitor:
    def __init__(self, window_size: int = 50, z_threshold: float = 3.0) -> None:
        self.window_size = window_size
        self.z_threshold = z_threshold
        self.recent_losses: Deque[float] = deque(maxlen=window_size)
        self.total_steps = 0
        self.spike_count = 0

    def update(self, loss_value: float) -> Dict[str, float]:
        metrics = {
            "spike_z": 0.0,
            "spike_flag": 0.0,
            "spike_count": float(self.spike_count),
            "spike_rate": float(self.spike_count / max(1, self.total_steps)),
        }
        if len(self.recent_losses) >= 5:
            mean = float(np.mean(self.recent_losses))
            std = float(np.std(self.recent_losses))
            if std > 0:
                z_value = (loss_value - mean) / std
                metrics["spike_z"] = float(z_value)
                if z_value > self.z_threshold:
                    self.spike_count += 1
                    metrics["spike_flag"] = 1.0
        self.recent_losses.append(float(loss_value))
        self.total_steps += 1
        metrics["spike_count"] = float(self.spike_count)
        metrics["spike_rate"] = float(self.spike_count / max(1, self.total_steps))
        return metrics
