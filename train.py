from __future__ import annotations

import argparse
import contextlib
import csv
import json
import math
import random
import time
from pathlib import Path
from typing import TYPE_CHECKING, Dict, List, Optional

import numpy as np
import torch
from torch import nn

from hybrid_sparse_transformer.config import ExperimentConfig, load_experiment_config
from hybrid_sparse_transformer.metrics import (
    SpikeMonitor,
    compute_sink_metrics,
    count_active_parameters,
    count_parameters,
    summarize_gate_stats,
)
from hybrid_sparse_transformer.models import GPTLM
from hybrid_sparse_transformer.sparse import (
    apply_masks_,
    attach_masks_,
    build_exact_random_masks,
    collect_prunable_modules,
    summarize_masks,
)
from hybrid_sparse_transformer.utils import load_checkpoint, save_checkpoint, save_mask_metadata

if TYPE_CHECKING:
    from hybrid_sparse_transformer.data import TinyStoriesDataModule


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a hybrid sparse decoder-only Transformer.")
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--compute-config", default="configs/compute/local_24g.yaml")
    parser.add_argument("--experiment-config", default="configs/experiments/hybrid.yaml")
    parser.add_argument("--override", action="append", default=[], help="Override config values with KEY=VALUE.")
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device(device_name: str) -> torch.device:
    if device_name == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")
    return torch.device(device_name)


def get_autocast_context(device: torch.device, dtype_name: str):
    if device.type != "cuda":
        return contextlib.nullcontext()
    dtype_map = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }
    amp_dtype = dtype_map.get(dtype_name, torch.float16)
    if amp_dtype == torch.float32:
        return contextlib.nullcontext()
    return torch.autocast(device_type="cuda", dtype=amp_dtype)


def build_grad_scaler(device: torch.device, dtype_name: str):
    enabled = device.type == "cuda" and dtype_name == "float16"
    return torch.cuda.amp.GradScaler(enabled=enabled)


def build_optimizer(model: nn.Module, config: ExperimentConfig) -> torch.optim.Optimizer:
    decay_params: List[torch.nn.Parameter] = []
    no_decay_params: List[torch.nn.Parameter] = []
    seen = set()

    for name, parameter in model.named_parameters():
        if not parameter.requires_grad or id(parameter) in seen:
            continue
        seen.add(id(parameter))
        if parameter.dim() >= 2 and "bias" not in name and "norm" not in name.lower():
            decay_params.append(parameter)
        else:
            no_decay_params.append(parameter)

    optimizer = torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": config.train.weight_decay},
            {"params": no_decay_params, "weight_decay": 0.0},
        ],
        lr=config.train.learning_rate,
        betas=(config.train.beta1, config.train.beta2),
    )
    return optimizer


def get_lr(step: int, config: ExperimentConfig) -> float:
    warmup_steps = max(1, config.train.warmup_steps)
    if step < warmup_steps:
        return config.train.learning_rate * (step + 1) / warmup_steps
    decay_ratio = (step - warmup_steps) / max(1, config.train.max_steps - warmup_steps)
    decay_ratio = min(max(decay_ratio, 0.0), 1.0)
    cosine = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return config.train.min_lr + cosine * (config.train.learning_rate - config.train.min_lr)


class MetricWriter:
    def __init__(self, output_dir: Path, jsonl_name: str, csv_name: str) -> None:
        self.jsonl_path = output_dir / jsonl_name
        self.csv_path = output_dir / csv_name
        self.csv_header: Optional[List[str]] = None

    def write(self, metrics: Dict[str, object]) -> None:
        serializable = {
            key: (float(value) if isinstance(value, np.generic) else value)
            for key, value in metrics.items()
        }
        with open(self.jsonl_path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(serializable) + "\n")

        keys = list(serializable.keys())
        if self.csv_header is None:
            self.csv_header = keys
            with open(self.csv_path, "w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=self.csv_header)
                writer.writeheader()
                writer.writerow(serializable)
            return

        if any(key not in self.csv_header for key in keys):
            existing_rows = []
            with open(self.csv_path, "r", encoding="utf-8", newline="") as handle:
                reader = csv.DictReader(handle)
                existing_rows.extend(reader)
            self.csv_header = sorted(set(self.csv_header).union(keys))
            with open(self.csv_path, "w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=self.csv_header)
                writer.writeheader()
                for row in existing_rows:
                    writer.writerow(row)
                writer.writerow(serializable)
        else:
            with open(self.csv_path, "a", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=self.csv_header)
                writer.writerow(serializable)


@torch.no_grad()
def estimate_loss(
    model: GPTLM,
    data_module: "TinyStoriesDataModule",
    config: ExperimentConfig,
    device: torch.device,
    return_sink_metrics: bool = False,
) -> Dict[str, float]:
    model.eval()
    losses = []
    sink_metrics = []
    autocast_ctx = get_autocast_context(device, config.train.dtype)
    for batch_idx in range(config.train.eval_batches):
        x, y = data_module.sample_batch(
            "val",
            config.train.micro_batch_size,
            device=device,
            pin_memory=config.train.pin_memory,
        )
        with autocast_ctx:
            _, loss, aux = model(
                x,
                y,
                return_aux_stats=config.gate.enabled,
                return_attn_weights=return_sink_metrics and batch_idx == 0,
            )
        losses.append(float(loss.item()))
        if return_sink_metrics and batch_idx == 0:
            for layer_aux in aux["layers"]:
                if "attn_weights" in layer_aux:
                    sink_metrics.append(compute_sink_metrics(layer_aux["attn_weights"]))
    model.train()

    metrics = {
        "val_loss": float(np.mean(losses)),
        "val_ppl": float(math.exp(min(20.0, np.mean(losses)))),
    }
    if sink_metrics:
        for key in sink_metrics[0].keys():
            metrics[key] = float(np.mean([item[key] for item in sink_metrics]))
    return metrics


def prepare_run_directory(config: ExperimentConfig) -> Path:
    output_dir = Path(config.train.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    with open(output_dir / "config.json", "w", encoding="utf-8") as handle:
        json.dump(config.to_dict(), handle, indent=2)
    return output_dir


def main() -> None:
    args = parse_args()
    from hybrid_sparse_transformer.data import TinyStoriesDataModule

    config = load_experiment_config(
        base_path=args.config,
        compute_path=args.compute_config,
        experiment_path=args.experiment_config,
        overrides=args.override,
    )

    set_seed(config.train.seed)
    device = get_device(config.train.device)
    torch.set_float32_matmul_precision("high")
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    output_dir = prepare_run_directory(config)
    metric_writer = MetricWriter(output_dir, config.logging.jsonl_name, config.logging.csv_name)

    data_module = TinyStoriesDataModule(config.data, block_size=config.model.block_size)
    config.model.vocab_size = max(config.model.vocab_size, int(data_module.meta["vocab_size"]))

    model = GPTLM(config).to(device)
    prunable_modules = collect_prunable_modules(model, config.sparse.targets)
    optimizer = build_optimizer(model, config)
    scaler = build_grad_scaler(device, config.train.dtype)

    mask_summary = {}
    checkpoint_path = output_dir / config.logging.checkpoint_name
    start_step = 0
    best_val_loss = None

    if config.train.resume_from:
        checkpoint = load_checkpoint(
            config.train.resume_from,
            model=model,
            optimizer=optimizer,
            scaler=scaler,
            map_location=device,
        )
        start_step = int(checkpoint.get("step", 0))
        best_val_loss = checkpoint.get("best_val_loss")
        if config.sparse.enabled:
            mask_summary = summarize_masks(prunable_modules)
    elif config.sparse.enabled:
        masks = build_exact_random_masks(prunable_modules, config.sparse)
        attach_masks_(prunable_modules, masks)
        apply_masks_(prunable_modules)
        mask_summary = summarize_masks(prunable_modules)
        save_mask_metadata(output_dir / config.logging.mask_metadata_name, mask_summary)

    if config.train.compile and hasattr(torch, "compile"):
        model = torch.compile(model)

    total_params = count_parameters(model)
    active_params = count_active_parameters(model)
    spike_monitor = SpikeMonitor(window_size=50, z_threshold=3.0)
    tokens_per_step = (
        config.train.micro_batch_size
        * config.train.gradient_accumulation_steps
        * config.model.block_size
    )

    start_time = time.perf_counter()
    optimizer.zero_grad(set_to_none=True)
    for step in range(start_step, config.train.max_steps):
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        lr = get_lr(step, config)
        for param_group in optimizer.param_groups:
            param_group["lr"] = lr

        train_loss = 0.0
        last_aux = {}
        request_aux_stats = config.gate.enabled and not config.train.gradient_checkpointing
        step_start = time.perf_counter()
        for _micro_step in range(config.train.gradient_accumulation_steps):
            x, y = data_module.sample_batch(
                "train",
                config.train.micro_batch_size,
                device=device,
                pin_memory=config.train.pin_memory,
            )
            autocast_ctx = get_autocast_context(device, config.train.dtype)
            with autocast_ctx:
                _, loss, aux = model(
                    x,
                    y,
                    return_aux_stats=request_aux_stats,
                    return_attn_weights=False,
                )
                scaled_loss = loss / config.train.gradient_accumulation_steps

            if scaler.is_enabled():
                scaler.scale(scaled_loss).backward()
            else:
                scaled_loss.backward()
            train_loss += float(loss.item())
            last_aux = aux

        if scaler.is_enabled():
            scaler.unscale_(optimizer)
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), config.train.grad_clip)

        if scaler.is_enabled():
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()

        if config.sparse.enabled:
            apply_masks_(prunable_modules, optimizer=optimizer)

        optimizer.zero_grad(set_to_none=True)
        step_time = time.perf_counter() - step_start
        tokens_per_sec = tokens_per_step / max(step_time, 1.0e-6)

        train_loss /= config.train.gradient_accumulation_steps
        spike_metrics = spike_monitor.update(train_loss)
        log_payload: Dict[str, object] = {
            "step": step + 1,
            "train_loss": train_loss,
            "lr": lr,
            "grad_norm": float(grad_norm.item() if torch.is_tensor(grad_norm) else grad_norm),
            "tokens_per_sec": float(tokens_per_sec),
            "total_params": total_params,
            "active_params": active_params,
            "active_param_ratio": float(active_params / total_params),
            "elapsed_sec": float(time.perf_counter() - start_time),
        }
        log_payload.update(spike_metrics)
        log_payload.update(summarize_gate_stats(last_aux.get("layers", [])))
        if device.type == "cuda":
            log_payload["peak_vram_mb"] = float(torch.cuda.max_memory_allocated(device) / 1024**2)

        if (step + 1) % config.train.eval_interval == 0 or step == 0:
            eval_metrics = estimate_loss(
                model=model,
                data_module=data_module,
                config=config,
                device=device,
                return_sink_metrics=config.gate.enabled,
            )
            log_payload.update(eval_metrics)
            if best_val_loss is None or eval_metrics["val_loss"] < best_val_loss:
                best_val_loss = eval_metrics["val_loss"]
                save_checkpoint(
                    output_dir / "best.pt",
                    model=model,
                    optimizer=optimizer,
                    scaler=scaler,
                    config=config.to_dict(),
                    step=step + 1,
                    best_val_loss=best_val_loss,
                    extra_state={"mask_summary": mask_summary},
                )

        metric_writer.write(log_payload)
        if (step + 1) % config.train.log_interval == 0 or step == 0:
            print(
                f"step={step + 1} train_loss={train_loss:.4f} "
                f"lr={lr:.2e} grad_norm={float(log_payload['grad_norm']):.3f} "
                f"tok/s={tokens_per_sec:.1f}"
            )

        if (step + 1) % config.train.save_interval == 0 or (step + 1) == config.train.max_steps:
            save_checkpoint(
                checkpoint_path,
                model=model,
                optimizer=optimizer,
                scaler=scaler,
                config=config.to_dict(),
                step=step + 1,
                best_val_loss=best_val_loss,
                extra_state={"mask_summary": mask_summary},
            )


if __name__ == "__main__":
    main()
