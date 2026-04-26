from __future__ import annotations

import contextlib
import csv
import json
import math
import os
import random
import subprocess
import time
import uuid
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoTokenizer

from benchmarks.long_context.common import batch_size_for_length, load_benchmark_config
from benchmarks.long_context.run_synthetic_benchmark import build_examples, summarize_rows
from benchmarks.long_context.synthetic import SyntheticBenchmarkBuilder, SyntheticExample
from hybrid_sparse_transformer.config import DataConfig
from hybrid_sparse_transformer.data import TinyStoriesDataModule


@dataclass
class StageSpec:
    name: str
    block_size: int
    max_steps: int
    warmup_steps: int
    eval_interval: int
    log_interval: int
    save_interval: int
    micro_batch_size: int
    gradient_accumulation_steps: int


STAGES = [
    StageSpec("stage256", 256, 1200, 200, 200, 50, 200, 16, 1),
    StageSpec("stage1024", 1024, 1800, 50, 200, 50, 200, 4, 4),
    StageSpec("stage2048", 2048, 2200, 30, 200, 50, 200, 2, 4),
    StageSpec("stage4096", 4096, 2500, 20, 100, 25, 100, 1, 4),
]

SHORT_STAGES = [
    StageSpec("stage256", 256, 400, 100, 100, 50, 400, 16, 1),
    StageSpec("stage1024", 1024, 700, 30, 50, 25, 700, 8, 2),
    StageSpec("stage2048", 2048, 900, 20, 50, 25, 900, 4, 2),
]


def build_stage_plan(
    *,
    curriculum_profile: str = "c4",
    stop_after_stage: str | None = None,
    pilot_stage: str | None = None,
    pilot_max_steps: int | None = None,
) -> list[StageSpec]:
    if curriculum_profile == "c4":
        base_stages = STAGES
    elif curriculum_profile == "short2048":
        base_stages = SHORT_STAGES
    else:
        raise ValueError(f"Unsupported curriculum profile: {curriculum_profile}")

    stages: list[StageSpec] = []
    for stage in base_stages:
        max_steps = stage.max_steps
        eval_interval = stage.eval_interval
        save_interval = stage.save_interval
        log_interval = stage.log_interval
        if pilot_stage == stage.name and pilot_max_steps is not None and pilot_max_steps > 0:
            max_steps = min(stage.max_steps, pilot_max_steps)
            eval_interval = min(eval_interval, max_steps)
            save_interval = min(save_interval, max_steps)
            log_interval = min(log_interval, max_steps)
        stages.append(
            replace(
                stage,
                max_steps=max_steps,
                eval_interval=eval_interval,
                save_interval=save_interval,
                log_interval=log_interval,
            )
        )
        if stop_after_stage == stage.name:
            break
    return stages


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def autocast_context(device: torch.device, dtype_name: str):
    if device.type != "cuda" or dtype_name == "float32":
        return contextlib.nullcontext()
    dtype = {"float16": torch.float16, "bfloat16": torch.bfloat16}[dtype_name]
    return torch.autocast(device_type="cuda", dtype=dtype)


def build_grad_scaler(device: torch.device, dtype_name: str):
    enabled = device.type == "cuda" and dtype_name == "float16"
    return torch.cuda.amp.GradScaler(enabled=enabled)


def count_parameters(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters())


def get_lr(step: int, *, max_steps: int, warmup_steps: int, learning_rate: float, min_lr: float) -> float:
    warmup_steps = max(1, warmup_steps)
    if step < warmup_steps:
        return learning_rate * (step + 1) / warmup_steps
    decay_ratio = (step - warmup_steps) / max(1, max_steps - warmup_steps)
    decay_ratio = min(max(decay_ratio, 0.0), 1.0)
    cosine = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return min_lr + cosine * (learning_rate - min_lr)


def move_optimizer_state_to_device(optimizer: torch.optim.Optimizer, device: torch.device) -> None:
    for state in optimizer.state.values():
        for key, value in state.items():
            if isinstance(value, torch.Tensor):
                state[key] = value.to(device)


class MetricWriter:
    def __init__(self, output_dir: Path) -> None:
        self.jsonl_path = output_dir / "metrics.jsonl"
        self.csv_path = output_dir / "metrics.csv"
        self.csv_header: Optional[list[str]] = None

    def write(self, metrics: dict[str, object]) -> None:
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
            with open(self.csv_path, "r", encoding="utf-8", newline="") as handle:
                existing_rows = list(csv.DictReader(handle))
            self.csv_header = sorted(set(self.csv_header).union(keys))
            with open(self.csv_path, "w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=self.csv_header)
                writer.writeheader()
                for row in existing_rows:
                    writer.writerow(row)
                writer.writerow(serializable)
            return

        with open(self.csv_path, "a", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=self.csv_header)
            writer.writerow(serializable)


def write_json(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _run_git(repo_root: Path, *args: str) -> str | None:
    try:
        completed = subprocess.run(
            ["git", "-C", str(repo_root), *args],
            capture_output=True,
            text=True,
            check=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    output = completed.stdout.strip()
    return output or None


def collect_official_provenance(
    *,
    repo_root: Path,
    paper_url: str,
    train_entrypoint: str,
    patch_summary: list[str] | None = None,
    extra: dict[str, object] | None = None,
) -> dict[str, object]:
    license_files = sorted(repo_root.glob("LICENSE*"))
    origin = _run_git(repo_root, "remote", "get-url", "origin")
    commit = _run_git(repo_root, "rev-parse", "HEAD")
    payload: dict[str, object] = {
        "repo_root": str(repo_root.resolve()),
        "origin_url": origin,
        "commit_sha": commit,
        "paper_url": paper_url,
        "train_entrypoint": train_entrypoint,
        "license_file": str(license_files[0].resolve()) if license_files else None,
        "local_patch_summary": patch_summary or [],
    }
    if extra:
        payload.update(extra)
    return payload


def append_jsonl(path: Path, row: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def estimate_val_loss_logits(
    *,
    model: nn.Module,
    data_dir: str,
    tokenizer_name: str,
    length: int,
    batch_size: int,
    eval_batches: int,
    device: torch.device,
    dtype_name: str,
    autocast_enabled: bool = True,
) -> dict[str, float]:
    data_cfg = DataConfig(cache_dir=data_dir, tokenizer_name=tokenizer_name, overwrite_cache=False)
    data_module = TinyStoriesDataModule(data_cfg, block_size=length)
    losses: list[float] = []
    start = time.perf_counter()
    model.eval()
    for batch_idx in range(eval_batches):
        x, y = data_module.fixed_batch("val", batch_size, batch_index=batch_idx, device=device, pin_memory=False)
        autocast_dtype = dtype_name if autocast_enabled else "float32"
        with autocast_context(device, autocast_dtype):
            logits = model(x)
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]).float(), y.reshape(-1), reduction="mean")
        losses.append(float(loss.item()))
    model.train()
    elapsed = max(time.perf_counter() - start, 1.0e-6)
    mean_loss = float(np.mean(losses))
    return {
        "val_loss": mean_loss,
        "val_ppl": float(math.exp(min(20.0, mean_loss))),
        "eval_elapsed_sec": elapsed,
        "eval_tokens_per_sec": float((eval_batches * batch_size * length) / elapsed),
    }


def save_training_checkpoint(
    *,
    path: Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler,
    step: int,
    best_val_loss: float | None,
    stage: StageSpec,
    args,
    total_params: int,
    model_config: dict[str, object],
) -> None:
    payload = {
        "step": step,
        "best_val_loss": best_val_loss,
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "scaler_state": scaler.state_dict(),
        "model_config": dict(model_config),
        "tokenizer_name": args.tokenizer_name,
        "stage": asdict(stage),
        "train_args": {
            "dtype": args.dtype,
            "learning_rate": args.learning_rate,
            "min_lr": args.min_lr,
            "weight_decay": args.weight_decay,
            "beta1": args.beta1,
            "beta2": args.beta2,
            "grad_clip": args.grad_clip,
            "eval_batches": args.eval_batches,
            "seed": args.seed,
        },
        "total_params": total_params,
        "active_params": total_params,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f"{path.name}.{uuid.uuid4().hex}.tmp")
    legacy_tmp_path = path.with_name(f"{path.name}.{uuid.uuid4().hex}.legacy.tmp")
    try:
        try:
            torch.save(payload, tmp_path)
        except RuntimeError:
            torch.save(payload, legacy_tmp_path, _use_new_zipfile_serialization=False)
            tmp_path = legacy_tmp_path

        for _ in range(12):
            try:
                os.replace(tmp_path, path)
                break
            except PermissionError:
                time.sleep(0.5)
        else:
            os.replace(tmp_path, path)
    finally:
        for candidate in (tmp_path, legacy_tmp_path):
            try:
                if candidate.exists():
                    candidate.unlink()
            except PermissionError:
                pass


def load_training_checkpoint(
    *,
    checkpoint_path: Path,
    device: torch.device,
    args,
    build_model_from_config: Callable[[dict[str, object], torch.device], nn.Module],
    create_optimizer: Callable[[nn.Module, object], torch.optim.Optimizer],
    model_config_override: dict[str, object] | None = None,
    load_optimizer_state: bool = True,
) -> tuple[nn.Module, torch.optim.Optimizer, object, int, float | None, int]:
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model_config = dict(checkpoint["model_config"])
    if model_config_override is not None:
        model_config.update(model_config_override)
    model = build_model_from_config(model_config, device)
    model.load_state_dict(checkpoint["model_state"])
    optimizer = create_optimizer(model, args)
    if load_optimizer_state:
        optimizer.load_state_dict(checkpoint["optimizer_state"])
        move_optimizer_state_to_device(optimizer, device)
    scaler = build_grad_scaler(device, args.dtype)
    if load_optimizer_state and checkpoint.get("scaler_state"):
        scaler.load_state_dict(checkpoint["scaler_state"])
    total_params = int(checkpoint.get("total_params", count_parameters(model)))
    return (
        model,
        optimizer,
        scaler,
        int(checkpoint.get("step", 0)),
        checkpoint.get("best_val_loss"),
        total_params,
    )


def load_eval_model(
    *,
    checkpoint_path: Path,
    device: torch.device,
    build_model_from_config: Callable[[dict[str, object], torch.device], nn.Module],
) -> nn.Module:
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model = build_model_from_config(dict(checkpoint["model_config"]), device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    return model


def export_inference_checkpoint(*, checkpoint_path: Path, output_path: Path) -> None:
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    payload = {
        "model_config": checkpoint["model_config"],
        "model_state": checkpoint["model_state"],
        "tokenizer_name": checkpoint["tokenizer_name"],
        "source_checkpoint": str(checkpoint_path.resolve()),
        "step": checkpoint["step"],
        "best_val_loss": checkpoint["best_val_loss"],
        "total_params": checkpoint["total_params"],
        "active_params": checkpoint["active_params"],
    }
    torch.save(payload, output_path)


def evaluate_synthetic_batch_logits(
    model: nn.Module,
    device: torch.device,
    dtype_name: str,
    examples: list[SyntheticExample],
    autocast_enabled: bool = True,
) -> list[dict[str, object]]:
    sequences = torch.tensor([example.sequence_ids for example in examples], dtype=torch.long, device=device)
    idx = sequences[:, :-1]
    with torch.inference_mode():
        autocast_dtype = dtype_name if autocast_enabled else "float32"
        with autocast_context(device, autocast_dtype):
            logits = model(idx)
            log_probs = torch.log_softmax(logits, dim=-1)
            predictions = logits.argmax(dim=-1)

    rows: list[dict[str, object]] = []
    for row_idx, example in enumerate(examples):
        answer_length = len(example.answer_token_ids)
        pred_start = example.answer_start - 1
        pred_end = pred_start + answer_length
        target_slice = sequences[row_idx, example.answer_start : example.answer_start + answer_length]
        pred_slice = predictions[row_idx, pred_start:pred_end]
        lp_slice = log_probs[row_idx, pred_start:pred_end]
        token_acc = float((pred_slice == target_slice).float().mean().item())
        exact_match = bool(torch.equal(pred_slice, target_slice))
        answer_nll = float((-lp_slice.gather(-1, target_slice.unsqueeze(-1)).squeeze(-1)).mean().item())
        rows.append(
            {
                "example_id": example.example_id,
                "task_name": example.task_name,
                "context_length": example.context_length,
                "depth": example.depth,
                "answer_length": answer_length,
                "exact_match": exact_match,
                "token_accuracy": token_acc,
                "answer_nll": answer_nll,
                "metadata": example.metadata,
            }
        )
    return rows


def benchmark_checkpoint_logits(
    *,
    checkpoint_path: Path,
    benchmark_config_path: Path,
    compute_config_path: Path,
    output_dir: Path,
    eval_tag: str,
    data_dir: str,
    tokenizer_name: str,
    device: torch.device,
    dtype_name: str,
    build_model_from_config: Callable[[dict[str, object], torch.device], nn.Module],
    evaluate_synthetic_batch: Callable[[nn.Module, torch.device, str, list[SyntheticExample]], list[dict[str, object]]],
    estimate_val_loss: Callable[..., dict[str, float]],
    autocast_enabled: bool = True,
    run_synthetic: bool = True,
) -> None:
    benchmark_cfg = load_benchmark_config(benchmark_config_path, compute_config_path)
    compute_cfg = benchmark_cfg.get("compute", {})
    model = load_eval_model(
        checkpoint_path=checkpoint_path,
        device=device,
        build_model_from_config=build_model_from_config,
    )
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)

    ppl_cfg = benchmark_cfg["ppl_sweep"]
    ppl_batch_mapping = compute_cfg.get("ppl_batch_size_by_length", {})
    ppl_summary = {
        "checkpoint": str(checkpoint_path.resolve()),
        "tokenizer_name": getattr(tokenizer, "name_or_path", tokenizer.__class__.__name__),
        "eval_tag": eval_tag,
        "data_dir": str(Path(data_dir).resolve()),
        "lengths": {},
    }
    for length in [int(item) for item in ppl_cfg["context_lengths"]]:
        batch_size = batch_size_for_length(ppl_batch_mapping, length, default=1)
        ppl_summary["lengths"][str(length)] = estimate_val_loss(
            model=model,
            data_dir=data_dir,
            tokenizer_name=tokenizer_name,
            length=length,
            batch_size=batch_size,
            eval_batches=int(ppl_cfg.get("eval_batches", 20)),
            device=device,
            dtype_name=dtype_name,
            autocast_enabled=autocast_enabled,
        )
    write_json(output_dir / f"ppl_sweep_{eval_tag}.json", ppl_summary)

    if not run_synthetic:
        return

    synthetic_cfg = benchmark_cfg["synthetic"]
    builder = SyntheticBenchmarkBuilder(tokenizer)
    rows_path = output_dir / f"synthetic_{eval_tag}_rows.jsonl"
    if rows_path.exists():
        rows_path.unlink()
    grouped_rows: dict[str, list[dict[str, object]]] = {}
    total_sequence_tokens = 0
    synthetic_batch_mapping = compute_cfg.get("synthetic_batch_size_by_length", {})
    global_start = time.perf_counter()
    benchmark_seed = int(synthetic_cfg.get("seed", 1337))

    for task_cfg in synthetic_cfg["tasks"]:
        task_name = str(task_cfg["name"])
        task_examples = build_examples(builder, task_name, task_cfg, benchmark_seed)
        by_length: dict[int, list[SyntheticExample]] = {}
        for example in task_examples:
            by_length.setdefault(example.context_length, []).append(example)
        for length, examples in sorted(by_length.items()):
            batch_size = batch_size_for_length(synthetic_batch_mapping, length, default=1)
            for start in range(0, len(examples), batch_size):
                batch = examples[start : start + batch_size]
                batch_rows = evaluate_synthetic_batch(
                    model,
                    device,
                    dtype_name,
                    batch,
                    autocast_enabled=autocast_enabled,
                )
                for row in batch_rows:
                    append_jsonl(rows_path, row)
                    grouped_rows.setdefault(row["task_name"], []).append(row)
                    total_sequence_tokens += int(row["context_length"])

    elapsed = max(time.perf_counter() - global_start, 1.0e-6)
    synth_summary: dict[str, object] = {
        "checkpoint": str(checkpoint_path.resolve()),
        "tokenizer_name": getattr(tokenizer, "name_or_path", tokenizer.__class__.__name__),
        "eval_tag": eval_tag,
        "tasks": {},
        "throughput": {
            "sequence_tokens_per_sec": total_sequence_tokens / elapsed,
            "elapsed_sec": elapsed,
        },
    }
    for task_cfg in synthetic_cfg["tasks"]:
        task_name = str(task_cfg["name"])
        rows = grouped_rows.get(task_name, [])
        task_summary: dict[str, object] = {
            "overall": summarize_rows(rows),
            "by_context_length": {},
        }
        lengths = sorted({int(row["context_length"]) for row in rows})
        for length in lengths:
            length_rows = [row for row in rows if int(row["context_length"]) == length]
            task_summary["by_context_length"][str(length)] = summarize_rows(length_rows)
        synth_summary["tasks"][task_name] = task_summary
    write_json(output_dir / f"synthetic_{eval_tag}_summary.json", synth_summary)


def train_stage_logits(
    *,
    stage: StageSpec,
    stage_dir: Path,
    init_checkpoint: Path | None,
    args,
    device: torch.device,
    model_config: dict[str, object],
    build_model_from_config: Callable[[dict[str, object], torch.device], nn.Module],
    create_optimizer: Callable[[nn.Module, object], torch.optim.Optimizer],
    load_optimizer_state: bool = True,
    data_module_factory: Callable[[StageSpec], object] | None = None,
    compute_loss: Callable[[nn.Module, torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]] | None = None,
    autocast_enabled: bool = True,
) -> dict[str, object]:
    stage_dir.mkdir(parents=True, exist_ok=True)
    latest_path = stage_dir / "latest.pt"
    best_path = stage_dir / "best.pt"
    summary_path = stage_dir / "stage_summary.json"

    if summary_path.exists() and not args.force_train:
        return json.loads(summary_path.read_text(encoding="utf-8"))

    writer = MetricWriter(stage_dir)
    if latest_path.exists() and not args.force_train:
        try:
            model, optimizer, scaler, start_step, best_val_loss, total_params = load_training_checkpoint(
                checkpoint_path=latest_path,
                device=device,
                args=args,
                build_model_from_config=build_model_from_config,
                create_optimizer=create_optimizer,
                model_config_override=model_config,
                load_optimizer_state=load_optimizer_state,
            )
            resume_from = latest_path
        except Exception as exc:
            corrupt_path = latest_path.with_name(
                f"{latest_path.stem}.corrupt.{int(time.time())}{latest_path.suffix}"
            )
            try:
                latest_path.replace(corrupt_path)
            except OSError:
                pass
            if best_path.exists():
                model, optimizer, scaler, start_step, best_val_loss, total_params = load_training_checkpoint(
                    checkpoint_path=best_path,
                    device=device,
                    args=args,
                    build_model_from_config=build_model_from_config,
                    create_optimizer=create_optimizer,
                    model_config_override=model_config,
                    load_optimizer_state=load_optimizer_state,
                )
                resume_from = best_path
                print(
                    f"[warn] Failed to load {latest_path.name} ({exc}); resumed from best checkpoint instead.",
                    flush=True,
                )
            elif init_checkpoint is not None:
                model, optimizer, scaler, start_step, best_val_loss, total_params = load_training_checkpoint(
                    checkpoint_path=init_checkpoint,
                    device=device,
                    args=args,
                    build_model_from_config=build_model_from_config,
                    create_optimizer=create_optimizer,
                    model_config_override=model_config,
                    load_optimizer_state=load_optimizer_state,
                )
                resume_from = init_checkpoint
                print(
                    f"[warn] Failed to load {latest_path.name} ({exc}); resumed from previous-stage checkpoint.",
                    flush=True,
                )
            else:
                model = build_model_from_config(model_config, device)
                optimizer = create_optimizer(model, args)
                scaler = build_grad_scaler(device, args.dtype)
                start_step = 0
                best_val_loss = None
                total_params = count_parameters(model)
                resume_from = None
                print(
                    f"[warn] Failed to load {latest_path.name} ({exc}); restarted stage from scratch.",
                    flush=True,
                )
    elif init_checkpoint is not None:
        model, optimizer, scaler, start_step, best_val_loss, total_params = load_training_checkpoint(
            checkpoint_path=init_checkpoint,
            device=device,
            args=args,
            build_model_from_config=build_model_from_config,
            create_optimizer=create_optimizer,
            model_config_override=model_config,
            load_optimizer_state=load_optimizer_state,
        )
        resume_from = init_checkpoint
    else:
        model = build_model_from_config(model_config, device)
        optimizer = create_optimizer(model, args)
        scaler = build_grad_scaler(device, args.dtype)
        start_step = 0
        best_val_loss = None
        total_params = count_parameters(model)
        resume_from = None

    if data_module_factory is None:
        data_cfg = DataConfig(cache_dir=args.data_dir, tokenizer_name=args.tokenizer_name, overwrite_cache=False)
        data_module = TinyStoriesDataModule(data_cfg, block_size=stage.block_size)
    else:
        data_module = data_module_factory(stage)
    model.train()
    stage_start_step = start_step
    stage_start_time = time.perf_counter()
    last_log_time = stage_start_time

    for step in range(start_step + 1, stage.max_steps + 1):
        lr = get_lr(
            step,
            max_steps=stage.max_steps,
            warmup_steps=stage.warmup_steps,
            learning_rate=args.learning_rate,
            min_lr=args.min_lr,
        )
        for param_group in optimizer.param_groups:
            scale = float(param_group.get("lr_scale", param_group.get("my_lr_scale", 1.0)))
            param_group["lr"] = lr * scale

        optimizer.zero_grad(set_to_none=True)
        step_start = time.perf_counter()
        losses: list[float] = []
        for _ in range(stage.gradient_accumulation_steps):
            x, y = data_module.sample_batch("train", stage.micro_batch_size, device=device, pin_memory=True)
            autocast_dtype = args.dtype if autocast_enabled else "float32"
            with autocast_context(device, autocast_dtype):
                if compute_loss is None:
                    logits = model(x)
                    loss = F.cross_entropy(
                        logits.reshape(-1, logits.shape[-1]).float(),
                        y.reshape(-1),
                        reduction="mean",
                    )
                else:
                    loss, logits = compute_loss(model, x, y)
                scaled_loss = loss / stage.gradient_accumulation_steps
            losses.append(float(loss.item()))
            if scaler.is_enabled():
                scaler.scale(scaled_loss).backward()
            else:
                scaled_loss.backward()

        if scaler.is_enabled():
            scaler.unscale_(optimizer)
        grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip).item())
        if scaler.is_enabled():
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()

        elapsed = max(time.perf_counter() - step_start, 1.0e-6)
        tokens_this_step = stage.micro_batch_size * stage.block_size * stage.gradient_accumulation_steps
        peak_vram_mb = torch.cuda.max_memory_allocated(device) / (1024**2) if device.type == "cuda" else 0.0
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

        metrics: dict[str, object] = {
            "step": step,
            "stage": stage.name,
            "block_size": stage.block_size,
            "train_loss": float(np.mean(losses)),
            "lr": lr,
            "grad_norm": grad_norm,
            "tokens_per_sec": float(tokens_this_step / elapsed),
            "elapsed_sec": float(time.perf_counter() - stage_start_time),
            "peak_vram_mb": float(peak_vram_mb),
            "total_params": total_params,
            "active_params": total_params,
            "active_param_ratio": 1.0,
        }

        if step % stage.eval_interval == 0 or step == stage.max_steps:
            eval_metrics = estimate_val_loss_logits(
                model=model,
                data_dir=args.data_dir,
                tokenizer_name=args.tokenizer_name,
                length=stage.block_size,
                batch_size=stage.micro_batch_size,
                eval_batches=args.eval_batches,
                device=device,
                dtype_name=args.dtype,
                autocast_enabled=autocast_enabled,
            )
            metrics.update(eval_metrics)
            if best_val_loss is None or eval_metrics["val_loss"] < best_val_loss:
                best_val_loss = float(eval_metrics["val_loss"])
                save_training_checkpoint(
                    path=best_path,
                    model=model,
                    optimizer=optimizer,
                    scaler=scaler,
                    step=step,
                    best_val_loss=best_val_loss,
                    stage=stage,
                    args=args,
                    total_params=total_params,
                    model_config=model_config,
                )

        writer.write(metrics)
        if step % stage.save_interval == 0 or step == stage.max_steps:
            save_training_checkpoint(
                path=latest_path,
                model=model,
                optimizer=optimizer,
                scaler=scaler,
                step=step,
                best_val_loss=best_val_loss,
                stage=stage,
                args=args,
                total_params=total_params,
                model_config=model_config,
            )

        if step % stage.log_interval == 0 or step == stage.max_steps:
            now = time.perf_counter()
            print(
                f"[{stage.name}] step={step} train_loss={metrics['train_loss']:.4f} "
                f"lr={metrics['lr']:.6g} tok/s={metrics['tokens_per_sec']:.1f} "
                f"delta_t={now - last_log_time:.1f}s",
                flush=True,
            )
            last_log_time = now

    if not best_path.exists():
        latest_path.replace(best_path)
        save_training_checkpoint(
            path=latest_path,
            model=model,
            optimizer=optimizer,
            scaler=scaler,
            step=stage.max_steps,
            best_val_loss=best_val_loss,
            stage=stage,
            args=args,
            total_params=total_params,
            model_config=model_config,
        )

    export_inference_checkpoint(checkpoint_path=best_path, output_path=stage_dir / "best_inference.pt")
    export_inference_checkpoint(checkpoint_path=latest_path, output_path=stage_dir / "latest_inference.pt")

    best_payload = torch.load(best_path, map_location="cpu", weights_only=False)
    summary = {
        "stage_name": stage.name,
        "resume_from": str(resume_from.resolve()) if resume_from is not None else None,
        "start_step": stage_start_step,
        "end_step": stage.max_steps,
        "optimizer_steps_run": stage.max_steps - stage_start_step,
        "block_size": stage.block_size,
        "micro_batch_size": stage.micro_batch_size,
        "gradient_accumulation_steps": stage.gradient_accumulation_steps,
        "effective_tokens_per_optimizer_step": stage.micro_batch_size * stage.block_size * stage.gradient_accumulation_steps,
        "stage_tokens_seen": (stage.max_steps - stage_start_step)
        * stage.micro_batch_size
        * stage.block_size
        * stage.gradient_accumulation_steps,
        "best_step": int(best_payload["step"]),
        "best_val_loss": float(best_payload["best_val_loss"]) if best_payload["best_val_loss"] is not None else None,
        "best_checkpoint": str(best_path.resolve()),
        "latest_checkpoint": str(latest_path.resolve()),
        "best_inference_checkpoint": str((stage_dir / "best_inference.pt").resolve()),
        "latest_inference_checkpoint": str((stage_dir / "latest_inference.pt").resolve()),
        "total_params": int(best_payload["total_params"]),
        "active_params": int(best_payload["active_params"]),
        "completed": True,
    }
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def write_analysis_generic(
    *,
    output_root: Path,
    benchmark_dir: Path,
    stage_summaries: list[dict[str, object]],
    slug: str,
    model_id: str,
    label: str,
    architecture: str,
    official_codebase: str,
    same_dataset: str | None = None,
    tokenizer_note: str = "gpt2 memmap ids",
) -> None:
    analysis_dir = output_root / "analysis" / f"{slug}_matched_budget"
    analysis_dir.mkdir(parents=True, exist_ok=True)
    full_stage_plan = STAGES if any(item["stage_name"] == "stage4096" for item in stage_summaries) else SHORT_STAGES
    cumulative_step_caps = {stage.name: stage.max_steps for stage in full_stage_plan}
    canonical_stage_starts: dict[str, int] = {}
    previous_cap = 0
    for stage in full_stage_plan:
        canonical_stage_starts[stage.name] = previous_cap
        previous_cap = stage.max_steps

    total_train_tokens = 0
    for item in stage_summaries:
        stage_name = str(item["stage_name"])
        stage_start = int(item["start_step"])
        stage_end = int(item["end_step"])
        stage_tokens_seen = int(item["stage_tokens_seen"])
        effective_tokens = int(item["effective_tokens_per_optimizer_step"])
        canonical_start = canonical_stage_starts.get(stage_name, stage_start)
        canonical_end = cumulative_step_caps.get(stage_name, stage_end)

        # When a stage is resumed mid-stage after an interruption, the stage summary only records
        # the tail segment seen in this process. Recover the canonical matched-budget token count
        # for that completed stage. If the stage started earlier than the canonical boundary, keep
        # the actual token count so pilot-mixed overbudget runs are not silently normalized away.
        if stage_end == canonical_end and stage_start > canonical_start:
            total_train_tokens += (canonical_end - canonical_start) * effective_tokens
        else:
            total_train_tokens += stage_tokens_seen
    total_train_tokens = int(total_train_tokens)
    same_curriculum = [int(item["block_size"]) for item in stage_summaries]
    same_cumulative_max_steps = [int(item["end_step"]) for item in stage_summaries]
    matched_tokens_per_step = {
        str(int(item["block_size"])): int(item["effective_tokens_per_optimizer_step"])
        for item in stage_summaries
    }
    fairness_manifest = {
        "architecture": architecture,
        "model_label": label,
        "official_codebase": official_codebase,
        "same_dataset": same_dataset or "allenai/c4 en memmap",
        "same_tokenizer": tokenizer_note,
        "same_curriculum": same_curriculum,
        "same_cumulative_max_steps": same_cumulative_max_steps,
        "matched_tokens_per_step": matched_tokens_per_step,
        "total_train_tokens": total_train_tokens,
        "stage_summaries": stage_summaries,
    }
    write_json(analysis_dir / "fairness_manifest.json", fairness_manifest)

    ppl_2048 = json.loads((benchmark_dir / "ppl_sweep_formal_2048.json").read_text(encoding="utf-8"))
    synth_2048 = None
    ppl_4096 = None
    synth_4096 = None
    synth_2048_path = benchmark_dir / "synthetic_formal_2048_summary.json"
    ppl_4096_path = benchmark_dir / "ppl_sweep_formal_4096.json"
    synth_4096_path = benchmark_dir / "synthetic_formal_4096_summary.json"
    if synth_2048_path.exists():
        synth_2048 = json.loads(synth_2048_path.read_text(encoding="utf-8"))
    if ppl_4096_path.exists():
        ppl_4096 = json.loads(ppl_4096_path.read_text(encoding="utf-8"))
    if synth_4096_path.exists():
        synth_4096 = json.loads(synth_4096_path.read_text(encoding="utf-8"))
    summary_row = {
        "model": model_id,
        "label": label,
        "training_regime": "same_data_same_budget_same_curriculum",
        "total_params": stage_summaries[-1]["total_params"],
        "active_params": stage_summaries[-1]["active_params"],
        "train_tokens_total": total_train_tokens,
        "val_loss_2048": ppl_2048["lengths"]["2048"]["val_loss"],
        "val_ppl_2048": ppl_2048["lengths"]["2048"]["val_ppl"],
        "passkey_2048": synth_2048["tasks"]["passkey"]["overall"]["answer_nll_mean"] if synth_2048 else "",
        "multi_needle_2048": synth_2048["tasks"]["multi_needle"]["overall"]["answer_nll_mean"] if synth_2048 else "",
        "val_loss_4096": ppl_4096["lengths"]["4096"]["val_loss"] if ppl_4096 else "",
        "val_ppl_4096": ppl_4096["lengths"]["4096"]["val_ppl"] if ppl_4096 else "",
        "passkey_4096": synth_4096["tasks"]["passkey"]["overall"]["answer_nll_mean"] if synth_4096 else "",
        "multi_needle_4096": synth_4096["tasks"]["multi_needle"]["overall"]["answer_nll_mean"] if synth_4096 else "",
    }
    with open(analysis_dir / f"{slug}_summary.csv", "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary_row.keys()))
        writer.writeheader()
        writer.writerow(summary_row)
    lines = [
        f"# C4 Matched-Budget External {label} Baseline",
        "",
        "## Fairness constraints",
        "",
        f"- Data: `{fairness_manifest['same_dataset']}`.",
        f"- Tokenizer: `{tokenizer_note}`.",
        f"- Curriculum: `{' -> '.join(str(item) for item in same_curriculum)}`.",
        f"- Cumulative step caps: `{' / '.join(str(item) for item in same_cumulative_max_steps)}`.",
        "- Tokens per optimizer step were matched to the active project recipe for this dataset.",
        f"- Total training tokens consumed by this run: `{total_train_tokens}`.",
        "",
        "## Final metrics",
        "",
        f"- `Val loss @2048`: {summary_row['val_loss_2048']:.4f}",
    ]
    if synth_2048 is not None:
        lines.extend([
            f"- `Passkey NLL @2048`: {float(summary_row['passkey_2048']):.4f}",
            f"- `Multi-needle NLL @2048`: {float(summary_row['multi_needle_2048']):.4f}",
        ])
    if ppl_4096 is not None:
        lines.append(f"- `Val loss @4096`: {float(summary_row['val_loss_4096']):.4f}")
    if synth_4096 is not None:
        lines.extend([
            f"- `Passkey NLL @4096`: {float(summary_row['passkey_4096']):.4f}",
            f"- `Multi-needle NLL @4096`: {float(summary_row['multi_needle_4096']):.4f}",
        ])
    (analysis_dir / f"{slug}_findings.md").write_text("\n".join(lines), encoding="utf-8")
