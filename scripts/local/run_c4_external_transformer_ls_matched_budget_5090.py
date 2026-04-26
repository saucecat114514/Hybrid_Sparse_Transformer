from __future__ import annotations

import argparse
import contextlib
import csv
import importlib.util
import io
import json
import math
import random
import sys
import time
import types
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

REPO_ROOT = Path(__file__).resolve().parents[2]
TLS_MODEL_LIB = Path("E:/paper_compare_repros/05_transformer_ls/repo/autoregressive/model_lib")
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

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
from scripts.local.external_causal_lm_utils import build_stage_plan, write_analysis_generic as write_analysis_shared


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

_TRANSFORMER_LS_MODEL = None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a matched-budget Transformer-LS baseline on C4 with the same curriculum as the paper."
    )
    parser.add_argument("--output-root", default="E:/Network_Sparsity/external_retrain_transformer_ls_20260410")
    parser.add_argument("--data-dir", default="E:/Network_Sparsity/data/c4_en_100m")
    parser.add_argument("--tokenizer-name", default="gpt2")
    parser.add_argument("--dtype", default="bfloat16", choices=["float16", "bfloat16", "float32"])
    parser.add_argument("--learning-rate", type=float, default=2.5e-4)
    parser.add_argument("--min-lr", type=float, default=2.5e-5)
    parser.add_argument("--weight-decay", type=float, default=1.0e-2)
    parser.add_argument("--beta1", type=float, default=0.9)
    parser.add_argument("--beta2", type=float, default=0.95)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--eval-batches", type=int, default=10)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--curriculum-profile", default="c4", choices=["c4", "short2048"])
    parser.add_argument("--dataset-label", default=None)
    parser.add_argument("--stop-after-stage", choices=[stage.name for stage in build_stage_plan(curriculum_profile="c4")], default=None)
    parser.add_argument("--stage256-pilot-steps", type=int, default=0)
    parser.add_argument("--force-train", action="store_true")
    parser.add_argument("--force-eval", action="store_true")
    return parser.parse_args()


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


def get_transformer_ls_model_class():
    global _TRANSFORMER_LS_MODEL
    if _TRANSFORMER_LS_MODEL is not None:
        return _TRANSFORMER_LS_MODEL

    class FairseqLayerNorm(torch.nn.LayerNorm):
        def __init__(self, normalized_shape, eps=1e-5, elementwise_affine=True, export=False):
            super().__init__(normalized_shape, eps=eps, elementwise_affine=elementwise_affine)

    fairseq = types.ModuleType("fairseq")
    modules = types.ModuleType("fairseq.modules")
    layer_norm_mod = types.ModuleType("fairseq.modules.layer_norm")
    gelu_mod = types.ModuleType("fairseq.modules.gelu")
    layer_norm_mod.LayerNorm = FairseqLayerNorm
    gelu_mod.gelu = torch.nn.functional.gelu
    modules.layer_norm = layer_norm_mod
    modules.gelu = gelu_mod
    fairseq.modules = modules
    sys.modules["fairseq"] = fairseq
    sys.modules["fairseq.modules"] = modules
    sys.modules["fairseq.modules.layer_norm"] = layer_norm_mod
    sys.modules["fairseq.modules.gelu"] = gelu_mod

    pkg = types.ModuleType("tls_model_lib")
    pkg.__path__ = [str(TLS_MODEL_LIB)]
    sys.modules["tls_model_lib"] = pkg
    for name in ["layer", "model"]:
        module_name = f"tls_model_lib.{name}"
        if module_name in sys.modules:
            continue
        spec = importlib.util.spec_from_file_location(module_name, TLS_MODEL_LIB / f"{name}.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = module
        assert spec.loader is not None
        spec.loader.exec_module(module)

    from tls_model_lib.model import TransformerLSModel

    _TRANSFORMER_LS_MODEL = TransformerLSModel
    return TransformerLSModel


def build_model_config(vocab_size: int, block_size: int) -> dict[str, object]:
    return {
        "vocab_size": vocab_size,
        "d_model": 512,
        "d_inner": 2048,
        "n_head": 8,
        "n_layer": 8,
        "mem_len": block_size,
        "emb_dropout": 0.0,
        "chunk_rank": 1,
        "chunk_size": 16,
        "window_len": min(512, block_size),
        "dropout": 0.0,
        "use_bias": False,
        "pre_ln": True,
        "use_gelu": True,
        "grad_chk": False,
        "clamp_len": -1,
    }


class TransformerLSCausalLM(nn.Module):
    def __init__(self, config_dict: dict[str, object]) -> None:
        super().__init__()
        self.config_dict = dict(config_dict)
        transformer_ls_model = get_transformer_ls_model_class()
        with contextlib.redirect_stdout(io.StringIO()):
            self.model = transformer_ls_model(**self.config_dict)

    def init_cache(self, batch_size: int, device: torch.device, dtype: torch.dtype | None = None) -> list[torch.Tensor]:
        d_model = int(self.config_dict["d_model"])
        mem_len = int(self.config_dict["mem_len"])
        if dtype is None:
            dtype = self.model.in_emb.weight.dtype
        return [torch.zeros(batch_size, mem_len, d_model, device=device, dtype=dtype) for _ in self.model.layers]

    def forward(self, input_ids: torch.Tensor, h_cache: list[torch.Tensor]):
        return self.model(input_ids, h_cache)


def build_model(vocab_size: int, block_size: int, device: torch.device) -> TransformerLSCausalLM:
    return TransformerLSCausalLM(build_model_config(vocab_size, block_size)).to(device)


def segment_length_for(total_length: int) -> int:
    return min(512, total_length)


def training_step_loss(
    *,
    model: TransformerLSCausalLM,
    x: torch.Tensor,
    y: torch.Tensor,
    device: torch.device,
    dtype_name: str,
) -> torch.Tensor:
    segment_len = segment_length_for(x.size(1))
    num_segments = max(1, math.ceil(x.size(1) / segment_len))
    h_cache = model.init_cache(x.size(0), device)
    total_loss = None
    for start in range(0, x.size(1), segment_len):
        x_seg = x[:, start : start + segment_len]
        y_seg = y[:, start : start + segment_len]
        with autocast_context(device, dtype_name):
            log_probs, h_cache, _ = model(x_seg, h_cache)
            loss = F.nll_loss(log_probs.reshape(-1, log_probs.shape[-1]).float(), y_seg.reshape(-1), reduction="mean")
        h_cache = [cache.detach() for cache in h_cache]
        loss = loss / num_segments
        total_loss = loss if total_loss is None else (total_loss + loss)
    assert total_loss is not None
    return total_loss


@torch.inference_mode()
def estimate_val_loss(
    *,
    model: TransformerLSCausalLM,
    data_dir: str,
    tokenizer_name: str,
    length: int,
    batch_size: int,
    eval_batches: int,
    device: torch.device,
    dtype_name: str,
) -> dict[str, float]:
    data_cfg = DataConfig(cache_dir=data_dir, tokenizer_name=tokenizer_name, overwrite_cache=False)
    data_module = TinyStoriesDataModule(data_cfg, block_size=length)
    losses: list[float] = []
    start = time.perf_counter()
    model.eval()
    for batch_idx in range(eval_batches):
        x, y = data_module.fixed_batch("val", batch_size, batch_index=batch_idx, device=device, pin_memory=False)
        h_cache = model.init_cache(batch_size, device)
        segment_len = segment_length_for(length)
        token_count = 0
        nll_sum = 0.0
        for start_idx in range(0, length, segment_len):
            x_seg = x[:, start_idx : start_idx + segment_len]
            y_seg = y[:, start_idx : start_idx + segment_len]
            with autocast_context(device, dtype_name):
                log_probs, h_cache, _ = model(x_seg, h_cache)
                nll = F.nll_loss(
                    log_probs.reshape(-1, log_probs.shape[-1]).float(),
                    y_seg.reshape(-1),
                    reduction="sum",
                )
            h_cache = [cache.detach() for cache in h_cache]
            nll_sum += float(nll.item())
            token_count += int(y_seg.numel())
        losses.append(nll_sum / max(token_count, 1))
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
    model: TransformerLSCausalLM,
    optimizer: torch.optim.Optimizer,
    scaler,
    step: int,
    best_val_loss: float | None,
    stage: StageSpec,
    args: argparse.Namespace,
    total_params: int,
) -> None:
    payload = {
        "step": step,
        "best_val_loss": best_val_loss,
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "scaler_state": scaler.state_dict(),
        "model_config": dict(model.config_dict),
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
    torch.save(payload, path)


def load_training_checkpoint(
    *,
    checkpoint_path: Path,
    device: torch.device,
    args: argparse.Namespace,
) -> tuple[TransformerLSCausalLM, torch.optim.Optimizer, object, int, float | None, int]:
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model = TransformerLSCausalLM(checkpoint["model_config"]).to(device)
    model.load_state_dict(checkpoint["model_state"])
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        betas=(args.beta1, args.beta2),
        weight_decay=args.weight_decay,
    )
    optimizer.load_state_dict(checkpoint["optimizer_state"])
    move_optimizer_state_to_device(optimizer, device)
    scaler = build_grad_scaler(device, args.dtype)
    if checkpoint.get("scaler_state"):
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


def load_eval_model(*, checkpoint_path: Path, device: torch.device) -> TransformerLSCausalLM:
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model = TransformerLSCausalLM(checkpoint["model_config"]).to(device)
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


def scan_logits_for_examples(
    *,
    model: TransformerLSCausalLM,
    sequences: torch.Tensor,
    device: torch.device,
    dtype_name: str,
) -> torch.Tensor:
    idx = sequences[:, :-1]
    total_length = idx.size(1)
    h_cache = model.init_cache(idx.size(0), device)
    segment_len = segment_length_for(total_length)
    chunks: list[torch.Tensor] = []
    for start in range(0, total_length, segment_len):
        idx_seg = idx[:, start : start + segment_len]
        with torch.inference_mode():
            with autocast_context(device, dtype_name):
                log_probs, h_cache, _ = model(idx_seg, h_cache)
        h_cache = [cache.detach() for cache in h_cache]
        chunks.append(log_probs)
    return torch.cat(chunks, dim=1)


def evaluate_synthetic_batch(
    model: TransformerLSCausalLM,
    device: torch.device,
    dtype_name: str,
    examples: list[SyntheticExample],
) -> list[dict[str, object]]:
    sequences = torch.tensor([example.sequence_ids for example in examples], dtype=torch.long, device=device)
    log_probs = scan_logits_for_examples(model=model, sequences=sequences, device=device, dtype_name=dtype_name)
    predictions = log_probs.argmax(dim=-1)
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


def write_json(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def append_jsonl(path: Path, row: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def benchmark_checkpoint(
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
) -> None:
    benchmark_cfg = load_benchmark_config(benchmark_config_path, compute_config_path)
    compute_cfg = benchmark_cfg.get("compute", {})
    model = load_eval_model(checkpoint_path=checkpoint_path, device=device)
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
        )
    write_json(output_dir / f"ppl_sweep_{eval_tag}.json", ppl_summary)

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
                batch_rows = evaluate_synthetic_batch(model, device, dtype_name, batch)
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
        task_summary: dict[str, object] = {"overall": summarize_rows(rows), "by_context_length": {}}
        lengths = sorted({int(row["context_length"]) for row in rows})
        for length in lengths:
            length_rows = [row for row in rows if int(row["context_length"]) == length]
            task_summary["by_context_length"][str(length)] = summarize_rows(length_rows)
        synth_summary["tasks"][task_name] = task_summary
    write_json(output_dir / f"synthetic_{eval_tag}_summary.json", synth_summary)


def train_stage(
    *,
    stage: StageSpec,
    stage_dir: Path,
    init_checkpoint: Path | None,
    args: argparse.Namespace,
    device: torch.device,
    vocab_size: int,
) -> dict[str, object]:
    stage_dir.mkdir(parents=True, exist_ok=True)
    latest_path = stage_dir / "latest.pt"
    best_path = stage_dir / "best.pt"
    summary_path = stage_dir / "stage_summary.json"

    if summary_path.exists() and not args.force_train:
        return json.loads(summary_path.read_text(encoding="utf-8"))

    writer = MetricWriter(stage_dir)
    if latest_path.exists() and not args.force_train:
        model, optimizer, scaler, start_step, best_val_loss, total_params = load_training_checkpoint(
            checkpoint_path=latest_path, device=device, args=args
        )
        resume_from = latest_path
    elif init_checkpoint is not None:
        model, optimizer, scaler, start_step, best_val_loss, total_params = load_training_checkpoint(
            checkpoint_path=init_checkpoint, device=device, args=args
        )
        resume_from = init_checkpoint
    else:
        model = build_model(vocab_size, stage.block_size, device)
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=args.learning_rate,
            betas=(args.beta1, args.beta2),
            weight_decay=args.weight_decay,
        )
        scaler = build_grad_scaler(device, args.dtype)
        start_step = 0
        best_val_loss = None
        total_params = count_parameters(model)
        resume_from = None

    data_cfg = DataConfig(cache_dir=args.data_dir, tokenizer_name=args.tokenizer_name, overwrite_cache=False)
    data_module = TinyStoriesDataModule(data_cfg, block_size=stage.block_size)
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
            param_group["lr"] = lr

        optimizer.zero_grad(set_to_none=True)
        step_start = time.perf_counter()
        losses: list[float] = []
        for _ in range(stage.gradient_accumulation_steps):
            x, y = data_module.sample_batch("train", stage.micro_batch_size, device=device, pin_memory=True)
            loss = training_step_loss(model=model, x=x, y=y, device=device, dtype_name=args.dtype)
            losses.append(float(loss.item() * stage.gradient_accumulation_steps))
            scaled_loss = loss / stage.gradient_accumulation_steps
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
            eval_metrics = estimate_val_loss(
                model=model,
                data_dir=args.data_dir,
                tokenizer_name=args.tokenizer_name,
                length=stage.block_size,
                batch_size=stage.micro_batch_size,
                eval_batches=args.eval_batches,
                device=device,
                dtype_name=args.dtype,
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


def write_analysis(*, output_root: Path, benchmark_dir: Path, stage_summaries: list[dict[str, object]]) -> None:
    analysis_dir = output_root / "analysis" / "transformer_ls_512x8_matched_budget"
    analysis_dir.mkdir(parents=True, exist_ok=True)
    total_train_tokens = int(sum(int(item["stage_tokens_seen"]) for item in stage_summaries))
    fairness_manifest = {
        "architecture": "Transformer-LS",
        "model_label": "Transformer-LS 512x8",
        "official_codebase": "NVIDIA/transformer-ls",
        "same_dataset": "allenai/c4 en memmap",
        "same_tokenizer": "gpt2 memmap ids",
        "same_curriculum": [256, 1024, 2048, 4096],
        "same_cumulative_max_steps": [1200, 1800, 2200, 2500],
        "matched_tokens_per_step": {"256": 4096, "1024": 16384, "2048": 16384, "4096": 16384},
        "total_train_tokens": total_train_tokens,
        "stage_summaries": stage_summaries,
    }
    write_json(analysis_dir / "fairness_manifest.json", fairness_manifest)

    ppl_2048 = json.loads((benchmark_dir / "ppl_sweep_formal_2048.json").read_text(encoding="utf-8"))
    synth_2048 = json.loads((benchmark_dir / "synthetic_formal_2048_summary.json").read_text(encoding="utf-8"))
    ppl_4096 = json.loads((benchmark_dir / "ppl_sweep_formal_4096.json").read_text(encoding="utf-8"))
    synth_4096 = json.loads((benchmark_dir / "synthetic_formal_4096_summary.json").read_text(encoding="utf-8"))
    summary_row = {
        "model": "transformer_ls_512x8_matched_budget",
        "label": "Transformer-LS 512x8",
        "training_regime": "same_data_same_budget_same_curriculum",
        "total_params": stage_summaries[-1]["total_params"],
        "active_params": stage_summaries[-1]["active_params"],
        "train_tokens_total": total_train_tokens,
        "val_loss_2048": ppl_2048["lengths"]["2048"]["val_loss"],
        "val_ppl_2048": ppl_2048["lengths"]["2048"]["val_ppl"],
        "passkey_2048": synth_2048["tasks"]["passkey"]["overall"]["answer_nll_mean"],
        "multi_needle_2048": synth_2048["tasks"]["multi_needle"]["overall"]["answer_nll_mean"],
        "val_loss_4096": ppl_4096["lengths"]["4096"]["val_loss"],
        "val_ppl_4096": ppl_4096["lengths"]["4096"]["val_ppl"],
        "passkey_4096": synth_4096["tasks"]["passkey"]["overall"]["answer_nll_mean"],
        "multi_needle_4096": synth_4096["tasks"]["multi_needle"]["overall"]["answer_nll_mean"],
    }
    with open(analysis_dir / "transformer_ls_512x8_summary.csv", "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary_row.keys()))
        writer.writeheader()
        writer.writerow(summary_row)
    lines = [
        "# C4 Matched-Budget External Transformer-LS Baseline",
        "",
        "## Fairness constraints",
        "",
        "- Data: `allenai/c4` English memmap used by the current paper runs.",
        "- Tokenizer: GPT-2 ids from the same cached memmap.",
        "- Curriculum: `256 -> 1024 -> 2048 -> 4096`.",
        "- Cumulative step caps: `1200 / 1800 / 2200 / 2500`.",
        "- Tokens per optimizer step were matched to the paper recipe by preserving the same effective batch tokens.",
        "- Official Transformer-LS attention code was loaded directly from the NVIDIA repository with a minimal fairseq compatibility shim for LayerNorm and GELU.",
        f"- Total training tokens consumed by this run: `{total_train_tokens}`.",
        "",
        "## Final metrics",
        "",
        f"- `Val loss @2048`: {summary_row['val_loss_2048']:.4f}",
        f"- `Passkey NLL @2048`: {summary_row['passkey_2048']:.4f}",
        f"- `Multi-needle NLL @2048`: {summary_row['multi_needle_2048']:.4f}",
        f"- `Val loss @4096`: {summary_row['val_loss_4096']:.4f}",
        f"- `Passkey NLL @4096`: {summary_row['passkey_4096']:.4f}",
        f"- `Multi-needle NLL @4096`: {summary_row['multi_needle_4096']:.4f}",
    ]
    (analysis_dir / "transformer_ls_512x8_findings.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    stage_plan = build_stage_plan(
        curriculum_profile=args.curriculum_profile,
        stop_after_stage=args.stop_after_stage,
        pilot_stage="stage256" if args.stage256_pilot_steps > 0 else None,
        pilot_max_steps=args.stage256_pilot_steps if args.stage256_pilot_steps > 0 else None,
    )
    has_stage2048 = any(stage.name == "stage2048" for stage in stage_plan)
    has_stage4096 = any(stage.name == "stage4096" for stage in stage_plan)
    set_seed(args.seed)
    device = get_device()
    torch.set_float32_matmul_precision("high")
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.cuda.reset_peak_memory_stats(device)

    output_root = Path(args.output_root)
    run_root = output_root / "runs" / "transformer_ls_512x8"
    benchmark_dir = output_root / "benchmarks" / "transformer_ls_512x8"
    benchmark_dir.mkdir(parents=True, exist_ok=True)
    output_root.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_name)
    vocab_size = int(max(getattr(tokenizer, "vocab_size", 0), 50304))
    runtime_manifest = {
        "project_root": str(REPO_ROOT.resolve()),
        "output_root": str(output_root.resolve()),
        "data_dir": str(Path(args.data_dir).resolve()),
        "tokenizer_name": args.tokenizer_name,
        "dtype": args.dtype,
        "device": str(device),
        "stages": [asdict(stage) for stage in stage_plan],
        "transformer_ls_base_config": build_model_config(vocab_size, 4096),
    }
    write_json(output_root / "runtime_manifest.json", runtime_manifest)

    previous_best_checkpoint: Path | None = None
    stage_summaries: list[dict[str, object]] = []
    for stage in stage_plan:
        stage_summary = train_stage(
            stage=stage,
            stage_dir=run_root / stage.name,
            init_checkpoint=previous_best_checkpoint,
            args=args,
            device=device,
            vocab_size=vocab_size,
        )
        stage_summaries.append(stage_summary)
        previous_best_checkpoint = Path(str(stage_summary["best_checkpoint"]))

    if has_stage2048 and (args.force_eval or not (benchmark_dir / "ppl_sweep_formal_2048.json").exists()):
        benchmark_checkpoint(
            checkpoint_path=run_root / "stage2048" / "best.pt",
            benchmark_config_path=REPO_ROOT / "configs/benchmarks/long_context_formal.yaml",
            compute_config_path=REPO_ROOT / "configs/benchmarks/local_5090_formal.yaml",
            output_dir=benchmark_dir,
            eval_tag="formal_2048",
            data_dir=args.data_dir,
            tokenizer_name=args.tokenizer_name,
            device=device,
            dtype_name=args.dtype,
        )
    if has_stage4096 and (args.force_eval or not (benchmark_dir / "ppl_sweep_formal_4096.json").exists()):
        benchmark_checkpoint(
            checkpoint_path=run_root / "stage4096" / "best.pt",
            benchmark_config_path=REPO_ROOT / "configs/benchmarks/long_context_formal_4096_full.yaml",
            compute_config_path=REPO_ROOT / "configs/benchmarks/local_5090_formal_4096_full.yaml",
            output_dir=benchmark_dir,
            eval_tag="formal_4096",
            data_dir=args.data_dir,
            tokenizer_name=args.tokenizer_name,
            device=device,
            dtype_name=args.dtype,
        )

    if has_stage2048:
        write_analysis_shared(
            output_root=output_root,
            benchmark_dir=benchmark_dir,
            stage_summaries=stage_summaries,
            slug="transformer_ls_512x8",
            model_id="transformer_ls_512x8_matched_budget",
            label="Transformer-LS 512x8",
            architecture="Transformer-LS",
            official_codebase="facebookresearch/transformer-ls",
            same_dataset=args.dataset_label,
        )


if __name__ == "__main__":
    main()
