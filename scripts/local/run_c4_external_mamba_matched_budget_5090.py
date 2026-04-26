from __future__ import annotations

import argparse
import contextlib
import csv
import json
import math
import random
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, MambaConfig, MambaForCausalLM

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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a matched-budget external Mamba baseline on C4 with the same curriculum as the paper."
    )
    parser.add_argument("--project-root", default=str(REPO_ROOT))
    parser.add_argument("--python-exe", default=sys.executable)
    parser.add_argument("--output-root", default="E:/Network_Sparsity/external_retrain_mamba_20260409")
    parser.add_argument("--data-dir", default="E:/Network_Sparsity/data/c4_en_100m")
    parser.add_argument("--tokenizer-name", default="gpt2")
    parser.add_argument("--dtype", default="bfloat16", choices=["float16", "bfloat16", "float32"])
    parser.add_argument("--learning-rate", type=float, default=3.0e-4)
    parser.add_argument("--min-lr", type=float, default=3.0e-5)
    parser.add_argument("--weight-decay", type=float, default=0.1)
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
    parser.add_argument(
        "--run-synthetic",
        action="store_true",
        help="Also run synthetic Passkey/Multi-needle evaluation. Disabled by default for multi-seed val-loss supplements.",
    )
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


def count_parameters(model: torch.nn.Module) -> int:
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


def build_model_config(vocab_size: int) -> MambaConfig:
    return MambaConfig(
        vocab_size=vocab_size,
        hidden_size=576,
        intermediate_size=1152,
        num_hidden_layers=12,
        state_size=16,
        conv_kernel=4,
        expand=2,
        use_cache=False,
        use_mambapy=True,
        bos_token_id=50256,
        eos_token_id=50256,
        pad_token_id=50256,
    )


def build_model(vocab_size: int, device: torch.device) -> MambaForCausalLM:
    return MambaForCausalLM(build_model_config(vocab_size)).to(device)


@torch.inference_mode()
def estimate_val_loss(
    *,
    model: MambaForCausalLM,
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
        x, y = data_module.fixed_batch(
            "val",
            batch_size,
            batch_index=batch_idx,
            device=device,
            pin_memory=False,
        )
        with autocast_context(device, dtype_name):
            logits = model(input_ids=x, use_cache=False).logits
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
    model: MambaForCausalLM,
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
        "model_config": model.config.to_dict(),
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
) -> tuple[MambaForCausalLM, torch.optim.Optimizer, object, int, float | None, int]:
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    config = MambaConfig.from_dict(checkpoint["model_config"])
    config.use_cache = False
    config.use_mambapy = True
    model = MambaForCausalLM(config).to(device)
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


def export_model_dir(*, checkpoint_path: Path, output_dir: Path, tokenizer_name: str) -> None:
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    config = MambaConfig.from_dict(checkpoint["model_config"])
    config.use_cache = False
    config.use_mambapy = True
    model = MambaForCausalLM(config)
    model.load_state_dict(checkpoint["model_state"])
    output_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(output_dir, safe_serialization=False)
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
    if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.save_pretrained(output_dir)
    (output_dir / "export_manifest.json").write_text(
        json.dumps({"source_checkpoint": str(checkpoint_path.resolve()), "tokenizer_name": tokenizer_name}, indent=2),
        encoding="utf-8",
    )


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
            checkpoint_path=latest_path,
            device=device,
            args=args,
        )
        resume_from = latest_path
    elif init_checkpoint is not None:
        model, optimizer, scaler, start_step, best_val_loss, total_params = load_training_checkpoint(
            checkpoint_path=init_checkpoint,
            device=device,
            args=args,
        )
        resume_from = init_checkpoint
    else:
        model = build_model(vocab_size, device)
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
        for _ in range(stage.gradient_accumulation_steps):
            x, y = data_module.sample_batch(
                "train",
                stage.micro_batch_size,
                device=device,
                pin_memory=True,
            )
            with autocast_context(device, args.dtype):
                logits = model(input_ids=x, use_cache=False).logits
                loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]).float(), y.reshape(-1), reduction="mean")
                scaled_loss = loss / stage.gradient_accumulation_steps
            if scaler.is_enabled():
                scaler.scale(scaled_loss).backward()
            else:
                scaled_loss.backward()

        if scaler.is_enabled():
            scaler.unscale_(optimizer)
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()

        if torch.cuda.is_available():
            torch.cuda.synchronize()
            peak_vram_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
        else:
            peak_vram_mb = 0.0
        elapsed = max(time.perf_counter() - step_start, 1.0e-6)
        metrics = {
            "step": step,
            "train_loss": float(loss.item()),
            "lr": float(lr),
            "grad_norm": float(grad_norm),
            "tokens_per_sec": float(
                stage.micro_batch_size * stage.block_size * stage.gradient_accumulation_steps / elapsed
            ),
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

    export_model_dir(checkpoint_path=best_path, output_dir=stage_dir / "best_model", tokenizer_name=args.tokenizer_name)
    export_model_dir(checkpoint_path=latest_path, output_dir=stage_dir / "latest_model", tokenizer_name=args.tokenizer_name)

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
        "best_model_dir": str((stage_dir / "best_model").resolve()),
        "latest_model_dir": str((stage_dir / "latest_model").resolve()),
        "total_params": int(best_payload["total_params"]),
        "active_params": int(best_payload["active_params"]),
        "completed": True,
    }
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def run_python_script(python_exe: str, script_rel_path: str, extra_args: list[str]) -> None:
    subprocess.run([python_exe, str(REPO_ROOT / script_rel_path), *extra_args], cwd=REPO_ROOT, check=True)


def write_analysis(*, output_root: Path, benchmark_dir: Path, stage_summaries: list[dict[str, object]]) -> None:
    analysis_dir = output_root / "analysis" / "mamba_576x12_matched_budget"
    analysis_dir.mkdir(parents=True, exist_ok=True)
    total_train_tokens = int(sum(int(item["stage_tokens_seen"]) for item in stage_summaries))
    fairness_manifest = {
        "architecture": "Mamba",
        "model_label": "Mamba 576x12",
        "same_dataset": "allenai/c4 en memmap",
        "same_tokenizer": "gpt2 memmap ids",
        "same_curriculum": [256, 1024, 2048, 4096],
        "same_cumulative_max_steps": [1200, 1800, 2200, 2500],
        "matched_tokens_per_step": {"256": 4096, "1024": 16384, "2048": 16384, "4096": 16384},
        "total_train_tokens": total_train_tokens,
        "stage_summaries": stage_summaries,
    }
    (analysis_dir / "fairness_manifest.json").write_text(json.dumps(fairness_manifest, indent=2), encoding="utf-8")

    ppl_2048 = json.loads((benchmark_dir / "ppl_sweep_formal_2048.json").read_text(encoding="utf-8"))
    synth_2048 = json.loads((benchmark_dir / "synthetic_formal_2048_summary.json").read_text(encoding="utf-8"))
    ppl_4096 = json.loads((benchmark_dir / "ppl_sweep_formal_4096.json").read_text(encoding="utf-8"))
    synth_4096 = json.loads((benchmark_dir / "synthetic_formal_4096_summary.json").read_text(encoding="utf-8"))
    summary_row = {
        "model": "mamba_576x12_matched_budget",
        "label": "Mamba 576x12",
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
    with open(analysis_dir / "mamba_576x12_summary.csv", "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary_row.keys()))
        writer.writeheader()
        writer.writerow(summary_row)
    lines = [
        "# C4 Matched-Budget External Mamba Baseline",
        "",
        "## Fairness constraints",
        "",
        "- Data: `allenai/c4` English memmap used by the current paper runs.",
        "- Tokenizer: GPT-2 ids from the same cached memmap.",
        "- Curriculum: `256 -> 1024 -> 2048 -> 4096`.",
        "- Cumulative step caps: `1200 / 1800 / 2200 / 2500`.",
        "- Tokens per optimizer step were matched to the paper recipe by increasing gradient accumulation where needed.",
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
    (analysis_dir / "mamba_576x12_findings.md").write_text("\n".join(lines), encoding="utf-8")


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

    output_root = Path(args.output_root)
    run_root = output_root / "runs" / "mamba_576x12"
    benchmark_dir = output_root / "benchmarks" / "mamba_576x12"
    benchmark_dir.mkdir(parents=True, exist_ok=True)
    output_root.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_name)
    vocab_size = int(max(getattr(tokenizer, "vocab_size", 0), 50304))
    runtime_manifest = {
        "project_root": str(Path(args.project_root).resolve()),
        "python_exe": str(Path(args.python_exe).resolve()),
        "output_root": str(output_root.resolve()),
        "data_dir": str(Path(args.data_dir).resolve()),
        "tokenizer_name": args.tokenizer_name,
        "dtype": args.dtype,
        "device": str(device),
        "stages": [asdict(stage) for stage in stage_plan],
        "mamba_config": build_model_config(vocab_size).to_dict(),
    }
    (output_root / "runtime_manifest.json").write_text(json.dumps(runtime_manifest, indent=2), encoding="utf-8")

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

    stage2048_best_model = run_root / "stage2048" / "best_model"
    stage4096_best_model = run_root / "stage4096" / "best_model"
    dtype_flag = "bf16" if args.dtype != "float32" else "fp32"
    device_flag = str(device)

    if has_stage2048 and (args.force_eval or not (benchmark_dir / "ppl_sweep_formal_2048.json").exists()):
        run_python_script(
            args.python_exe,
            "benchmarks/long_context/run_external_hf_ppl_sweep.py",
            [
                "--model-name",
                str(stage2048_best_model),
                "--benchmark-config",
                str(REPO_ROOT / "configs/benchmarks/long_context_formal.yaml"),
                "--compute-config",
                str(REPO_ROOT / "configs/benchmarks/local_5090_formal.yaml"),
                "--output-dir",
                str(benchmark_dir),
                "--data-dir",
                args.data_dir,
                "--tokenizer-name",
                args.tokenizer_name,
                "--eval-tag",
                "formal_2048",
                "--dtype",
                dtype_flag,
                "--device",
                device_flag,
            ],
        )
    if args.run_synthetic and has_stage2048 and (args.force_eval or not (benchmark_dir / "synthetic_formal_2048_summary.json").exists()):
        run_python_script(
            args.python_exe,
            "benchmarks/long_context/run_external_hf_synthetic.py",
            [
                "--model-name",
                str(stage2048_best_model),
                "--benchmark-config",
                str(REPO_ROOT / "configs/benchmarks/long_context_formal.yaml"),
                "--compute-config",
                str(REPO_ROOT / "configs/benchmarks/local_5090_formal.yaml"),
                "--output-dir",
                str(benchmark_dir),
                "--eval-tag",
                "formal_2048",
                "--dtype",
                dtype_flag,
                "--device",
                device_flag,
            ],
        )
    if has_stage4096 and (args.force_eval or not (benchmark_dir / "ppl_sweep_formal_4096.json").exists()):
        run_python_script(
            args.python_exe,
            "benchmarks/long_context/run_external_hf_ppl_sweep.py",
            [
                "--model-name",
                str(stage4096_best_model),
                "--benchmark-config",
                str(REPO_ROOT / "configs/benchmarks/long_context_formal_4096_full.yaml"),
                "--compute-config",
                str(REPO_ROOT / "configs/benchmarks/local_5090_formal_4096_full.yaml"),
                "--output-dir",
                str(benchmark_dir),
                "--data-dir",
                args.data_dir,
                "--tokenizer-name",
                args.tokenizer_name,
                "--eval-tag",
                "formal_4096",
                "--dtype",
                dtype_flag,
                "--device",
                device_flag,
            ],
        )
    if args.run_synthetic and has_stage4096 and (args.force_eval or not (benchmark_dir / "synthetic_formal_4096_summary.json").exists()):
        run_python_script(
            args.python_exe,
            "benchmarks/long_context/run_external_hf_synthetic.py",
            [
                "--model-name",
                str(stage4096_best_model),
                "--benchmark-config",
                str(REPO_ROOT / "configs/benchmarks/long_context_formal_4096_full.yaml"),
                "--compute-config",
                str(REPO_ROOT / "configs/benchmarks/local_5090_formal_4096_full.yaml"),
                "--output-dir",
                str(benchmark_dir),
                "--eval-tag",
                "formal_4096",
                "--dtype",
                dtype_flag,
                "--device",
                device_flag,
            ],
        )

    if has_stage2048:
        write_analysis_shared(
            output_root=output_root,
            benchmark_dir=benchmark_dir,
            stage_summaries=stage_summaries,
            slug="mamba_576x12",
            model_id="mamba_576x12_matched_budget",
            label="Mamba 576x12",
            architecture="Mamba",
            official_codebase="state-spaces/mamba",
            same_dataset=args.dataset_label,
        )


if __name__ == "__main__":
    main()
