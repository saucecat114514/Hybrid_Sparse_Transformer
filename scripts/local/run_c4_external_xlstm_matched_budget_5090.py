from __future__ import annotations

import argparse
import os
import sys
from dataclasses import asdict
from pathlib import Path

import torch
import torch.nn as nn
from transformers import AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parents[2]
XLSTM_ROOT = Path("E:/paper_compare_repros/12_xlstm_official/repo")
os.environ.setdefault("CUDA_HOME", r"D:\tools\conda-envs\pytorch-cu128\Library")
for candidate in (REPO_ROOT, XLSTM_ROOT):
    if str(candidate) not in sys.path:
        sys.path.insert(0, str(candidate))

from xlstm import xLSTMLMModel, xLSTMLMModelConfig, mLSTMBlockConfig, mLSTMLayerConfig

from scripts.local.external_causal_lm_utils import (
    build_stage_plan,
    collect_official_provenance,
    benchmark_checkpoint_logits,
    count_parameters,
    estimate_val_loss_logits,
    evaluate_synthetic_batch_logits,
    get_device,
    set_seed,
    train_stage_logits,
    write_analysis_generic,
    write_json,
)


ARCHITECTURE = "xLSTM"
OFFICIAL_CODEBASE = "NX-AI/xlstm"
PAPER_URL = "https://arxiv.org/abs/2405.04517"


def resolve_identity(num_blocks: int, embedding_dim: int) -> tuple[str, str, str]:
    slug = f"xlstm_{embedding_dim}x{num_blocks}"
    label = f"xLSTM {embedding_dim}x{num_blocks}"
    model_id = f"{slug}_matched_budget"
    return slug, label, model_id


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a matched-budget xLSTM baseline on C4 with the same curriculum as the paper."
    )
    parser.add_argument("--output-root", default="E:/Network_Sparsity/external_retrain_xlstm_20260415")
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
    parser.add_argument("--num-blocks", type=int, default=9)
    parser.add_argument("--embedding-dim", type=int, default=640)
    parser.add_argument("--curriculum-profile", default="c4", choices=["c4", "short2048"])
    parser.add_argument("--dataset-label", default=None)
    parser.add_argument("--stop-after-stage", choices=[stage.name for stage in build_stage_plan(curriculum_profile="c4")], default=None)
    parser.add_argument("--stage256-pilot-steps", type=int, default=0)
    parser.add_argument("--force-train", action="store_true")
    parser.add_argument("--force-eval", action="store_true")
    return parser.parse_args()


def build_model_config(vocab_size: int, *, num_blocks: int, embedding_dim: int) -> dict[str, object]:
    return {
        "vocab_size": vocab_size,
        "tie_weights": True,
        "weight_decay_on_embedding": False,
        "add_embedding_dropout": False,
        "context_length": 4096,
        "num_blocks": num_blocks,
        "embedding_dim": embedding_dim,
        "add_post_blocks_norm": True,
        "bias": False,
        "dropout": 0.0,
        "slstm_at": [],
        "mlstm": {
            "conv1d_kernel_size": 4,
            "qkv_proj_blocksize": 4,
            "num_heads": 8,
            "proj_factor": 2.0,
        },
    }


class xLSTMCausalLM(nn.Module):
    def __init__(self, config_dict: dict[str, object]) -> None:
        super().__init__()
        self.config_dict = dict(config_dict)
        cfg = xLSTMLMModelConfig(
            vocab_size=int(config_dict["vocab_size"]),
            tie_weights=bool(config_dict["tie_weights"]),
            weight_decay_on_embedding=bool(config_dict["weight_decay_on_embedding"]),
            add_embedding_dropout=bool(config_dict["add_embedding_dropout"]),
            context_length=int(config_dict["context_length"]),
            num_blocks=int(config_dict["num_blocks"]),
            embedding_dim=int(config_dict["embedding_dim"]),
            add_post_blocks_norm=bool(config_dict["add_post_blocks_norm"]),
            bias=bool(config_dict["bias"]),
            dropout=float(config_dict["dropout"]),
            slstm_at=list(config_dict["slstm_at"]),
            slstm_block=None,
            mlstm_block=mLSTMBlockConfig(
                mlstm=mLSTMLayerConfig(
                    conv1d_kernel_size=int(config_dict["mlstm"]["conv1d_kernel_size"]),
                    qkv_proj_blocksize=int(config_dict["mlstm"]["qkv_proj_blocksize"]),
                    num_heads=int(config_dict["mlstm"]["num_heads"]),
                    proj_factor=float(config_dict["mlstm"]["proj_factor"]),
                )
            ),
        )
        self.model = xLSTMLMModel(cfg)
        self.model.reset_parameters()

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model(input_ids)


def build_model_from_config(config: dict[str, object], device: torch.device) -> nn.Module:
    return xLSTMCausalLM(config).to(device)


def create_optimizer(model: nn.Module, args: argparse.Namespace) -> torch.optim.Optimizer:
    inner_model = model.model if isinstance(model, xLSTMCausalLM) else model
    if hasattr(inner_model, "_create_weight_decay_optim_groups"):
        wd_params, no_wd_params = inner_model._create_weight_decay_optim_groups()
        param_groups = [
            {"params": list(wd_params), "weight_decay": args.weight_decay},
            {"params": list(no_wd_params), "weight_decay": 0.0},
        ]
        return torch.optim.AdamW(
            param_groups,
            lr=args.learning_rate,
            betas=(args.beta1, args.beta2),
            foreach=False,
        )
    return torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        betas=(args.beta1, args.beta2),
        weight_decay=args.weight_decay,
        foreach=False,
    )


def main() -> None:
    args = parse_args()
    slug, label, model_id = resolve_identity(args.num_blocks, args.embedding_dim)
    default_stage_plan = build_stage_plan(curriculum_profile=args.curriculum_profile)
    stage_plan = build_stage_plan(
        curriculum_profile=args.curriculum_profile,
        stop_after_stage=args.stop_after_stage,
        pilot_stage="stage256" if args.stage256_pilot_steps > 0 else None,
        pilot_max_steps=args.stage256_pilot_steps if args.stage256_pilot_steps > 0 else None,
    )
    full_curriculum = len(stage_plan) == len(default_stage_plan) and all(
        current.name == default.name and current.max_steps == default.max_steps
        for current, default in zip(stage_plan, default_stage_plan)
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
    run_root = output_root / "runs" / slug
    benchmark_dir = output_root / "benchmarks" / slug
    benchmark_dir.mkdir(parents=True, exist_ok=True)
    output_root.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_name)
    vocab_size = int(max(getattr(tokenizer, "vocab_size", 0), 50304))
    model_config = build_model_config(
        vocab_size,
        num_blocks=args.num_blocks,
        embedding_dim=args.embedding_dim,
    )
    runtime_manifest = {
        "project_root": str(REPO_ROOT.resolve()),
        "output_root": str(output_root.resolve()),
        "data_dir": str(Path(args.data_dir).resolve()),
        "tokenizer_name": args.tokenizer_name,
        "dtype": args.dtype,
        "device": str(device),
        "stages": [asdict(stage) for stage in stage_plan],
        "xlstm_config": model_config,
        "official_repo_root": str(XLSTM_ROOT.resolve()),
    }
    write_json(output_root / "runtime_manifest.json", runtime_manifest)
    write_json(
        output_root / "official_provenance.json",
        collect_official_provenance(
            repo_root=XLSTM_ROOT,
            paper_url=PAPER_URL,
            train_entrypoint="scripts/local/run_c4_external_xlstm_matched_budget_5090.py",
            patch_summary=[
                "wrapped official xLSTM package in the local matched-budget training and evaluation loop",
                "disabled AdamW foreach to avoid the known optimizer shape mismatch on this local build",
            ],
            extra={
                "architecture": ARCHITECTURE,
                "label": label,
                "slug": slug,
                "model_config": model_config,
            },
        ),
    )

    total_params = count_parameters(build_model_from_config(model_config, torch.device("cpu")))
    print(f"{label} parameter count: {total_params}", flush=True)

    previous_best_checkpoint: Path | None = None
    stage_summaries: list[dict[str, object]] = []
    for stage in stage_plan:
        stage_summary = train_stage_logits(
            stage=stage,
            stage_dir=run_root / stage.name,
            init_checkpoint=previous_best_checkpoint,
            args=args,
            device=device,
            model_config=model_config,
            build_model_from_config=build_model_from_config,
            create_optimizer=create_optimizer,
            load_optimizer_state=False,
        )
        stage_summaries.append(stage_summary)
        previous_best_checkpoint = Path(str(stage_summary["best_checkpoint"]))

    if has_stage2048 and (args.force_eval or not (benchmark_dir / "ppl_sweep_formal_2048.json").exists()):
        benchmark_checkpoint_logits(
            checkpoint_path=run_root / "stage2048" / "best.pt",
            benchmark_config_path=REPO_ROOT / "configs/benchmarks/long_context_formal.yaml",
            compute_config_path=REPO_ROOT / "configs/benchmarks/local_5090_formal.yaml",
            output_dir=benchmark_dir,
            eval_tag="formal_2048",
            data_dir=args.data_dir,
            tokenizer_name=args.tokenizer_name,
            device=device,
            dtype_name=args.dtype,
            build_model_from_config=build_model_from_config,
            evaluate_synthetic_batch=evaluate_synthetic_batch_logits,
            estimate_val_loss=estimate_val_loss_logits,
        )
    if has_stage4096 and (args.force_eval or not (benchmark_dir / "ppl_sweep_formal_4096.json").exists()):
        benchmark_checkpoint_logits(
            checkpoint_path=run_root / "stage4096" / "best.pt",
            benchmark_config_path=REPO_ROOT / "configs/benchmarks/long_context_formal_4096_full.yaml",
            compute_config_path=REPO_ROOT / "configs/benchmarks/local_5090_formal_4096_full.yaml",
            output_dir=benchmark_dir,
            eval_tag="formal_4096",
            data_dir=args.data_dir,
            tokenizer_name=args.tokenizer_name,
            device=device,
            dtype_name=args.dtype,
            build_model_from_config=build_model_from_config,
            evaluate_synthetic_batch=evaluate_synthetic_batch_logits,
            estimate_val_loss=estimate_val_loss_logits,
        )

    if has_stage2048:
        write_analysis_generic(
            output_root=output_root,
            benchmark_dir=benchmark_dir,
            stage_summaries=stage_summaries,
            slug=slug,
            model_id=model_id,
            label=label,
            architecture=ARCHITECTURE,
            official_codebase=OFFICIAL_CODEBASE,
            same_dataset=args.dataset_label,
        )


if __name__ == "__main__":
    main()
