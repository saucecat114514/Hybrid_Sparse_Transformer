from __future__ import annotations

import argparse
import sys
from dataclasses import asdict
from pathlib import Path

import torch
import torch.nn as nn
from transformers import AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parents[2]
SAFARI_ROOT = Path("E:/paper_compare_repros/15_safari_official/repo")
for candidate in (REPO_ROOT, SAFARI_ROOT):
    if str(candidate) not in sys.path:
        sys.path.insert(0, str(candidate))

import src.utils.registry as safari_registry
from src.models.sequence.long_conv import LongConv
from src.models.sequence.simple_lm import SimpleLMHeadModel

from scripts.local.external_causal_lm_utils import (
    benchmark_checkpoint_logits,
    build_stage_plan,
    collect_official_provenance,
    count_parameters,
    estimate_val_loss_logits,
    evaluate_synthetic_batch_logits,
    get_device,
    set_seed,
    train_stage_logits,
    write_analysis_generic,
    write_json,
)


ARCHITECTURE = "LongConv"
OFFICIAL_CODEBASE = "HazyResearch/safari"
PAPER_URL = "https://arxiv.org/abs/2302.06646"


class LongConvCompat(LongConv):
    def forward(self, *args, **kwargs):
        output = super().forward(*args, **kwargs)
        return output[0] if isinstance(output, tuple) else output


safari_registry.layer["long-conv-compat"] = LongConvCompat


def resolve_identity(n_layer: int, d_model: int) -> tuple[str, str, str]:
    slug = f"longconv_{d_model}x{n_layer}"
    label = f"LongConv {d_model}x{n_layer}"
    model_id = f"{slug}_matched_budget"
    return slug, label, model_id


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a matched-budget LongConv baseline on C4 with the same curriculum as the paper."
    )
    parser.add_argument("--output-root", default="E:/Network_Sparsity/external_retrain_longconv_20260415")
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
    parser.add_argument("--n-layer", type=int, default=8)
    parser.add_argument("--d-model", type=int, default=512)
    parser.add_argument("--d-inner", type=int, default=2048)
    parser.add_argument("--curriculum-profile", default="c4", choices=["c4", "short2048"])
    parser.add_argument("--dataset-label", default=None)
    parser.add_argument("--stop-after-stage", choices=[stage.name for stage in build_stage_plan(curriculum_profile="c4")], default=None)
    parser.add_argument("--stage256-pilot-steps", type=int, default=0)
    parser.add_argument("--param-count-only", action="store_true")
    parser.add_argument("--force-train", action="store_true")
    parser.add_argument("--force-eval", action="store_true")
    return parser.parse_args()


def build_model_config(vocab_size: int, *, n_layer: int, d_model: int, d_inner: int) -> dict[str, object]:
    return {
        "vocab_size": vocab_size,
        "d_model": d_model,
        "n_layer": n_layer,
        "d_inner": d_inner,
        "max_position_embeddings": 0,
        "resid_dropout": 0.0,
        "embed_dropout": 0.0,
        "layer_norm_epsilon": 1e-5,
        "residual_in_fp32": False,
        "pad_vocab_size_multiple": 16,
        "initializer_cfg": {"initializer_range": 0.02},
        "attn_layer_idx": [],
        "attn_cfg": {},
        "layer": {
            "_name_": "long-conv-compat",
            "l_max": 4096,
            "channels": 1,
            "bidirectional": False,
            "activation": "gelu",
            "postact": "glu",
            "dropout": 0.0,
            "transposed": False,
        },
    }


class LongConvCausalLM(nn.Module):
    def __init__(self, config_dict: dict[str, object]) -> None:
        super().__init__()
        self.config_dict = dict(config_dict)
        self.model = SimpleLMHeadModel(
            d_model=int(config_dict["d_model"]),
            n_layer=int(config_dict["n_layer"]),
            d_inner=int(config_dict["d_inner"]),
            vocab_size=int(config_dict["vocab_size"]),
            layer=dict(config_dict["layer"]),
            attn_layer_idx=list(config_dict["attn_layer_idx"]),
            attn_cfg=dict(config_dict["attn_cfg"]),
            max_position_embeddings=int(config_dict["max_position_embeddings"]),
            resid_dropout=float(config_dict["resid_dropout"]),
            embed_dropout=float(config_dict["embed_dropout"]),
            layer_norm_epsilon=float(config_dict["layer_norm_epsilon"]),
            initializer_cfg=dict(config_dict["initializer_cfg"]),
            residual_in_fp32=bool(config_dict["residual_in_fp32"]),
            pad_vocab_size_multiple=int(config_dict["pad_vocab_size_multiple"]),
        )

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        output, _ = self.model(input_ids)
        return output.logits


def build_model_from_config(config: dict[str, object], device: torch.device) -> nn.Module:
    return LongConvCausalLM(config).to(device)


def create_optimizer(model: nn.Module, args: argparse.Namespace) -> torch.optim.Optimizer:
    parameter_groups: dict[tuple[float, float], list[torch.nn.Parameter]] = {}
    for parameter in model.parameters():
        if not parameter.requires_grad:
            continue
        optim_cfg = {"lr": args.learning_rate, "weight_decay": args.weight_decay}
        optim_cfg.update(getattr(parameter, "_optim", {}))
        key = (float(optim_cfg["lr"]), float(optim_cfg["weight_decay"]))
        parameter_groups.setdefault(key, []).append(parameter)
    groups = [
        {"params": params, "lr_scale": lr / args.learning_rate, "weight_decay": wd}
        for (lr, wd), params in parameter_groups.items()
    ]
    return torch.optim.AdamW(groups, lr=args.learning_rate, betas=(args.beta1, args.beta2))


def main() -> None:
    args = parse_args()
    slug, label, model_id = resolve_identity(args.n_layer, args.d_model)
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
    model_config = build_model_config(vocab_size, n_layer=args.n_layer, d_model=args.d_model, d_inner=args.d_inner)
    runtime_manifest = {
        "project_root": str(REPO_ROOT.resolve()),
        "output_root": str(output_root.resolve()),
        "data_dir": str(Path(args.data_dir).resolve()),
        "tokenizer_name": args.tokenizer_name,
        "dtype": args.dtype,
        "device": str(device),
        "stages": [asdict(stage) for stage in stage_plan],
        "longconv_config": model_config,
        "official_repo_root": str(SAFARI_ROOT.resolve()),
    }
    write_json(output_root / "runtime_manifest.json", runtime_manifest)
    write_json(
        output_root / "official_provenance.json",
        collect_official_provenance(
            repo_root=SAFARI_ROOT,
            paper_url=PAPER_URL,
            train_entrypoint="scripts/local/run_c4_external_longconv_matched_budget_5090.py",
            patch_summary=[
                "wrapped the official Safari long-conv layer in a compatibility shim that returns only the tensor output",
                "kept the official long-conv mixer implementation unchanged and used the local matched-budget training loop",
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
    if args.param_count_only:
        return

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
