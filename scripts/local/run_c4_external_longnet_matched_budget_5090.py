from __future__ import annotations

import argparse
import sys
from dataclasses import asdict
from pathlib import Path

import torch
import torch.nn as nn
from transformers import AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parents[2]
TORCHSCALE_ROOT = Path("E:/paper_compare_repros/04_longnet_torchscale/repo")
for candidate in (REPO_ROOT, TORCHSCALE_ROOT):
    if str(candidate) not in sys.path:
        sys.path.insert(0, str(candidate))

from torchscale.architecture.config import DecoderConfig
from torchscale.model.LongNet import LongNetDecoder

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


ARCHITECTURE = "LongNet"
OFFICIAL_CODEBASE = "microsoft/torchscale"
PAPER_URL = "https://arxiv.org/abs/2307.02486"


def resolve_identity(n_layer: int, d_model: int) -> tuple[str, str, str]:
    slug = f"longnet_{d_model}x{n_layer}"
    label = f"LongNet {d_model}x{n_layer}"
    model_id = f"{slug}_matched_budget"
    return slug, label, model_id


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a matched-budget LongNet baseline on C4 with the same curriculum as the paper."
    )
    parser.add_argument("--output-root", default="E:/Network_Sparsity/external_retrain_longnet_20260415")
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
    parser.add_argument("--d-ffn", type=int, default=2048)
    parser.add_argument("--n-head", type=int, default=8)
    parser.add_argument("--segment-length", default="[2048,4096]")
    parser.add_argument("--dilated-ratio", default="[1,2]")
    parser.add_argument("--stop-after-stage", choices=[stage.name for stage in build_stage_plan()], default=None)
    parser.add_argument("--stage256-pilot-steps", type=int, default=0)
    parser.add_argument("--param-count-only", action="store_true")
    parser.add_argument("--force-train", action="store_true")
    parser.add_argument("--force-eval", action="store_true")
    return parser.parse_args()


def build_model_config(
    vocab_size: int,
    *,
    n_layer: int,
    d_model: int,
    d_ffn: int,
    n_head: int,
    segment_length: str,
    dilated_ratio: str,
) -> dict[str, object]:
    return {
        "vocab_size": vocab_size,
        "decoder_layers": n_layer,
        "decoder_embed_dim": d_model,
        "decoder_ffn_embed_dim": d_ffn,
        "decoder_attention_heads": n_head,
        "dropout": 0.0,
        "attention_dropout": 0.0,
        "activation_dropout": 0.0,
        "share_decoder_input_output_embed": True,
        "max_target_positions": 4096,
        "segment_length": segment_length,
        "dilated_ratio": dilated_ratio,
        "flash_attention": True,
    }


class LongNetCausalLM(nn.Module):
    def __init__(self, config_dict: dict[str, object]) -> None:
        super().__init__()
        self.config_dict = dict(config_dict)
        cfg = DecoderConfig(**self.config_dict)
        embed = nn.Embedding(int(cfg.vocab_size), int(cfg.decoder_embed_dim))
        self.decoder = LongNetDecoder(cfg, embed_tokens=embed)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        logits, _ = self.decoder(input_ids)
        return logits


def build_model_from_config(config: dict[str, object], device: torch.device) -> nn.Module:
    return LongNetCausalLM(config).to(device)


def create_optimizer(model: nn.Module, args: argparse.Namespace) -> torch.optim.Optimizer:
    return torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        betas=(args.beta1, args.beta2),
        weight_decay=args.weight_decay,
    )


def main() -> None:
    args = parse_args()
    slug, label, model_id = resolve_identity(args.n_layer, args.d_model)
    default_stage_plan = build_stage_plan()
    stage_plan = build_stage_plan(
        stop_after_stage=args.stop_after_stage,
        pilot_stage="stage256" if args.stage256_pilot_steps > 0 else None,
        pilot_max_steps=args.stage256_pilot_steps if args.stage256_pilot_steps > 0 else None,
    )
    full_curriculum = len(stage_plan) == len(default_stage_plan) and all(
        current.name == default.name and current.max_steps == default.max_steps
        for current, default in zip(stage_plan, default_stage_plan)
    )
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
        n_layer=args.n_layer,
        d_model=args.d_model,
        d_ffn=args.d_ffn,
        n_head=args.n_head,
        segment_length=args.segment_length,
        dilated_ratio=args.dilated_ratio,
    )
    runtime_manifest = {
        "project_root": str(REPO_ROOT.resolve()),
        "output_root": str(output_root.resolve()),
        "data_dir": str(Path(args.data_dir).resolve()),
        "tokenizer_name": args.tokenizer_name,
        "dtype": args.dtype,
        "device": str(device),
        "stages": [asdict(stage) for stage in stage_plan],
        "longnet_config": model_config,
        "official_repo_root": str(TORCHSCALE_ROOT.resolve()),
    }
    write_json(output_root / "runtime_manifest.json", runtime_manifest)
    write_json(
        output_root / "official_provenance.json",
        collect_official_provenance(
            repo_root=TORCHSCALE_ROOT,
            paper_url=PAPER_URL,
            train_entrypoint="scripts/local/run_c4_external_longnet_matched_budget_5090.py",
            patch_summary=[
                "wrapped the official LongNet decoder in the local matched-budget training and evaluation loop",
                "kept official flash-attention requirement enabled for gate qualification",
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

    if full_curriculum and (args.force_eval or not (benchmark_dir / "ppl_sweep_formal_2048.json").exists()):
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
    if full_curriculum and (args.force_eval or not (benchmark_dir / "ppl_sweep_formal_4096.json").exists()):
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

    if full_curriculum:
        write_analysis_generic(
            output_root=output_root,
            benchmark_dir=benchmark_dir,
            stage_summaries=stage_summaries,
            slug=slug,
            model_id=model_id,
            label=label,
            architecture=ARCHITECTURE,
            official_codebase=OFFICIAL_CODEBASE,
        )


if __name__ == "__main__":
    main()
