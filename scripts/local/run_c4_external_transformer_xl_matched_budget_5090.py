from __future__ import annotations

import argparse
import sys
from dataclasses import asdict
from pathlib import Path

import torch
import torch.nn as nn
from transformers import AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parents[2]
TXL_ROOT = Path("E:/paper_compare_repros/09_transformer_xl/repo/pytorch")
TXL_UTILS = Path("E:/paper_compare_repros/09_transformer_xl/repo/pytorch/utils")
for candidate in (REPO_ROOT, TXL_ROOT, TXL_UTILS):
    if str(candidate) not in sys.path:
        sys.path.insert(0, str(candidate))

from mem_transformer import MemTransformerLM

from scripts.local.external_causal_lm_utils import (
    benchmark_checkpoint_logits,
    build_stage_plan,
    count_parameters,
    estimate_val_loss_logits,
    evaluate_synthetic_batch_logits,
    get_device,
    set_seed,
    train_stage_logits,
    write_analysis_generic,
    write_json,
)


SLUG = "transformer_xl_528x8"
LABEL = "Transformer-XL 528x8"
ARCHITECTURE = "Transformer-XL"
MODEL_ID = "transformer_xl_528x8_matched_budget"
OFFICIAL_CODEBASE = "kimiyoung/transformer-xl"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a matched-budget Transformer-XL baseline on C4 with the same curriculum as the paper."
    )
    parser.add_argument("--output-root", default="E:/Network_Sparsity/external_retrain_transformer_xl_20260413")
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
    parser.add_argument("--force-train", action="store_true")
    parser.add_argument("--force-eval", action="store_true")
    return parser.parse_args()


def build_model_config(vocab_size: int) -> dict[str, object]:
    return {
        "vocab_size": vocab_size,
        "n_layer": 8,
        "n_head": 8,
        "d_model": 528,
        "d_head": 66,
        "d_inner": 2112,
        "dropout": 0.0,
        "dropatt": 0.0,
        "tie_weight": True,
        "d_embed": 528,
        "div_val": 1,
        "pre_lnorm": False,
        "tgt_len": 4096,
        "ext_len": 0,
        "mem_len": 4096,
        "cutoffs": [],
        "adapt_inp": False,
        "same_length": False,
        "attn_type": 0,
        "clamp_len": -1,
        "sample_softmax": -1,
        "init": "normal",
        "init_std": 0.02,
        "proj_init_std": 0.01,
    }


def init_weight(weight: torch.Tensor, config: dict[str, object]) -> None:
    nn.init.normal_(weight, 0.0, float(config["init_std"]))


def init_bias(bias: torch.Tensor) -> None:
    nn.init.constant_(bias, 0.0)


def weights_init(module: nn.Module, config: dict[str, object]) -> None:
    classname = module.__class__.__name__
    if "Linear" in classname:
        if hasattr(module, "weight") and module.weight is not None:
            init_weight(module.weight, config)
        if hasattr(module, "bias") and module.bias is not None:
            init_bias(module.bias)
    elif "AdaptiveEmbedding" in classname:
        if hasattr(module, "emb_projs"):
            for idx in range(len(module.emb_projs)):
                if module.emb_projs[idx] is not None:
                    nn.init.normal_(module.emb_projs[idx], 0.0, float(config["proj_init_std"]))
    elif "Embedding" in classname:
        if hasattr(module, "weight"):
            init_weight(module.weight, config)
    elif "ProjectedAdaptiveLogSoftmax" in classname:
        if hasattr(module, "cluster_weight") and module.cluster_weight is not None:
            init_weight(module.cluster_weight, config)
        if hasattr(module, "cluster_bias") and module.cluster_bias is not None:
            init_bias(module.cluster_bias)
        if hasattr(module, "out_projs"):
            for idx in range(len(module.out_projs)):
                if module.out_projs[idx] is not None:
                    nn.init.normal_(module.out_projs[idx], 0.0, float(config["proj_init_std"]))
    elif "LayerNorm" in classname:
        if hasattr(module, "weight"):
            nn.init.normal_(module.weight, 1.0, float(config["init_std"]))
        if hasattr(module, "bias") and module.bias is not None:
            init_bias(module.bias)
    elif "TransformerLM" in classname:
        if hasattr(module, "r_emb"):
            init_weight(module.r_emb, config)
        if hasattr(module, "r_w_bias"):
            init_weight(module.r_w_bias, config)
        if hasattr(module, "r_r_bias"):
            init_weight(module.r_r_bias, config)
        if hasattr(module, "r_bias"):
            init_bias(module.r_bias)


class TransformerXLCausalLM(nn.Module):
    def __init__(self, config_dict: dict[str, object]) -> None:
        super().__init__()
        self.config_dict = dict(config_dict)
        self.model = MemTransformerLM(
            int(config_dict["vocab_size"]),
            int(config_dict["n_layer"]),
            int(config_dict["n_head"]),
            int(config_dict["d_model"]),
            int(config_dict["d_head"]),
            int(config_dict["d_inner"]),
            float(config_dict["dropout"]),
            float(config_dict["dropatt"]),
            tie_weight=bool(config_dict["tie_weight"]),
            d_embed=int(config_dict["d_embed"]),
            div_val=int(config_dict["div_val"]),
            pre_lnorm=bool(config_dict["pre_lnorm"]),
            tgt_len=int(config_dict["tgt_len"]),
            ext_len=int(config_dict["ext_len"]),
            mem_len=int(config_dict["mem_len"]),
            cutoffs=list(config_dict["cutoffs"]),
            adapt_inp=bool(config_dict["adapt_inp"]),
            same_length=bool(config_dict["same_length"]),
            attn_type=int(config_dict["attn_type"]),
            clamp_len=int(config_dict["clamp_len"]),
            sample_softmax=int(config_dict["sample_softmax"]),
        )
        self.model.apply(lambda module: weights_init(module, self.config_dict))
        self.model.word_emb.apply(lambda module: weights_init(module, self.config_dict))

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        data = input_ids.transpose(0, 1).contiguous()
        hidden, _ = self.model._forward(data, mems=None)
        hidden = hidden.transpose(0, 1).contiguous()
        flat_hidden = hidden.reshape(-1, hidden.size(-1))
        crit = self.model.crit
        proj = crit.out_projs[0] if len(crit.out_projs) > 0 else None
        logits = crit._compute_logit(flat_hidden, crit.out_layers[0].weight, crit.out_layers[0].bias, proj)
        return logits.view(hidden.size(0), hidden.size(1), -1)


def build_model_from_config(config: dict[str, object], device: torch.device) -> nn.Module:
    return TransformerXLCausalLM(config).to(device)


def create_optimizer(model: nn.Module, args: argparse.Namespace) -> torch.optim.Optimizer:
    return torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        betas=(args.beta1, args.beta2),
        weight_decay=args.weight_decay,
    )


def main() -> None:
    args = parse_args()
    stage_plan = build_stage_plan(curriculum_profile=args.curriculum_profile)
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
    run_root = output_root / "runs" / SLUG
    benchmark_dir = output_root / "benchmarks" / SLUG
    benchmark_dir.mkdir(parents=True, exist_ok=True)
    output_root.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_name)
    vocab_size = int(max(getattr(tokenizer, "vocab_size", 0), 50304))
    model_config = build_model_config(vocab_size)
    runtime_manifest = {
        "project_root": str(REPO_ROOT.resolve()),
        "output_root": str(output_root.resolve()),
        "data_dir": str(Path(args.data_dir).resolve()),
        "tokenizer_name": args.tokenizer_name,
        "dtype": args.dtype,
        "device": str(device),
        "stages": [asdict(stage) for stage in stage_plan],
        "transformer_xl_config": model_config,
        "official_repo_root": str(TXL_ROOT.parent.resolve()),
    }
    write_json(output_root / "runtime_manifest.json", runtime_manifest)

    total_params = count_parameters(build_model_from_config(model_config, torch.device("cpu")))
    print(f"{LABEL} parameter count: {total_params}", flush=True)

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
            slug=SLUG,
            model_id=MODEL_ID,
            label=LABEL,
            architecture=ARCHITECTURE,
            official_codebase=OFFICIAL_CODEBASE,
            same_dataset=args.dataset_label,
        )


if __name__ == "__main__":
    main()
