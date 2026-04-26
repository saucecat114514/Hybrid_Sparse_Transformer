from __future__ import annotations

import argparse
import sys
import types
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn
from transformers import AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parents[2]
MEGA_ROOT = Path("E:/paper_compare_repros/06_mega/repo")
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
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

for candidate in (MEGA_ROOT,):
    if str(candidate) not in sys.path:
        sys.path.insert(0, str(candidate))


def prepare_mega_imports() -> None:
    np.float = float
    np.int = int
    np.bool = np.bool_
    np.long = np.int_
    stub = types.ModuleType("fairseq.data.token_block_utils_fast")
    stub._get_slice_indices_fast = lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("stub"))
    stub._get_block_to_dataset_index_fast = lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("stub"))
    sys.modules["fairseq.data.token_block_utils_fast"] = stub


prepare_mega_imports()

from fairseq.models.mega_lm import MegaLanguageModel


SLUG = "mega_512x9"
LABEL = "MEGA 512x9"
ARCHITECTURE = "MEGA"
MODEL_ID = "mega_512x9_matched_budget"
OFFICIAL_CODEBASE = "facebookresearch/mega"


class DummyDictionary:
    def __init__(self, vocab_size: int) -> None:
        self.vocab_size = vocab_size
        # GPT-2 token id 0 is a real token in our shared memmap stream, so the
        # fairseq padding index must point at an unused extra slot instead.
        self.pad_idx = vocab_size - 1

    def __len__(self) -> int:
        return self.vocab_size

    def pad(self) -> int:
        return self.pad_idx


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a matched-budget MEGA baseline on C4 with the same curriculum as the paper."
    )
    parser.add_argument("--output-root", default="E:/Network_Sparsity/external_retrain_mega_20260413")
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
        "decoder_embed_dim": 512,
        "decoder_hidden_dim": 1024,
        "decoder_ffn_embed_dim": 1024,
        "decoder_z_dim": 128,
        "decoder_n_dim": 16,
        "decoder_layers": 9,
        "decoder_chunk_size": 1024,
        "decoder_input_dim": 512,
        "dropout": 0.0,
        "attention_dropout": 0.0,
        "hidden_dropout": 0.0,
        "activation_dropout": 0.0,
        "activation_fn": "silu",
        "attention_activation_fn": "softmax",
        "normalize_before": False,
        "normalization_type": "layernorm",
        "feature_dropout": False,
        "share_decoder_input_output_embed": True,
        "max_target_positions": 4096,
        "rel_pos_bias": "rotary",
        "adaptive_input": False,
        "adaptive_input_factor": 4,
        "adaptive_input_cutoff": None,
        "adaptive_softmax_cutoff": None,
        "adaptive_softmax_dropout": 0.0,
        "adaptive_softmax_factor": 4,
        "tie_adaptive_weights": False,
        "tie_adaptive_proj": False,
        "decoder_embed_path": None,
        "no_scale_embedding": False,
        "normalize_embedding": False,
        "no_affine_final_norm": False,
        "decoder_learned_pos": False,
        "truncation_length": 0,
        "report_ema_alpha": False,
        "write_out_alpha": False,
    }


def build_model_from_config(config: dict[str, object], device: torch.device) -> nn.Module:
    dummy_dict = DummyDictionary(int(config["vocab_size"]))
    task = SimpleNamespace(source_dictionary=dummy_dict, target_dictionary=dummy_dict)
    args = argparse.Namespace(**config)
    model = MegaLanguageModel.build_model(args, task)
    return MegaCausalLM(config_dict=config, model=model).to(device)


class MegaCausalLM(nn.Module):
    def __init__(self, config_dict: dict[str, object], model: MegaLanguageModel | None = None) -> None:
        super().__init__()
        self.config_dict = dict(config_dict)
        self.model = model

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        decoder_out = self.model(input_ids, src_lengths=None, features_only=False)
        if isinstance(decoder_out, tuple):
            return decoder_out[0]
        return decoder_out[0]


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
        "mega_config": model_config,
        "official_repo_root": str(MEGA_ROOT.resolve()),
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
