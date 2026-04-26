from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from benchmarks.long_context.common import batch_size_for_length, load_benchmark_config
from hybrid_sparse_transformer.config import DataConfig
from hybrid_sparse_transformer.data import TinyStoriesDataModule


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run long-context PPL sweeps on a Hugging Face causal LM.")
    parser.add_argument("--model-name", required=True)
    parser.add_argument("--benchmark-config", default="configs/benchmarks/long_context_formal_4096.yaml")
    parser.add_argument("--compute-config", default=None)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--tokenizer-name", default="gpt2")
    parser.add_argument("--eval-tag", default="default")
    parser.add_argument("--dtype", default="bf16", choices=["fp16", "bf16", "fp32"])
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--attn-implementation", default="eager")
    return parser.parse_args()


def pick_dtype(dtype_name: str) -> torch.dtype | None:
    if dtype_name == "fp16":
        return torch.float16
    if dtype_name == "bf16":
        return torch.bfloat16
    return None


def autocast_context(device: torch.device, dtype_name: str):
    if device.type != "cuda":
        return torch.autocast(device_type="cpu", enabled=False)
    dtype = pick_dtype(dtype_name)
    if dtype is None:
        return torch.autocast(device_type="cuda", enabled=False)
    return torch.autocast(device_type="cuda", dtype=dtype)


def load_hf_model(model_name: str, device: torch.device, dtype_name: str, attn_implementation: str):
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        tokenizer.pad_token = tokenizer.eos_token

    load_kwargs = {"attn_implementation": attn_implementation}
    dtype = pick_dtype(dtype_name)
    if device.type == "cuda" and dtype is not None:
        load_kwargs["torch_dtype"] = dtype
        load_kwargs["low_cpu_mem_usage"] = True
    model = AutoModelForCausalLM.from_pretrained(model_name, **load_kwargs).to(device).eval()
    return model, tokenizer


@torch.inference_mode()
def evaluate_length(
    *,
    model,
    data_dir: str,
    tokenizer_name: str,
    device: torch.device,
    dtype_name: str,
    length: int,
    eval_batches: int,
    micro_batch_size: int,
) -> dict[str, float]:
    data_cfg = DataConfig(cache_dir=data_dir, tokenizer_name=tokenizer_name, overwrite_cache=False)
    data_module = TinyStoriesDataModule(data_cfg, block_size=length)
    losses: list[float] = []
    start = time.perf_counter()

    for batch_idx in range(eval_batches):
        x, y = data_module.fixed_batch(
            "val",
            micro_batch_size,
            batch_index=batch_idx,
            device=device,
            pin_memory=False,
        )
        with autocast_context(device, dtype_name):
            logits = model(input_ids=x, use_cache=False).logits
            loss = F.cross_entropy(
                logits.reshape(-1, logits.shape[-1]).float(),
                y.reshape(-1),
                reduction="mean",
            )
        losses.append(float(loss.item()))

    elapsed = max(time.perf_counter() - start, 1.0e-6)
    return {
        "val_loss": float(np.mean(losses)),
        "val_ppl": float(np.exp(min(20.0, np.mean(losses)))),
        "elapsed_sec": elapsed,
        "tokens_per_sec": float((eval_batches * micro_batch_size * length) / elapsed),
    }


def main() -> None:
    args = parse_args()
    benchmark_config = load_benchmark_config(args.benchmark_config, args.compute_config)
    ppl_cfg = benchmark_config["ppl_sweep"]
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    device_name = args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(device_name)
    model, tokenizer = load_hf_model(args.model_name, device, args.dtype, args.attn_implementation)
    compute_cfg = benchmark_config.get("compute", {})
    batch_mapping = compute_cfg.get("ppl_batch_size_by_length", {})
    eval_batches = int(ppl_cfg.get("eval_batches", 20))

    summary = {
        "model_name": args.model_name,
        "tokenizer_name": getattr(tokenizer, "name_or_path", tokenizer.__class__.__name__),
        "eval_tag": args.eval_tag,
        "data_dir": str(Path(args.data_dir).resolve()),
        "lengths": {},
    }
    for length in [int(item) for item in ppl_cfg["context_lengths"]]:
        micro_batch_size = batch_size_for_length(batch_mapping, length, default=1)
        result = evaluate_length(
            model=model,
            data_dir=args.data_dir,
            tokenizer_name=args.tokenizer_name,
            device=device,
            dtype_name=args.dtype,
            length=length,
            eval_batches=eval_batches,
            micro_batch_size=micro_batch_size,
        )
        summary["lengths"][str(length)] = result

    with open(output_dir / f"ppl_sweep_{args.eval_tag}.json", "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)


if __name__ == "__main__":
    main()
