from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import torch

from benchmarks.long_context.common import autocast_context, batch_size_for_length, load_benchmark_config, load_model_checkpoint
from hybrid_sparse_transformer.data import TinyStoriesDataModule
from hybrid_sparse_transformer.metrics import compute_sink_metrics, summarize_gate_stats


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run long-context PPL sweeps on TinyStories validation.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--benchmark-config", default="configs/benchmarks/long_context_formal.yaml")
    parser.add_argument("--compute-config", default=None)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--eval-tag", default="default")
    return parser.parse_args()


@torch.inference_mode()
def evaluate_length(
    model: torch.nn.Module,
    config,
    device: torch.device,
    dtype_name: str,
    length: int,
    eval_batches: int,
    sink_batches: int,
    micro_batch_size: int,
) -> Dict[str, float]:
    data_module = TinyStoriesDataModule(config.data, block_size=length)
    losses = []
    sink_metrics = []
    gate_summaries = []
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
            logits, loss, aux = model(
                x,
                y,
                return_aux_stats=config.gate.enabled,
                return_attn_weights=batch_idx < sink_batches,
            )
        _ = logits
        losses.append(float(loss.item()))
        gate_summary = summarize_gate_stats(aux["layers"])
        if gate_summary:
            gate_summaries.append(gate_summary)
        if batch_idx < sink_batches:
            for layer_aux in aux["layers"]:
                if "attn_weights" in layer_aux:
                    sink_metrics.append(compute_sink_metrics(layer_aux["attn_weights"]))

    elapsed = max(time.perf_counter() - start, 1.0e-6)
    result = {
        "val_loss": float(np.mean(losses)),
        "val_ppl": float(np.exp(min(20.0, np.mean(losses)))),
        "elapsed_sec": elapsed,
        "tokens_per_sec": float((eval_batches * micro_batch_size * length) / elapsed),
    }
    if gate_summaries:
        for key in gate_summaries[0].keys():
            result[key] = float(np.mean([item[key] for item in gate_summaries]))
    if sink_metrics:
        for key in sink_metrics[0].keys():
            result[key] = float(np.mean([item[key] for item in sink_metrics]))
    return result


def main() -> None:
    args = parse_args()
    benchmark_config = load_benchmark_config(args.benchmark_config, args.compute_config)
    ppl_cfg = benchmark_config["ppl_sweep"]
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    max_context = max(int(item) for item in ppl_cfg["context_lengths"])
    model, config, device = load_model_checkpoint(args.checkpoint, override_block_size=max_context)
    compute_cfg = benchmark_config.get("compute", {})
    batch_mapping = compute_cfg.get("ppl_batch_size_by_length", {})
    dtype_name = compute_cfg.get("dtype", config.train.dtype)
    eval_batches = int(ppl_cfg.get("eval_batches", 20))
    sink_batches = int(ppl_cfg.get("sink_batches", 4))

    summary = {
        "checkpoint": str(Path(args.checkpoint).resolve()),
        "eval_tag": args.eval_tag,
        "lengths": {},
    }
    for length in [int(item) for item in ppl_cfg["context_lengths"]]:
        micro_batch_size = batch_size_for_length(batch_mapping, length, default=max(1, config.train.micro_batch_size))
        result = evaluate_length(
            model=model,
            config=config,
            device=device,
            dtype_name=dtype_name,
            length=length,
            eval_batches=eval_batches,
            sink_batches=sink_batches,
            micro_batch_size=micro_batch_size,
        )
        summary["lengths"][str(length)] = result

    with open(output_dir / f"ppl_sweep_{args.eval_tag}.json", "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)


if __name__ == "__main__":
    main()
