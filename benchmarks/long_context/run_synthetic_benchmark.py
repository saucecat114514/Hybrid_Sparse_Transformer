from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import torch

from benchmarks.long_context.common import (
    append_jsonl,
    autocast_context,
    batch_size_for_length,
    load_benchmark_config,
    load_model_checkpoint,
    load_seen_example_ids,
)
from benchmarks.long_context.synthetic import SyntheticBenchmarkBuilder, SyntheticExample


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run synthetic long-context benchmarks on a checkpoint.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--benchmark-config", default="configs/benchmarks/long_context_formal.yaml")
    parser.add_argument("--compute-config", default=None)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--eval-tag", default="default")
    return parser.parse_args()


def build_examples(
    builder: SyntheticBenchmarkBuilder,
    task_name: str,
    config: Dict[str, object],
    benchmark_seed: int,
) -> List[SyntheticExample]:
    examples: List[SyntheticExample] = []
    context_lengths = [int(item) for item in config["context_lengths"]]
    depths = [float(item) for item in config["depths"]]
    samples_per_cell = int(config["samples_per_cell"])
    answer_length = int(config.get("answer_length", 4))
    num_needles = int(config.get("num_needles", 4))

    for length in context_lengths:
        for depth_idx, depth in enumerate(depths):
            cell_seed = benchmark_seed + (length * 1009) + depth_idx
            rng = np.random.default_rng(cell_seed)
            for sample_idx in range(samples_per_cell):
                example_id = f"{task_name}-L{length}-D{depth:.2f}-S{sample_idx}"
                if task_name == "passkey":
                    example = builder.build_passkey_example(
                        total_length=length,
                        depth=depth,
                        answer_length=answer_length,
                        rng=rng,
                        example_id=example_id,
                    )
                elif task_name == "multi_needle":
                    example = builder.build_multi_needle_example(
                        total_length=length,
                        depth=depth,
                        answer_length=answer_length,
                        num_needles=num_needles,
                        rng=rng,
                        example_id=example_id,
                    )
                else:
                    raise ValueError(f"Unsupported synthetic task: {task_name}")
                examples.append(example)
    return examples


def evaluate_batch(
    model: torch.nn.Module,
    device: torch.device,
    dtype_name: str,
    examples: List[SyntheticExample],
) -> List[Dict[str, object]]:
    sequences = torch.tensor([example.sequence_ids for example in examples], dtype=torch.long, device=device)
    idx = sequences[:, :-1]
    with torch.inference_mode():
        with autocast_context(device, dtype_name):
            logits, _, _ = model(idx)
            log_probs = torch.log_softmax(logits, dim=-1)
            predictions = logits.argmax(dim=-1)

    results = []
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
        results.append(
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
    return results


def summarize_rows(rows: List[Dict[str, object]]) -> Dict[str, object]:
    summary: Dict[str, object] = {"num_examples": len(rows)}
    if not rows:
        return summary

    exact = np.asarray([float(row["exact_match"]) for row in rows], dtype=np.float64)
    token_acc = np.asarray([float(row["token_accuracy"]) for row in rows], dtype=np.float64)
    nll = np.asarray([float(row["answer_nll"]) for row in rows], dtype=np.float64)

    summary.update(
        {
            "exact_match_mean": float(exact.mean()),
            "exact_match_std": float(exact.std(ddof=1)) if len(exact) > 1 else 0.0,
            "token_accuracy_mean": float(token_acc.mean()),
            "token_accuracy_std": float(token_acc.std(ddof=1)) if len(token_acc) > 1 else 0.0,
            "answer_nll_mean": float(nll.mean()),
            "answer_nll_std": float(nll.std(ddof=1)) if len(nll) > 1 else 0.0,
        }
    )
    return summary


def main() -> None:
    args = parse_args()
    benchmark_config = load_benchmark_config(args.benchmark_config, args.compute_config)
    synthetic_cfg = benchmark_config["synthetic"]
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    max_context = max(int(item) for task in synthetic_cfg["tasks"] for item in task["context_lengths"])
    model, config, device = load_model_checkpoint(args.checkpoint, override_block_size=max_context)
    builder = SyntheticBenchmarkBuilder(config.data.tokenizer_name)
    rows_path = output_dir / f"synthetic_{args.eval_tag}_rows.jsonl"
    seen_ids = load_seen_example_ids(rows_path) if args.resume else set()

    batch_mapping = benchmark_config.get("compute", {}).get("synthetic_batch_size_by_length", {})
    dtype_name = benchmark_config.get("compute", {}).get("dtype", config.train.dtype)
    benchmark_seed = int(synthetic_cfg.get("seed", 1337))

    grouped_rows: Dict[str, List[Dict[str, object]]] = {}
    global_start = time.perf_counter()
    total_sequence_tokens = 0

    for task_cfg in synthetic_cfg["tasks"]:
        task_name = str(task_cfg["name"])
        task_examples = build_examples(builder, task_name, task_cfg, benchmark_seed)
        task_examples = [example for example in task_examples if example.example_id not in seen_ids]
        by_length: Dict[int, List[SyntheticExample]] = {}
        for example in task_examples:
            by_length.setdefault(example.context_length, []).append(example)

        for length, examples in sorted(by_length.items()):
            batch_size = batch_size_for_length(batch_mapping, length, default=1)
            for start in range(0, len(examples), batch_size):
                batch = examples[start : start + batch_size]
                batch_rows = evaluate_batch(model, device, dtype_name, batch)
                for row in batch_rows:
                    append_jsonl(rows_path, row)
                    grouped_rows.setdefault(row["task_name"], []).append(row)
                    total_sequence_tokens += int(row["context_length"])

    if args.resume:
        # Reload full rows so summaries include previously written results.
        grouped_rows = {}
        with open(rows_path, "r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                grouped_rows.setdefault(row["task_name"], []).append(row)
                total_sequence_tokens += int(row["context_length"])

    elapsed = max(time.perf_counter() - global_start, 1.0e-6)
    summary = {
        "checkpoint": str(Path(args.checkpoint).resolve()),
        "eval_tag": args.eval_tag,
        "tasks": {},
        "throughput": {
            "sequence_tokens_per_sec": total_sequence_tokens / elapsed,
            "elapsed_sec": elapsed,
        },
    }

    for task_cfg in synthetic_cfg["tasks"]:
        task_name = str(task_cfg["name"])
        rows = grouped_rows.get(task_name, [])
        task_summary = {
            "overall": summarize_rows(rows),
            "by_context_length": {},
        }
        lengths = sorted({int(row["context_length"]) for row in rows})
        for length in lengths:
            length_rows = [row for row in rows if int(row["context_length"]) == length]
            task_summary["by_context_length"][str(length)] = summarize_rows(length_rows)
        summary["tasks"][task_name] = task_summary

    with open(output_dir / f"synthetic_{args.eval_tag}_summary.json", "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)


if __name__ == "__main__":
    main()
