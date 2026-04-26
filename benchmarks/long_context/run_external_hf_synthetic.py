from __future__ import annotations

import argparse
import collections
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
from transformers import AutoModelForCausalLM, AutoTokenizer

from benchmarks.long_context.common import append_jsonl, batch_size_for_length, load_benchmark_config, load_seen_example_ids
from benchmarks.long_context.run_synthetic_benchmark import build_examples, summarize_rows
from benchmarks.long_context.synthetic import SyntheticBenchmarkBuilder, SyntheticExample


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the formal synthetic long-context benchmark on a Hugging Face causal LM.")
    parser.add_argument("--model-name", required=True)
    parser.add_argument("--benchmark-config", default="configs/benchmarks/long_context_formal_4096.yaml")
    parser.add_argument("--compute-config", default=None)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--eval-tag", default="default")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dtype", default="fp16", choices=["fp16", "bf16", "fp32"])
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


def evaluate_batch(
    model,
    device: torch.device,
    dtype_name: str,
    examples: List[SyntheticExample],
) -> List[Dict[str, object]]:
    sequences = torch.tensor([example.sequence_ids for example in examples], dtype=torch.long, device=device)
    idx = sequences[:, :-1]
    with torch.inference_mode():
        with autocast_context(device, dtype_name):
            outputs = model(input_ids=idx, use_cache=False)
            logits = outputs.logits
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


def main() -> None:
    args = parse_args()
    benchmark_config = load_benchmark_config(args.benchmark_config, args.compute_config)
    synthetic_cfg = benchmark_config["synthetic"]
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))
    model, tokenizer = load_hf_model(args.model_name, device, args.dtype, args.attn_implementation)
    builder = SyntheticBenchmarkBuilder(tokenizer)

    rows_path = output_dir / f"synthetic_{args.eval_tag}_rows.jsonl"
    seen_ids = load_seen_example_ids(rows_path) if args.resume else set()
    batch_mapping = benchmark_config.get("compute", {}).get("synthetic_batch_size_by_length", {})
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
                batch_rows = evaluate_batch(model, device, args.dtype, batch)
                for row in batch_rows:
                    append_jsonl(rows_path, row)
                    grouped_rows.setdefault(row["task_name"], []).append(row)
                    total_sequence_tokens += int(row["context_length"])

    if args.resume:
        grouped_rows = {}
        total_sequence_tokens = 0
        deduped_by_example_id: dict[str, Dict[str, object]] = {}
        with open(rows_path, "r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                deduped_by_example_id[str(row["example_id"])] = row
        for row in deduped_by_example_id.values():
            grouped_rows.setdefault(row["task_name"], []).append(row)
            total_sequence_tokens += int(row["context_length"])

    elapsed = max(time.perf_counter() - global_start, 1.0e-6)
    summary = {
        "model_name": args.model_name,
        "tokenizer_name": getattr(tokenizer, "name_or_path", tokenizer.__class__.__name__),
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

    duplicate_counter = collections.Counter()
    with open(rows_path, "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            duplicate_counter.update([str(row["example_id"])])
    duplicates = int(sum(count - 1 for count in duplicate_counter.values() if count > 1))
    if duplicates:
        summary["dedup_note"] = {
            "duplicates_ignored_in_summary": duplicates,
            "unique_examples": len(duplicate_counter),
        }
        with open(output_dir / f"synthetic_{args.eval_tag}_summary.json", "w", encoding="utf-8") as handle:
            json.dump(summary, handle, indent=2)


if __name__ == "__main__":
    main()
