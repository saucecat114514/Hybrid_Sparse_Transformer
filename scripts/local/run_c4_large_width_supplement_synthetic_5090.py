from __future__ import annotations

import argparse
import csv
import json
from argparse import Namespace
from pathlib import Path

from run_full_chain_331_local5090 import FullChain331Local5090


SUPPLEMENT_MODELS = [
    {"key": "hybrid_w576_u02", "label": "Hybrid w576 u02"},
    {"key": "hybrid_w576_u05", "label": "Hybrid w576 u05"},
    {"key": "hybrid_w640_u02", "label": "Hybrid w640 u02"},
    {"key": "hybrid_w640_u05", "label": "Hybrid w640 u05"},
]

TASKS = ["passkey", "multi_needle"]
LENGTHS = [256, 512, 1024, 2048]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run synthetic long-context benchmarks for the C4 width supplement.")
    parser.add_argument("--project-root", default="C:/Users/19723/OneDrive/study/Paper/Network_Sparsity")
    parser.add_argument("--conda-exe", default="D:/tools/Anaconda3/Scripts/conda.exe")
    parser.add_argument("--env-name", default="pytorch-cu128")
    parser.add_argument("--output-root", default="E:/Network_Sparsity/c4_large_width_supplement_20260405")
    parser.add_argument("--c4-data", default="E:/Network_Sparsity/data/c4_en_100m")
    parser.add_argument("--force-eval", action="store_true")
    return parser.parse_args()


def build_runner(args: argparse.Namespace) -> FullChain331Local5090:
    project_root = Path(args.project_root)
    namespace = Namespace(
        conda_exe=args.conda_exe,
        env_name=args.env_name,
        project_root=str(project_root),
        base_config="configs/base.yaml",
        compute_stage256="configs/compute/local_5090_stage256.yaml",
        compute_long="configs/compute/local_5090_longctx.yaml",
        benchmark_config_2048="configs/benchmarks/long_context_formal.yaml",
        benchmark_compute_2048="configs/benchmarks/local_5090_formal.yaml",
        benchmark_config_4096="configs/benchmarks/long_context_formal_4096.yaml",
        benchmark_compute_4096="configs/benchmarks/local_5090_formal_4096.yaml",
        tiny_data="E:/Network_Sparsity/data/tinystories",
        wikitext_data="E:/Network_Sparsity/data/wikitext103_raw",
        c4_data=args.c4_data,
        output_root=args.output_root,
        docx_path=str(project_root / "Full_Chain_4-5.docx"),
        resume_checkpoint_root=str(project_root / "saved_results/full_chain_331_local5090_20260405/resume_checkpoints"),
        phases=["all"],
        force_train=False,
        force_eval=args.force_eval,
    )
    return FullChain331Local5090(namespace)


def load_json(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def summarize_results(summary_by_model: dict[str, dict], ppl_by_model: dict[str, dict], output_dir: Path) -> None:
    overall_rows: list[dict] = []
    length_rows: list[dict] = []
    joint_rows: list[dict] = []

    for model in SUPPLEMENT_MODELS:
        key = model["key"]
        label = model["label"]
        payload = summary_by_model[key]
        ppl_payload = ppl_by_model[key]["lengths"]["2048"]
        throughput = payload["throughput"]
        joint_row = {
            "model": key,
            "label": label,
            "val_loss_2048": ppl_payload["val_loss"],
            "val_ppl_2048": ppl_payload["val_ppl"],
            "ppl_tokens_per_sec_2048": ppl_payload["tokens_per_sec"],
            "synthetic_sequence_tokens_per_sec": throughput["sequence_tokens_per_sec"],
        }
        for task in TASKS:
            overall = payload["tasks"][task]["overall"]
            overall_rows.append(
                {
                    "model": key,
                    "label": label,
                    "task": task,
                    "num_examples": overall["num_examples"],
                    "exact_match_mean": overall["exact_match_mean"],
                    "token_accuracy_mean": overall["token_accuracy_mean"],
                    "answer_nll_mean": overall["answer_nll_mean"],
                    "answer_nll_std": overall["answer_nll_std"],
                    "sequence_tokens_per_sec": throughput["sequence_tokens_per_sec"],
                    "elapsed_sec": throughput["elapsed_sec"],
                }
            )
            joint_row[f"{task}_answer_nll_mean"] = overall["answer_nll_mean"]
            joint_row[f"{task}_token_accuracy_mean"] = overall["token_accuracy_mean"]
            for length in LENGTHS:
                length_payload = payload["tasks"][task]["by_context_length"][str(length)]
                length_rows.append(
                    {
                        "model": key,
                        "label": label,
                        "task": task,
                        "context_length": length,
                        "num_examples": length_payload["num_examples"],
                        "exact_match_mean": length_payload["exact_match_mean"],
                        "token_accuracy_mean": length_payload["token_accuracy_mean"],
                        "answer_nll_mean": length_payload["answer_nll_mean"],
                        "answer_nll_std": length_payload["answer_nll_std"],
                    }
                )
        joint_rows.append(joint_row)

    output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(output_dir / "c4_large_width_supplement_synthetic_overall.csv", overall_rows)
    write_csv(output_dir / "c4_large_width_supplement_synthetic_by_length.csv", length_rows)
    write_csv(output_dir / "c4_large_width_supplement_joint_table.csv", joint_rows)

    leaderboard: dict[str, list[dict]] = {}
    for task in TASKS:
        task_rows = [row for row in overall_rows if row["task"] == task]
        leaderboard[task] = sorted(task_rows, key=lambda item: item["answer_nll_mean"])

    summary_payload = {
        "title": "C4 width supplement synthetic benchmark",
        "models": [item["key"] for item in SUPPLEMENT_MODELS],
        "tasks": TASKS,
        "lengths": LENGTHS,
        "overall": overall_rows,
        "by_length": length_rows,
        "joint_table": joint_rows,
        "leaderboard": leaderboard,
    }
    with open(output_dir / "c4_large_width_supplement_synthetic_summary.json", "w", encoding="utf-8") as handle:
        json.dump(summary_payload, handle, indent=2)

    lines = [
        "# C4 Width Supplement Synthetic Benchmark",
        "",
        "## Overall ranking by answer NLL",
    ]
    lines.extend(
        [
            "",
            "## Joint table",
            "",
            "| Model | Val loss @2048 | Passkey NLL | Multi-needle NLL | PPL tok/s @2048 | Synthetic tok/s |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in sorted(joint_rows, key=lambda item: item["passkey_answer_nll_mean"]):
        lines.append(
            "| "
            f"{row['label']} | "
            f"{row['val_loss_2048']:.4f} | "
            f"{row['passkey_answer_nll_mean']:.4f} | "
            f"{row['multi_needle_answer_nll_mean']:.4f} | "
            f"{row['ppl_tokens_per_sec_2048']:.1f} | "
            f"{row['synthetic_sequence_tokens_per_sec']:.1f} |"
        )

    for task in TASKS:
        lines.append("")
        lines.append(f"### {task}")
        for rank, row in enumerate(leaderboard[task], start=1):
            lines.append(
                f"{rank}. `{row['label']}`: answer_nll={row['answer_nll_mean']:.4f}, "
                f"token_acc={row['token_accuracy_mean']:.4f}, "
                f"throughput={row['sequence_tokens_per_sec']:.1f} seq_tokens/s"
            )

    lines.extend(
        [
            "",
            "## Best model by context length",
        ]
    )
    for task in TASKS:
        lines.append("")
        lines.append(f"### {task}")
        for length in LENGTHS:
            task_length_rows = [
                row for row in length_rows if row["task"] == task and int(row["context_length"]) == length
            ]
            best = min(task_length_rows, key=lambda item: item["answer_nll_mean"])
            lines.append(
                f"- L={length}: `{best['label']}` with answer_nll={best['answer_nll_mean']:.4f} "
                f"and token_acc={best['token_accuracy_mean']:.4f}"
            )

    (output_dir / "c4_large_width_supplement_synthetic_findings.md").write_text(
        "\n".join(lines),
        encoding="utf-8",
    )


def main() -> None:
    args = parse_args()
    runner = build_runner(args)

    summary_by_model: dict[str, dict] = {}
    ppl_by_model: dict[str, dict] = {}
    for model in SUPPLEMENT_MODELS:
        key = model["key"]
        checkpoint = (
            runner.run_root
            / "c4_large_width_supp_seed1337"
            / key
            / "stage2048"
            / "best.pt"
        )
        if not checkpoint.exists():
            raise FileNotFoundError(f"Missing checkpoint: {checkpoint}")
        benchmark_dir = runner.benchmark_root / "c4_large_width_supp_seed1337" / key
        runner.log(f"=== Synthetic benchmark: {key} ===")
        runner.synthetic_benchmark(
            checkpoint=checkpoint,
            output_dir=benchmark_dir,
            benchmark_config=runner.benchmark_config_2048,
            benchmark_compute=runner.benchmark_compute_2048,
            eval_tag="formal_2048",
        )
        ppl_by_model[key] = load_json(benchmark_dir / "ppl_sweep_formal_2048.json")
        summary_path = benchmark_dir / "synthetic_formal_2048_summary.json"
        summary_by_model[key] = load_json(summary_path)

    analysis_dir = runner.analysis_root / "c4_large_width_supplement_synthetic"
    summarize_results(summary_by_model, ppl_by_model, analysis_dir)


if __name__ == "__main__":
    main()
