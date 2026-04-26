from __future__ import annotations

import argparse
import csv
import json
from argparse import Namespace
from pathlib import Path

from run_full_chain_331_local5090 import FullChain331Local5090


MODELS = [
    {
        "key": "dense_w512",
        "label": "Dense w512",
        "experiment": "configs/experiments/dense.yaml",
        "hidden": 512,
        "extra": [],
    },
    {
        "key": "gated_w512",
        "label": "Gated w512",
        "experiment": "configs/experiments/gated.yaml",
        "hidden": 512,
        "extra": [],
    },
    {
        "key": "hybrid_w544_u05",
        "label": "Hybrid w544 u05",
        "experiment": "configs/experiments/hybrid_uniform10.yaml",
        "hidden": 544,
        "extra": ["sparse.global_sparsity=0.05"],
    },
]

TASKS = ["passkey", "multi_needle"]
LENGTHS = [256, 512, 1024, 2048]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the C4 large-width triplet with PPL + synthetic on a local RTX 5090.")
    parser.add_argument("--project-root", default="C:/Users/19723/OneDrive/study/Paper/Network_Sparsity")
    parser.add_argument("--conda-exe", default="D:/tools/Anaconda3/Scripts/conda.exe")
    parser.add_argument("--env-name", default="pytorch-cu128")
    parser.add_argument("--output-root", default="E:/Network_Sparsity/c4_large_width_triplet_20260409")
    parser.add_argument("--c4-data", default="E:/Network_Sparsity/data/c4_en_100m")
    parser.add_argument("--force-train", action="store_true")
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
        force_train=args.force_train,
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


def build_joint_summary(ppl_by_model: dict[str, dict], synth_by_model: dict[str, dict], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    joint_rows: list[dict] = []
    by_length_rows: list[dict] = []
    for item in MODELS:
        key = item["key"]
        label = item["label"]
        ppl_2048 = ppl_by_model[key]["lengths"]["2048"]
        synth_payload = synth_by_model[key]
        row = {
            "model": key,
            "label": label,
            "val_loss_2048": ppl_2048["val_loss"],
            "val_ppl_2048": ppl_2048["val_ppl"],
            "ppl_tokens_per_sec_2048": ppl_2048["tokens_per_sec"],
            "synthetic_sequence_tokens_per_sec": synth_payload["throughput"]["sequence_tokens_per_sec"],
        }
        for task in TASKS:
            overall = synth_payload["tasks"][task]["overall"]
            row[f"{task}_answer_nll_mean"] = overall["answer_nll_mean"]
            row[f"{task}_token_accuracy_mean"] = overall["token_accuracy_mean"]
            for length in LENGTHS:
                length_payload = synth_payload["tasks"][task]["by_context_length"][str(length)]
                by_length_rows.append(
                    {
                        "model": key,
                        "label": label,
                        "task": task,
                        "context_length": length,
                        "answer_nll_mean": length_payload["answer_nll_mean"],
                        "token_accuracy_mean": length_payload["token_accuracy_mean"],
                        "answer_nll_std": length_payload["answer_nll_std"],
                    }
                )
        joint_rows.append(row)

    write_csv(output_dir / "c4_large_width_triplet_joint_table.csv", joint_rows)
    write_csv(output_dir / "c4_large_width_triplet_synthetic_by_length.csv", by_length_rows)

    sorted_by_passkey = sorted(joint_rows, key=lambda x: x["passkey_answer_nll_mean"])
    sorted_by_multi = sorted(joint_rows, key=lambda x: x["multi_needle_answer_nll_mean"])
    payload = {
        "title": "C4 large-width triplet with synthetic retrieval",
        "models": [m["key"] for m in MODELS],
        "joint_table": joint_rows,
        "by_length": by_length_rows,
        "leaderboard": {
            "passkey": sorted_by_passkey,
            "multi_needle": sorted_by_multi,
        },
    }
    with open(output_dir / "c4_large_width_triplet_summary.json", "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)

    lines = [
        "# C4 Large-Width Triplet",
        "",
        "| Model | Val loss @2048 | Passkey NLL | Multi-needle NLL | PPL tok/s @2048 | Synthetic tok/s |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in sorted_by_passkey:
        lines.append(
            "| "
            f"{row['label']} | "
            f"{row['val_loss_2048']:.4f} | "
            f"{row['passkey_answer_nll_mean']:.4f} | "
            f"{row['multi_needle_answer_nll_mean']:.4f} | "
            f"{row['ppl_tokens_per_sec_2048']:.1f} | "
            f"{row['synthetic_sequence_tokens_per_sec']:.1f} |"
        )
    lines.extend(
        [
            "",
            "## Rankings",
            "",
            "### Passkey",
        ]
    )
    for rank, row in enumerate(sorted_by_passkey, start=1):
        lines.append(f"{rank}. `{row['label']}`: answer_nll={row['passkey_answer_nll_mean']:.4f}")
    lines.append("")
    lines.append("### Multi-needle")
    for rank, row in enumerate(sorted_by_multi, start=1):
        lines.append(f"{rank}. `{row['label']}`: answer_nll={row['multi_needle_answer_nll_mean']:.4f}")

    (output_dir / "c4_large_width_triplet_findings.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    runner = build_runner(args)
    runner.write_runtime_manifest()

    c4_overrides = runner.common_data_overrides(
        runner.c4_data,
        dataset_name="allenai/c4",
        dataset_config_name="en",
        text_column="text",
    )

    ppl_by_model: dict[str, dict] = {}
    synth_by_model: dict[str, dict] = {}

    for item in MODELS:
        base = runner.run_root / "c4_large_width_seed1337" / item["key"]
        benchmark_dir = runner.benchmark_root / "c4_large_width_seed1337" / item["key"]
        runner.log(f"=== Running triplet model: {item['key']} ===")
        runner.run_rope_chain(
            stage256_dir=base / "stage256",
            stage1024_dir=base / "stage1024",
            stage2048_dir=base / "stage2048",
            benchmark_dir=benchmark_dir,
            experiment_config=runner.project_root / item["experiment"],
            seed=1337,
            hidden_size=item["hidden"],
            data_overrides=c4_overrides,
            extra_overrides=item["extra"],
            stage256_steps=1200,
            stage1024_steps=1800,
            stage2048_steps=2200,
            stage256_warmup=200,
            stage1024_warmup=50,
            stage2048_warmup=30,
            stage256_eval_interval=200,
            stage1024_eval_interval=200,
            stage2048_eval_interval=200,
            stage256_log_interval=50,
            stage1024_log_interval=50,
            stage2048_log_interval=50,
            eval_tag="formal_2048",
            run_benchmark=True,
            run_synthetic=True,
            benchmark_config=runner.benchmark_config_2048,
            benchmark_compute=runner.benchmark_compute_2048,
        )
        ppl_by_model[item["key"]] = load_json(benchmark_dir / "ppl_sweep_formal_2048.json")
        synth_by_model[item["key"]] = load_json(benchmark_dir / "synthetic_formal_2048_summary.json")

    analysis_dir = runner.analysis_root / "c4_large_width_triplet"
    build_joint_summary(ppl_by_model, synth_by_model, analysis_dir)


if __name__ == "__main__":
    main()
