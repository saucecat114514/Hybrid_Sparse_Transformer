from __future__ import annotations

import argparse
import csv
import json
from argparse import Namespace
from pathlib import Path

from run_full_chain_331_local5090 import FullChain331Local5090


MODELS = [
    {
        "key": "hybrid_w576_u02",
        "label": "Hybrid w576 u02",
        "experiment": "configs/experiments/hybrid_uniform10.yaml",
        "hidden": 576,
        "extra": ["sparse.global_sparsity=0.02"],
        "micro_batch_size": 1,
        "gradient_accumulation_steps": 4,
    },
    {
        "key": "hybrid_w576_u05",
        "label": "Hybrid w576 u05",
        "experiment": "configs/experiments/hybrid_uniform10.yaml",
        "hidden": 576,
        "extra": ["sparse.global_sparsity=0.05"],
        "micro_batch_size": 1,
        "gradient_accumulation_steps": 4,
    },
    {
        "key": "hybrid_w640_u02",
        "label": "Hybrid w640 u02",
        "experiment": "configs/experiments/hybrid_uniform10.yaml",
        "hidden": 640,
        "extra": ["sparse.global_sparsity=0.02"],
        "micro_batch_size": 1,
        "gradient_accumulation_steps": 4,
    },
    {
        "key": "hybrid_w640_u05",
        "label": "Hybrid w640 u05",
        "experiment": "configs/experiments/hybrid_uniform10.yaml",
        "hidden": 640,
        "extra": ["sparse.global_sparsity=0.05"],
        "micro_batch_size": 1,
        "gradient_accumulation_steps": 4,
    },
]

TASKS = ["passkey", "multi_needle"]
LENGTHS = [512, 1024, 2048, 4096]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Continue the C4 large-width supplement models to 4096 on a local RTX 5090."
    )
    parser.add_argument("--project-root", default="C:/Users/19723/OneDrive/study/Paper/Network_Sparsity")
    parser.add_argument("--conda-exe", default="D:/tools/Anaconda3/Scripts/conda.exe")
    parser.add_argument("--env-name", default="pytorch-cu128")
    parser.add_argument("--source-root", default="E:/Network_Sparsity/c4_large_width_supplement_20260405")
    parser.add_argument("--output-root", default="E:/Network_Sparsity/c4_large_width_supplement_4096_20260409")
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
        ppl_4096 = ppl_by_model[key]["lengths"]["4096"]
        synth_payload = synth_by_model[key]
        row = {
            "model": key,
            "label": label,
            "val_loss_4096": ppl_4096["val_loss"],
            "val_ppl_4096": ppl_4096["val_ppl"],
            "ppl_tokens_per_sec_4096": ppl_4096["tokens_per_sec"],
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

    write_csv(output_dir / "c4_large_width_supplement_4096_joint_table.csv", joint_rows)
    write_csv(output_dir / "c4_large_width_supplement_4096_synthetic_by_length.csv", by_length_rows)

    sorted_by_passkey = sorted(joint_rows, key=lambda x: x["passkey_answer_nll_mean"])
    sorted_by_multi = sorted(joint_rows, key=lambda x: x["multi_needle_answer_nll_mean"])
    payload = {
        "title": "C4 large-width supplement 4096 continuation",
        "models": [m["key"] for m in MODELS],
        "joint_table": joint_rows,
        "by_length": by_length_rows,
        "leaderboard": {
            "passkey": sorted_by_passkey,
            "multi_needle": sorted_by_multi,
        },
    }
    with open(output_dir / "c4_large_width_supplement_4096_summary.json", "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)

    lines = [
        "# C4 Large-Width Supplement 4096 Continuation",
        "",
        "| Model | Val loss @4096 | Passkey NLL | Multi-needle NLL | PPL tok/s @4096 | Synthetic tok/s |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in sorted_by_passkey:
        lines.append(
            "| "
            f"{row['label']} | "
            f"{row['val_loss_4096']:.4f} | "
            f"{row['passkey_answer_nll_mean']:.4f} | "
            f"{row['multi_needle_answer_nll_mean']:.4f} | "
            f"{row['ppl_tokens_per_sec_4096']:.1f} | "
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

    (output_dir / "c4_large_width_supplement_4096_findings.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    runner = build_runner(args)
    source_root = Path(args.source_root)
    project_root = runner.project_root
    runner.write_runtime_manifest()

    full_benchmark_config = project_root / "configs/benchmarks/long_context_formal_4096_full.yaml"
    full_benchmark_compute = project_root / "configs/benchmarks/local_5090_formal_4096_full.yaml"

    c4_overrides = runner.common_data_overrides(
        runner.c4_data,
        dataset_name="allenai/c4",
        dataset_config_name="en",
        text_column="text",
    )

    ppl_by_model: dict[str, dict] = {}
    synth_by_model: dict[str, dict] = {}

    for item in MODELS:
        source_stage2048 = source_root / "runs" / "c4_large_width_supp_seed1337" / item["key"] / "stage2048"
        if not source_stage2048.exists():
            raise FileNotFoundError(f"Missing source stage2048 directory: {source_stage2048}")

        output_stage4096 = runner.run_root / "c4_large_width_supp_4096_seed1337" / item["key"] / "stage4096"
        benchmark_dir = runner.benchmark_root / "c4_large_width_supp_4096_seed1337" / item["key"]

        runner.log(f"=== Running 4096 continuation: {item['key']} ===")
        source_checkpoint = source_stage2048 / "best.pt"
        if not source_checkpoint.exists():
            source_checkpoint = source_stage2048 / "latest.pt"
        if not source_checkpoint.exists():
            raise FileNotFoundError(f"Missing source checkpoint in {source_stage2048}")

        runner.train_run(
            experiment_config=project_root / item["experiment"],
            compute_config=runner.compute_long,
            output_dir=output_stage4096,
            seed=1337,
            num_layers=8,
            num_heads=8,
            hidden_size=item["hidden"],
            block_size=4096,
            max_steps=2500,
            warmup_steps=20,
            eval_interval=100,
            log_interval=25,
            save_interval=2500,
            micro_batch_size=item["micro_batch_size"],
            grad_accum=item["gradient_accumulation_steps"],
            position_encoding="rope",
            max_position_embeddings=4096,
            resume_from=source_checkpoint,
            eval_batches=10,
            extra_overrides=c4_overrides + item["extra"],
        )
        checkpoint = runner.resolve_checkpoint(output_stage4096)
        runner.ppl_sweep(
            checkpoint=checkpoint,
            output_dir=benchmark_dir,
            benchmark_config=full_benchmark_config,
            benchmark_compute=full_benchmark_compute,
            eval_tag="formal_4096",
        )
        runner.synthetic_benchmark(
            checkpoint=checkpoint,
            output_dir=benchmark_dir,
            benchmark_config=full_benchmark_config,
            benchmark_compute=full_benchmark_compute,
            eval_tag="formal_4096",
        )

        ppl_by_model[item["key"]] = load_json(benchmark_dir / "ppl_sweep_formal_4096.json")
        synth_by_model[item["key"]] = load_json(benchmark_dir / "synthetic_formal_4096_summary.json")

    analysis_dir = runner.analysis_root / "c4_large_width_supplement_4096"
    build_joint_summary(ppl_by_model, synth_by_model, analysis_dir)


if __name__ == "__main__":
    main()
