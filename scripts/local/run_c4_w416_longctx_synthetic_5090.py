from __future__ import annotations

import argparse
import csv
import json
from argparse import Namespace
from pathlib import Path

from run_full_chain_331_local5090 import FullChain331Local5090


BASE_MODELS = [
    {"key": "dense", "label": "Dense"},
    {"key": "gated", "label": "Gated-only"},
    {"key": "hybrid_fair400", "label": "Hybrid fair400"},
]

W416_MODEL = {
    "key": "hybrid_w416",
    "label": "Hybrid w416",
    "experiment": "configs/experiments/hybrid_uniform10.yaml",
    "hidden": 416,
    "extra": [],
}

TASKS = ["passkey", "multi_needle"]
LENGTHS_2048 = [256, 512, 1024, 2048]
LENGTHS_4096 = [512, 1024, 2048, 4096]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Add Hybrid w416 long-context synthetic results on local RTX 5090 and merge with the core C4 fair400 suite."
    )
    parser.add_argument("--project-root", default="C:/Users/19723/OneDrive/study/Paper/Network_Sparsity")
    parser.add_argument("--conda-exe", default="D:/tools/Anaconda3/Scripts/conda.exe")
    parser.add_argument("--env-name", default="pytorch-cu128")
    parser.add_argument("--base-suite-root", default="E:/Network_Sparsity/c4_fair400_longctx_synthetic_20260409")
    parser.add_argument("--output-root", default="E:/Network_Sparsity/c4_w416_longctx_synthetic_20260409")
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


def collect_stage_rows(
    *,
    model_order: list[dict],
    lengths: list[int],
    ppl_lookup: dict[str, dict],
    synth_lookup: dict[str, dict],
    stage_label: str,
) -> tuple[list[dict], list[dict]]:
    joint_rows: list[dict] = []
    by_length_rows: list[dict] = []
    target_length = lengths[-1]
    for item in model_order:
        key = item["key"]
        label = item["label"]
        ppl_target = ppl_lookup[key]["lengths"][str(target_length)]
        synth_payload = synth_lookup[key]
        row = {
            "stage": stage_label,
            "model": key,
            "label": label,
            f"val_loss_{target_length}": ppl_target["val_loss"],
            f"val_ppl_{target_length}": ppl_target["val_ppl"],
            f"ppl_tokens_per_sec_{target_length}": ppl_target["tokens_per_sec"],
            "synthetic_sequence_tokens_per_sec": synth_payload["throughput"]["sequence_tokens_per_sec"],
        }
        for task in TASKS:
            overall = synth_payload["tasks"][task]["overall"]
            row[f"{task}_answer_nll_mean"] = overall["answer_nll_mean"]
            row[f"{task}_token_accuracy_mean"] = overall["token_accuracy_mean"]
            for length in lengths:
                length_payload = synth_payload["tasks"][task]["by_context_length"][str(length)]
                by_length_rows.append(
                    {
                        "stage": stage_label,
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
    return joint_rows, by_length_rows


def build_summary(
    *,
    ppl_2048: dict[str, dict],
    synth_2048: dict[str, dict],
    ppl_4096: dict[str, dict],
    synth_4096: dict[str, dict],
    output_dir: Path,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    model_order = BASE_MODELS + [{"key": W416_MODEL["key"], "label": W416_MODEL["label"]}]

    joint_2048, by_length_2048 = collect_stage_rows(
        model_order=model_order,
        lengths=LENGTHS_2048,
        ppl_lookup=ppl_2048,
        synth_lookup=synth_2048,
        stage_label="2048",
    )
    joint_4096, by_length_4096 = collect_stage_rows(
        model_order=model_order,
        lengths=LENGTHS_4096,
        ppl_lookup=ppl_4096,
        synth_lookup=synth_4096,
        stage_label="4096",
    )

    write_csv(output_dir / "c4_w416_longctx_2048_joint_table.csv", joint_2048)
    write_csv(output_dir / "c4_w416_longctx_4096_joint_table.csv", joint_4096)
    write_csv(output_dir / "c4_w416_longctx_synthetic_by_length.csv", by_length_2048 + by_length_4096)

    payload = {
        "title": "C4 long-context suite with Hybrid w416",
        "models": [item["key"] for item in model_order],
        "joint_2048": joint_2048,
        "joint_4096": joint_4096,
        "by_length": by_length_2048 + by_length_4096,
        "leaderboard": {
            "2048_passkey": sorted(joint_2048, key=lambda x: x["passkey_answer_nll_mean"]),
            "2048_multi_needle": sorted(joint_2048, key=lambda x: x["multi_needle_answer_nll_mean"]),
            "4096_passkey": sorted(joint_4096, key=lambda x: x["passkey_answer_nll_mean"]),
            "4096_multi_needle": sorted(joint_4096, key=lambda x: x["multi_needle_answer_nll_mean"]),
        },
    }
    with open(output_dir / "c4_w416_longctx_summary.json", "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)

    r2048p = payload["leaderboard"]["2048_passkey"]
    r2048m = payload["leaderboard"]["2048_multi_needle"]
    r4096p = payload["leaderboard"]["4096_passkey"]
    r4096m = payload["leaderboard"]["4096_multi_needle"]

    lines = [
        "# C4 Long-Context Suite With Hybrid w416",
        "",
        "## 2048 confirm",
        "",
        "| Model | Val loss @2048 | Passkey NLL | Multi-needle NLL | PPL tok/s @2048 | Synthetic tok/s |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in sorted(joint_2048, key=lambda x: x["val_loss_2048"]):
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
            "## 4096 continuation",
            "",
            "| Model | Val loss @4096 | Passkey NLL | Multi-needle NLL | PPL tok/s @4096 | Synthetic tok/s |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in sorted(joint_4096, key=lambda x: x["val_loss_4096"]):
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
            "### 2048 passkey",
        ]
    )
    for rank, row in enumerate(r2048p, start=1):
        lines.append(f"{rank}. `{row['label']}`: answer_nll={row['passkey_answer_nll_mean']:.4f}")
    lines.append("")
    lines.append("### 2048 multi_needle")
    for rank, row in enumerate(r2048m, start=1):
        lines.append(f"{rank}. `{row['label']}`: answer_nll={row['multi_needle_answer_nll_mean']:.4f}")
    lines.append("")
    lines.append("### 4096 passkey")
    for rank, row in enumerate(r4096p, start=1):
        lines.append(f"{rank}. `{row['label']}`: answer_nll={row['passkey_answer_nll_mean']:.4f}")
    lines.append("")
    lines.append("### 4096 multi_needle")
    for rank, row in enumerate(r4096m, start=1):
        lines.append(f"{rank}. `{row['label']}`: answer_nll={row['multi_needle_answer_nll_mean']:.4f}")

    (output_dir / "c4_w416_longctx_findings.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    runner = build_runner(args)
    runner.write_runtime_manifest()
    project_root = runner.project_root
    base_suite_root = Path(args.base_suite_root)

    c4_overrides = runner.common_data_overrides(
        runner.c4_data,
        dataset_name="allenai/c4",
        dataset_config_name="en",
        text_column="text",
    )
    benchmark_4096_config = project_root / "configs/benchmarks/long_context_formal_4096_full.yaml"
    benchmark_4096_compute = project_root / "configs/benchmarks/local_5090_formal_4096_full.yaml"

    ppl_2048: dict[str, dict] = {}
    synth_2048: dict[str, dict] = {}
    ppl_4096: dict[str, dict] = {}
    synth_4096: dict[str, dict] = {}

    for item in BASE_MODELS:
        key = item["key"]
        base_bench_root = base_suite_root / "benchmarks"
        ppl_2048[key] = load_json(base_bench_root / "c4_confirm_seed1337" / key / "ppl_sweep_formal_2048.json")
        synth_2048[key] = load_json(base_bench_root / "c4_confirm_seed1337" / key / "synthetic_formal_2048_summary.json")
        ppl_4096[key] = load_json(base_bench_root / "c4_4096_confirm_seed1337" / key / "ppl_sweep_formal_4096.json")
        synth_4096[key] = load_json(base_bench_root / "c4_4096_confirm_seed1337" / key / "synthetic_formal_4096_summary.json")

    base = runner.run_root / "c4_confirm_seed1337" / W416_MODEL["key"]
    benchmark_2048_dir = runner.benchmark_root / "c4_confirm_seed1337" / W416_MODEL["key"]
    runner.log(f"=== Running C4 2048 confirm: {W416_MODEL['key']} ===")
    paths = runner.run_rope_chain(
        stage256_dir=base / "stage256",
        stage1024_dir=base / "stage1024",
        stage2048_dir=base / "stage2048",
        benchmark_dir=benchmark_2048_dir,
        experiment_config=project_root / W416_MODEL["experiment"],
        seed=1337,
        hidden_size=W416_MODEL["hidden"],
        data_overrides=c4_overrides,
        extra_overrides=W416_MODEL["extra"],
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
        run_synthetic=True,
    )

    stage2048_checkpoint = paths["checkpoint"]
    ppl_2048[W416_MODEL["key"]] = load_json(benchmark_2048_dir / "ppl_sweep_formal_2048.json")
    synth_2048[W416_MODEL["key"]] = load_json(benchmark_2048_dir / "synthetic_formal_2048_summary.json")

    stage4096_dir = runner.run_root / "c4_4096_confirm_seed1337" / W416_MODEL["key"] / "stage4096"
    benchmark_4096_dir = runner.benchmark_root / "c4_4096_confirm_seed1337" / W416_MODEL["key"]
    runner.log(f"=== Running C4 4096 continuation: {W416_MODEL['key']} ===")
    runner.train_run(
        experiment_config=project_root / W416_MODEL["experiment"],
        compute_config=runner.compute_long,
        output_dir=stage4096_dir,
        seed=1337,
        num_layers=8,
        num_heads=8,
        hidden_size=W416_MODEL["hidden"],
        block_size=4096,
        max_steps=2500,
        warmup_steps=20,
        eval_interval=100,
        log_interval=25,
        save_interval=2500,
        micro_batch_size=2,
        grad_accum=2,
        position_encoding="rope",
        max_position_embeddings=4096,
        resume_from=stage2048_checkpoint,
        eval_batches=10,
        extra_overrides=c4_overrides + W416_MODEL["extra"],
    )
    stage4096_checkpoint = runner.resolve_checkpoint(stage4096_dir)
    runner.ppl_sweep(
        checkpoint=stage4096_checkpoint,
        output_dir=benchmark_4096_dir,
        benchmark_config=benchmark_4096_config,
        benchmark_compute=benchmark_4096_compute,
        eval_tag="formal_4096",
    )
    runner.synthetic_benchmark(
        checkpoint=stage4096_checkpoint,
        output_dir=benchmark_4096_dir,
        benchmark_config=benchmark_4096_config,
        benchmark_compute=benchmark_4096_compute,
        eval_tag="formal_4096",
    )

    ppl_4096[W416_MODEL["key"]] = load_json(benchmark_4096_dir / "ppl_sweep_formal_4096.json")
    synth_4096[W416_MODEL["key"]] = load_json(benchmark_4096_dir / "synthetic_formal_4096_summary.json")

    analysis_dir = runner.analysis_root / "c4_w416_longctx"
    build_summary(
        ppl_2048=ppl_2048,
        synth_2048=synth_2048,
        ppl_4096=ppl_4096,
        synth_4096=synth_4096,
        output_dir=analysis_dir,
    )


if __name__ == "__main__":
    main()
