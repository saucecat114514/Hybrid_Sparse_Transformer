from __future__ import annotations

import argparse
import csv
import json
from argparse import Namespace
from pathlib import Path

from run_full_chain_331_local5090 import FullChain331Local5090


REPO_ROOT = Path(__file__).resolve().parents[2]
PROJECT_RESULTS_ROOT = REPO_ROOT / "results" / "paper_ready_5090_20260418_high_sparsity"
C4_SUMMARY_DEFAULT = PROJECT_RESULTS_ROOT / "c4_confirmatory" / "high_sparsity_c4_summary_rows.csv"

SPEC_LOOKUP = {
    "hybrid_w416_u50": {"key": "hybrid_w416_u50", "label": "Hybrid w416 u50", "hidden": 416, "sparsity": 0.50, "config": "configs/experiments/hybrid_uniform50.yaml"},
    "hybrid_w448_u50": {"key": "hybrid_w448_u50", "label": "Hybrid w448 u50", "hidden": 448, "sparsity": 0.50, "config": "configs/experiments/hybrid_uniform50.yaml"},
    "hybrid_w480_u50": {"key": "hybrid_w480_u50", "label": "Hybrid w480 u50", "hidden": 480, "sparsity": 0.50, "config": "configs/experiments/hybrid_uniform50.yaml"},
    "hybrid_w512_u50": {"key": "hybrid_w512_u50", "label": "Hybrid w512 u50", "hidden": 512, "sparsity": 0.50, "config": "configs/experiments/hybrid_uniform50.yaml"},
    "hybrid_w416_u90": {"key": "hybrid_w416_u90", "label": "Hybrid w416 u90", "hidden": 416, "sparsity": 0.90, "config": "configs/experiments/hybrid_uniform90.yaml"},
    "hybrid_w576_u90": {"key": "hybrid_w576_u90", "label": "Hybrid w576 u90", "hidden": 576, "sparsity": 0.90, "config": "configs/experiments/hybrid_uniform90.yaml"},
    "hybrid_w608_u90": {"key": "hybrid_w608_u90", "label": "Hybrid w608 u90", "hidden": 608, "sparsity": 0.90, "config": "configs/experiments/hybrid_uniform90.yaml"},
    "hybrid_w640_u90": {"key": "hybrid_w640_u90", "label": "Hybrid w640 u90", "hidden": 640, "sparsity": 0.90, "config": "configs/experiments/hybrid_uniform90.yaml"},
}

TASKS = ["passkey", "multi_needle"]
LENGTHS = [512, 1024, 2048, 4096]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Promote high-sparsity C4 candidates to 4096 + retrieval.")
    parser.add_argument("--project-root", default=str(REPO_ROOT))
    parser.add_argument("--conda-exe", default="D:/tools/Anaconda3/Scripts/conda.exe")
    parser.add_argument("--env-name", default="pytorch-cu128")
    parser.add_argument("--source-root", default="E:/Network_Sparsity/high_sparsity_exploration_20260418/c4_confirmatory")
    parser.add_argument("--output-root", default="E:/Network_Sparsity/high_sparsity_exploration_20260418/c4_4096_promotion")
    parser.add_argument("--c4-summary", default=str(C4_SUMMARY_DEFAULT))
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


def promoted_specs(summary_path: Path) -> list[dict]:
    rows = []
    with open(summary_path, "r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            if row["context_length"] != "2048":
                continue
            rows.append(row)
    lookup = {row["group"]: float(row["val_loss"]) for row in rows}
    ref_u05 = lookup.get("hybrid_w544_u05_ref")
    ref_u02 = lookup.get("hybrid_w576_u02_ref")
    if ref_u05 is None or ref_u02 is None:
        raise RuntimeError("C4 summary is missing reference rows needed for 4096 promotion.")

    selected = []
    for key, score in lookup.items():
        if key not in SPEC_LOOKUP:
            continue
        if score < ref_u05 or score <= ref_u02 + 0.02:
            selected.append(SPEC_LOOKUP[key])
    return selected


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def build_joint_summary(specs: list[dict], ppl_by_model: dict[str, dict], synth_by_model: dict[str, dict], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    joint_rows: list[dict] = []
    by_length_rows: list[dict] = []
    for spec in specs:
        key = spec["key"]
        ppl_4096 = ppl_by_model[key]["lengths"]["4096"]
        synth_payload = synth_by_model[key]
        row = {
            "model": key,
            "label": spec["label"],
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
                payload = synth_payload["tasks"][task]["by_context_length"][str(length)]
                by_length_rows.append(
                    {
                        "model": key,
                        "label": spec["label"],
                        "task": task,
                        "context_length": length,
                        "answer_nll_mean": payload["answer_nll_mean"],
                        "token_accuracy_mean": payload["token_accuracy_mean"],
                        "answer_nll_std": payload["answer_nll_std"],
                    }
                )
        joint_rows.append(row)

    joint_rows.sort(key=lambda row: row["val_loss_4096"])
    write_csv(output_dir / "high_sparsity_c4_4096_joint_table.csv", joint_rows)
    write_csv(output_dir / "high_sparsity_c4_4096_synthetic_by_length.csv", by_length_rows)
    payload = {
        "title": "High-sparsity C4 4096 continuation",
        "joint_table": joint_rows,
        "by_length": by_length_rows,
    }
    (output_dir / "high_sparsity_c4_4096_summary.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")


def main() -> None:
    args = parse_args()
    specs = promoted_specs(Path(args.c4_summary))
    if not specs:
        print("No high-sparsity candidates met the 4096 promotion threshold.")
        return

    runner = build_runner(args)
    runner.write_runtime_manifest()
    source_root = Path(args.source_root)
    c4_overrides = runner.common_data_overrides(
        Path(args.c4_data),
        dataset_name="allenai/c4",
        dataset_config_name="en",
        text_column="text",
    )
    full_benchmark_config = runner.project_root / "configs/benchmarks/long_context_formal_4096_full.yaml"
    full_benchmark_compute = runner.project_root / "configs/benchmarks/local_5090_formal_4096_full.yaml"

    ppl_by_model: dict[str, dict] = {}
    synth_by_model: dict[str, dict] = {}

    for spec in specs:
        source_stage2048 = source_root / "runs" / "high_sparsity_c4_seed1337" / spec["key"] / "stage2048"
        output_stage4096 = runner.run_root / "high_sparsity_c4_4096_seed1337" / spec["key"] / "stage4096"
        benchmark_dir = runner.benchmark_root / "high_sparsity_c4_4096_seed1337" / spec["key"]
        checkpoint = source_stage2048 / "best.pt"
        if not checkpoint.exists():
            checkpoint = source_stage2048 / "latest.pt"
        if not checkpoint.exists():
            raise FileNotFoundError(f"Missing stage2048 checkpoint for {spec['key']} in {source_stage2048}")

        runner.train_run(
            experiment_config=runner.project_root / spec["config"],
            compute_config=runner.compute_long,
            output_dir=output_stage4096,
            seed=1337,
            num_layers=8,
            num_heads=8,
            hidden_size=spec["hidden"],
            block_size=4096,
            max_steps=2500,
            warmup_steps=20,
            eval_interval=100,
            log_interval=25,
            save_interval=2500,
            micro_batch_size=1 if spec["hidden"] <= 576 else 1,
            grad_accum=4 if spec["hidden"] <= 576 else 6,
            position_encoding="rope",
            max_position_embeddings=4096,
            resume_from=checkpoint,
            eval_batches=10,
            extra_overrides=c4_overrides + [f"sparse.global_sparsity={spec['sparsity']:.2f}"],
        )
        promoted_checkpoint = runner.resolve_checkpoint(output_stage4096)
        runner.ppl_sweep(
            checkpoint=promoted_checkpoint,
            output_dir=benchmark_dir,
            benchmark_config=full_benchmark_config,
            benchmark_compute=full_benchmark_compute,
            eval_tag="formal_4096",
        )
        runner.synthetic_benchmark(
            checkpoint=promoted_checkpoint,
            output_dir=benchmark_dir,
            benchmark_config=full_benchmark_config,
            benchmark_compute=full_benchmark_compute,
            eval_tag="formal_4096",
        )
        ppl_by_model[spec["key"]] = json.loads((benchmark_dir / "ppl_sweep_formal_4096.json").read_text(encoding="utf-8"))
        synth_by_model[spec["key"]] = json.loads((benchmark_dir / "synthetic_formal_4096_summary.json").read_text(encoding="utf-8"))

    output_dir = PROJECT_RESULTS_ROOT / "c4_4096_promotion"
    build_joint_summary(specs, ppl_by_model, synth_by_model, output_dir)


if __name__ == "__main__":
    main()
