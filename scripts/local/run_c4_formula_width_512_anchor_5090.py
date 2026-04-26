from __future__ import annotations

import argparse
import csv
import json
from argparse import Namespace
from pathlib import Path

from run_full_chain_331_local5090 import FullChain331Local5090


RUN_MODELS = [
    {
        "key": "hybrid_w528_u05",
        "label": "Hybrid w528 u05",
        "experiment": "configs/experiments/hybrid_uniform10.yaml",
        "hidden": 528,
        "sparsity": 0.05,
        "formula_target_width": 519.9,
        "extra": ["sparse.global_sparsity=0.05"],
    },
    {
        "key": "hybrid_w528_u10",
        "label": "Hybrid w528 u10",
        "experiment": "configs/experiments/hybrid_uniform10.yaml",
        "hidden": 528,
        "sparsity": 0.10,
        "formula_target_width": 528.3,
        "extra": ["sparse.global_sparsity=0.10"],
    },
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run C4 512-anchor formula-width hybrids (u05/u10) on a local RTX 5090."
    )
    parser.add_argument("--project-root", default="C:/Users/19723/OneDrive/study/Paper/Network_Sparsity")
    parser.add_argument("--conda-exe", default="D:/tools/Anaconda3/Scripts/conda.exe")
    parser.add_argument("--env-name", default="pytorch-cu128")
    parser.add_argument("--output-root", default="E:/Network_Sparsity/c4_formula_width_512_anchor_20260419")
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


def build_summary(ppl_by_model: dict[str, dict], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    by_length: list[dict] = []
    for item in RUN_MODELS:
        payload = ppl_by_model[item["key"]]
        row = {
            "model": item["key"],
            "label": item["label"],
            "hidden": item["hidden"],
            "sparsity": item["sparsity"],
            "formula_target_width": item["formula_target_width"],
            "chosen_width": item["hidden"],
        }
        for length, metrics in payload["lengths"].items():
            row[f"val_loss_{length}"] = metrics["val_loss"]
            row[f"val_ppl_{length}"] = metrics["val_ppl"]
            row[f"tokens_per_sec_{length}"] = metrics["tokens_per_sec"]
            by_length.append(
                {
                    "model": item["key"],
                    "label": item["label"],
                    "hidden": item["hidden"],
                    "sparsity": item["sparsity"],
                    "context_length": int(length),
                    "val_loss": metrics["val_loss"],
                    "val_ppl": metrics["val_ppl"],
                    "tokens_per_sec": metrics["tokens_per_sec"],
                    "sink_mass": metrics.get("sink_mass", ""),
                    "attn_entropy": metrics.get("attn_entropy", ""),
                    "gate_mean": metrics.get("gate_mean", ""),
                    "gate_std": metrics.get("gate_std", ""),
                }
            )
        rows.append(row)

    write_csv(output_dir / "c4_formula_width_512_anchor_summary.csv", rows)
    write_csv(output_dir / "c4_formula_width_512_anchor_by_length.csv", by_length)
    with open(output_dir / "c4_formula_width_512_anchor_summary.json", "w", encoding="utf-8") as handle:
        json.dump({"rows": rows, "by_length": by_length}, handle, indent=2)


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

    for item in RUN_MODELS:
        base = runner.run_root / "c4_formula_width_512_anchor_seed1337" / item["key"]
        benchmark_dir = runner.benchmark_root / "c4_formula_width_512_anchor_seed1337" / item["key"]
        runner.log(f"=== Running 512-anchor formula-width model: {item['key']} ===")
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
            run_synthetic=False,
            benchmark_config=runner.benchmark_config_2048,
            benchmark_compute=runner.benchmark_compute_2048,
        )
        ppl_by_model[item["key"]] = load_json(benchmark_dir / "ppl_sweep_formal_2048.json")

    analysis_dir = runner.analysis_root / "c4_formula_width_512_anchor"
    build_summary(ppl_by_model, analysis_dir)
    print(str(analysis_dir / "c4_formula_width_512_anchor_summary.csv"))


if __name__ == "__main__":
    main()
