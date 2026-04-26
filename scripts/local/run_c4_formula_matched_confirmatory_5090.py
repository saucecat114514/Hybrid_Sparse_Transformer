from __future__ import annotations

import argparse
import csv
import json
from argparse import Namespace
from pathlib import Path

from run_full_chain_331_local5090 import FullChain331Local5090


REPO_ROOT = Path(__file__).resolve().parents[2]
RESULTS_ROOT = REPO_ROOT / "results" / "paper_ready_5090_20260419_c4_formula_matched"

SPECS = [
    {"key": "hybrid_w432_u30", "label": "Hybrid w432 u30", "hidden": 432, "sparsity": 0.30, "config": "configs/experiments/hybrid_uniform30.yaml"},
    {"key": "hybrid_w464_u50", "label": "Hybrid w464 u50", "hidden": 464, "sparsity": 0.50, "config": "configs/experiments/hybrid_uniform50.yaml"},
    {"key": "hybrid_w592_u90", "label": "Hybrid w592 u90", "hidden": 592, "sparsity": 0.90, "config": "configs/experiments/hybrid_uniform90.yaml"},
    {"key": "hybrid_w448_u30", "label": "Hybrid w448 u30", "hidden": 448, "sparsity": 0.30, "config": "configs/experiments/hybrid_uniform30.yaml"},
]

REFERENCE_ROWS = [
    ("dense_w512_ref", "Dense w512", Path("E:/Network_Sparsity/full_chain_331_local5090_20260404/benchmarks/c4_large_width_seed1337/dense_w512/ppl_sweep_formal_2048.json")),
    ("gated_w512_ref", "Gated w512", Path("E:/Network_Sparsity/full_chain_331_local5090_20260404/benchmarks/c4_large_width_seed1337/gated_w512/ppl_sweep_formal_2048.json")),
    ("hybrid_w544_u05_ref", "Hybrid w544 u05", Path("E:/Network_Sparsity/full_chain_331_local5090_20260404/benchmarks/c4_large_width_seed1337/hybrid_w544_u05/ppl_sweep_formal_2048.json")),
    ("hybrid_w544_u10_ref", "Hybrid w544 u10", Path("E:/Network_Sparsity/full_chain_331_local5090_20260404/benchmarks/c4_large_width_seed1337/hybrid_w544_u10/ppl_sweep_formal_2048.json")),
    ("hybrid_w544_u15_ref", "Hybrid w544 u15", Path("E:/Network_Sparsity/full_chain_331_local5090_20260404/benchmarks/c4_large_width_seed1337/hybrid_w544_u15/ppl_sweep_formal_2048.json")),
    (
        "hybrid_w576_u02_ref",
        "Hybrid w576 u02",
        Path("C:/Users/19723/OneDrive/study/Paper/Network_Sparsity/saved_results/c4_large_width_supplement_20260405/benchmarks/c4_large_width_supp_seed1337/hybrid_w576_u02/ppl_sweep_formal_2048.json"),
    ),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run C4 confirmatory sweeps for formula-matched high-sparsity candidates.")
    parser.add_argument("--project-root", default=str(REPO_ROOT))
    parser.add_argument("--conda-exe", default="D:/tools/Anaconda3/Scripts/conda.exe")
    parser.add_argument("--env-name", default="pytorch-cu128")
    parser.add_argument("--output-root", default="E:/Network_Sparsity/c4_formula_matched_confirmatory_20260419")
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


def width_schedule(hidden_size: int) -> dict[str, int]:
    if hidden_size <= 448:
        return {
            "stage256_micro_batch": 16,
            "stage1024_micro_batch": 8,
            "stage2048_micro_batch": 4,
            "stage256_grad_accum": 1,
            "stage1024_grad_accum": 2,
            "stage2048_grad_accum": 2,
        }
    if hidden_size <= 544:
        return {
            "stage256_micro_batch": 14,
            "stage1024_micro_batch": 7,
            "stage2048_micro_batch": 3,
            "stage256_grad_accum": 1,
            "stage1024_grad_accum": 2,
            "stage2048_grad_accum": 2,
        }
    return {
        "stage256_micro_batch": 10,
        "stage1024_micro_batch": 5,
        "stage2048_micro_batch": 2,
        "stage256_grad_accum": 1,
        "stage1024_grad_accum": 2,
        "stage2048_grad_accum": 4,
    }


def read_active_params(metrics_path: Path) -> int:
    with open(metrics_path, "r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    return int(float(rows[-1]["active_params"]))


def load_ppl_row(label: str, key: str, json_path: Path, active_params: int | None = None) -> dict:
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    length = payload["lengths"]["2048"]
    return {
        "group": key,
        "label": label,
        "context_length": 2048,
        "val_loss": float(length["val_loss"]),
        "val_ppl": float(length["val_ppl"]),
        "tokens_per_sec": float(length["tokens_per_sec"]),
        "sink_mass": float(length.get("sink_mass", 0.0)),
        "attn_entropy": float(length.get("attn_entropy", 0.0)),
        "gate_mean": float(length.get("gate_mean", 0.0)),
        "gate_std": float(length.get("gate_std", 0.0)),
        "active_params": active_params,
        "source_path": str(json_path),
    }


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def main() -> None:
    args = parse_args()
    runner = build_runner(args)
    runner.write_runtime_manifest()

    c4_overrides = runner.common_data_overrides(
        Path(args.c4_data),
        dataset_name="allenai/c4",
        dataset_config_name="en",
        text_column="text",
    )

    rows: list[dict] = []
    for key, label, path in REFERENCE_ROWS:
        rows.append(load_ppl_row(label, key, path))

    for spec in SPECS:
        runner.log(f"=== C4 formula-matched confirmatory: {spec['key']} ===")
        stage_root = runner.run_root / "formula_c4_seed1337" / spec["key"]
        benchmark_dir = runner.benchmark_root / "formula_c4_seed1337" / spec["key"]
        runner.run_rope_chain(
            stage256_dir=stage_root / "stage256",
            stage1024_dir=stage_root / "stage1024",
            stage2048_dir=stage_root / "stage2048",
            benchmark_dir=benchmark_dir,
            experiment_config=runner.project_root / spec["config"],
            seed=1337,
            hidden_size=spec["hidden"],
            data_overrides=c4_overrides,
            extra_overrides=[f"sparse.global_sparsity={spec['sparsity']:.2f}"],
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
            **width_schedule(spec["hidden"]),
        )
        ppl_json = benchmark_dir / "ppl_sweep_formal_2048.json"
        active = read_active_params(stage_root / "stage256" / "metrics.csv")
        rows.append(load_ppl_row(spec["label"], spec["key"], ppl_json, active))

    rows.sort(key=lambda row: row["val_loss"])
    analysis_dir = runner.analysis_root / "c4_formula_matched_confirmatory"
    analysis_dir.mkdir(parents=True, exist_ok=True)
    write_csv(analysis_dir / "c4_formula_matched_confirmatory_2048.csv", rows)

    findings = [
        "# C4 formula-matched confirmatory",
        "",
        "| Rank | Model | Active Params (M) | Val loss@2048 | Delta vs w576 u02 |",
        "| ---: | --- | ---: | ---: | ---: |",
    ]
    ref_u02 = next(row for row in rows if row["group"] == "hybrid_w576_u02_ref")
    for idx, row in enumerate(rows, start=1):
        active_m = "" if row["active_params"] is None else f"{row['active_params'] / 1e6:.3f}"
        findings.append(
            f"| {idx} | {row['label']} | {active_m} | {row['val_loss']:.4f} | {row['val_loss'] - ref_u02['val_loss']:+.4f} |"
        )
    (analysis_dir / "c4_formula_matched_confirmatory_findings.md").write_text("\n".join(findings) + "\n", encoding="utf-8")

    RESULTS_ROOT.mkdir(parents=True, exist_ok=True)
    for name in ["c4_formula_matched_confirmatory_2048.csv", "c4_formula_matched_confirmatory_findings.md"]:
        source = analysis_dir / name
        (RESULTS_ROOT / name).write_bytes(source.read_bytes())


if __name__ == "__main__":
    main()
