from __future__ import annotations

import argparse
import csv
import json
from argparse import Namespace
from pathlib import Path

from run_full_chain_331_local5090 import FullChain331Local5090


REPO_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_ROOT_DEFAULT = "E:/Network_Sparsity/high_sparsity_exploration_20260418/formula_matched_probe"
RESULTS_ROOT = REPO_ROOT / "results" / "paper_ready_5090_20260418_high_sparsity" / "formula_matched_probe"

BASELINE_BENCHMARK_ROOT = Path("E:/Network_Sparsity/full_chain_331_local5090_20260404/benchmarks")

COLORS = {
    "dense_ref": "#4C72B0",
    "gated_ref": "#55A868",
    "hybrid_u10_ref": "#8172B3",
    "hybrid_u30_ref": "#CCB974",
    "hybrid_w432_u30": "#C44E52",
    "hybrid_w448_u30": "#64B5CD",
    "hybrid_w464_u50": "#E17C05",
    "hybrid_w480_u50": "#937860",
    "hybrid_w592_u90": "#8C564B",
    "hybrid_w608_u90": "#17BECF",
}

SPECS = [
    {"key": "hybrid_w432_u30", "label": "Hybrid w432 u30", "hidden": 432, "sparsity": 0.30, "config": "configs/experiments/hybrid_uniform30.yaml"},
    {"key": "hybrid_w448_u30", "label": "Hybrid w448 u30", "hidden": 448, "sparsity": 0.30, "config": "configs/experiments/hybrid_uniform30.yaml"},
    {"key": "hybrid_w464_u50", "label": "Hybrid w464 u50", "hidden": 464, "sparsity": 0.50, "config": "configs/experiments/hybrid_uniform50.yaml"},
    {"key": "hybrid_w480_u50", "label": "Hybrid w480 u50", "hidden": 480, "sparsity": 0.50, "config": "configs/experiments/hybrid_uniform50.yaml"},
    {"key": "hybrid_w592_u90", "label": "Hybrid w592 u90", "hidden": 592, "sparsity": 0.90, "config": "configs/experiments/hybrid_uniform90.yaml"},
    {"key": "hybrid_w608_u90", "label": "Hybrid w608 u90", "hidden": 608, "sparsity": 0.90, "config": "configs/experiments/hybrid_uniform90.yaml"},
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run formula-matched high-sparsity TinyStories probes on a local RTX 5090.")
    parser.add_argument("--project-root", default=str(REPO_ROOT))
    parser.add_argument("--conda-exe", default="D:/tools/Anaconda3/Scripts/conda.exe")
    parser.add_argument("--env-name", default="pytorch-cu128")
    parser.add_argument("--output-root", default=OUTPUT_ROOT_DEFAULT)
    parser.add_argument("--tiny-data", default="E:/Network_Sparsity/data/tinystories")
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
        tiny_data=args.tiny_data,
        wikitext_data="E:/Network_Sparsity/data/wikitext103_raw",
        c4_data="E:/Network_Sparsity/data/c4_en_100m",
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
    if hidden_size <= 512:
        return {
            "stage256_micro_batch": 14,
            "stage1024_micro_batch": 7,
            "stage2048_micro_batch": 3,
            "stage256_grad_accum": 1,
            "stage1024_grad_accum": 2,
            "stage2048_grad_accum": 2,
        }
    if hidden_size <= 592:
        return {
            "stage256_micro_batch": 12,
            "stage1024_micro_batch": 6,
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


def baseline_groups() -> list[dict]:
    return [
        {
            "key": "dense_ref",
            "label": "Dense w400 (seed1337)",
            "color": COLORS["dense_ref"],
            "paths": [str(BASELINE_BENCHMARK_ROOT / "formal" / "seed1337" / "dense" / "ppl_sweep_formal_2048.json")],
        },
        {
            "key": "gated_ref",
            "label": "Gated w400 (seed1337)",
            "color": COLORS["gated_ref"],
            "paths": [str(BASELINE_BENCHMARK_ROOT / "formal" / "seed1337" / "gated" / "ppl_sweep_formal_2048.json")],
        },
        {
            "key": "hybrid_u10_ref",
            "label": "Hybrid w416 u10 (seed1337)",
            "color": COLORS["hybrid_u10_ref"],
            "paths": [str(BASELINE_BENCHMARK_ROOT / "hybrid_uniform10_candidate_seed1337" / "ppl_sweep_formal_2048.json")],
        },
        {
            "key": "hybrid_u30_ref",
            "label": "Hybrid w416 u30 (seed1337)",
            "color": COLORS["hybrid_u30_ref"],
            "paths": [str(BASELINE_BENCHMARK_ROOT / "hybrid_uniform30_candidate_seed1337" / "ppl_sweep_formal_2048.json")],
        },
    ]


def manifest_for(runner: FullChain331Local5090) -> dict:
    groups = baseline_groups()
    for spec in SPECS:
        groups.append(
            {
                "key": spec["key"],
                "label": spec["label"],
                "color": COLORS[spec["key"]],
                "paths": [str(runner.benchmark_root / "formula_probe_seed1337" / spec["key"] / "ppl_sweep_formal_2048.json")],
            }
        )
    pairwise = []
    for spec in SPECS:
        ref = "hybrid_u30_ref" if spec["sparsity"] == 0.30 else "hybrid_u10_ref"
        pairwise.append([spec["key"], ref])
        pairwise.append([spec["key"], "gated_ref"])
    return {
        "summary_name": "high_sparsity_formula_probe",
        "title": "TinyStories formula-matched high-sparsity probes",
        "plot_title": "TinyStories formula-matched probes (RoPE-2048, seed1337)",
        "lengths": [256, 512, 1024, 2048],
        "groups": groups,
        "pairwise": pairwise,
    }


def load_active_params(runner: FullChain331Local5090) -> dict[str, int]:
    mapping: dict[str, int] = {}
    for spec in SPECS:
        metrics_path = runner.run_root / "formula_probe_seed1337" / spec["key"] / "stage256" / "metrics.csv"
        if not metrics_path.exists():
            continue
        with open(metrics_path, "r", encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        if rows:
            mapping[spec["key"]] = int(float(rows[-1]["active_params"]))
    return mapping


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def write_findings(summary_dir: Path, active_params: dict[str, int]) -> None:
    rows_path = summary_dir / "high_sparsity_formula_probe_summary_rows.csv"
    rows = []
    with open(rows_path, "r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            if row["context_length"] == "2048":
                rows.append(row)
    rows.sort(key=lambda row: float(row["val_loss"]))

    refs = {row["group"]: float(row["val_loss"]) for row in rows if row["group"].endswith("_ref")}
    out_rows = []
    lines = [
        "# Formula-matched high-sparsity findings",
        "",
        "## 2048 ranking",
        "",
    ]
    for idx, row in enumerate(rows, start=1):
        key = row["group"]
        loss = float(row["val_loss"])
        if key in active_params:
            ref_key = "hybrid_u30_ref" if "_u30" in key else "hybrid_u10_ref"
            delta_ref = loss - refs[ref_key]
            out_rows.append(
                {
                    "group": key,
                    "label": row["label"],
                    "active_params": active_params[key],
                    "val_loss_2048": loss,
                    "delta_vs_formula_ref": delta_ref,
                    "ref_group": ref_key,
                }
            )
            lines.append(
                f"{idx}. `{row['label']}`: val_loss={loss:.4f}, active_params={active_params[key] / 1e6:.3f}M, "
                f"delta_vs_{ref_key}={delta_ref:+.4f}"
            )
        else:
            lines.append(f"{idx}. `{row['label']}`: val_loss={loss:.4f}")
    write_csv(summary_dir / "high_sparsity_formula_probe_active_budget.csv", out_rows)
    (summary_dir / "high_sparsity_formula_probe_findings.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def archive_outputs(summary_dir: Path) -> None:
    RESULTS_ROOT.mkdir(parents=True, exist_ok=True)
    for name in [
        "high_sparsity_formula_probe_summary.json",
        "high_sparsity_formula_probe_summary_rows.csv",
        "high_sparsity_formula_probe_active_budget.csv",
        "high_sparsity_formula_probe_findings.md",
        "fig_high_sparsity_formula_probe_summary_val_loss.png",
    ]:
        source = summary_dir / name
        if source.exists():
            (RESULTS_ROOT / name).write_bytes(source.read_bytes())


def main() -> None:
    args = parse_args()
    runner = build_runner(args)
    runner.write_runtime_manifest()

    tiny_overrides = runner.common_data_overrides(Path(args.tiny_data))
    for spec in SPECS:
        runner.log(f"=== Formula-matched probe: {spec['key']} ===")
        stage_root = runner.run_root / "formula_probe_seed1337" / spec["key"]
        benchmark_dir = runner.benchmark_root / "formula_probe_seed1337" / spec["key"]
        runner.run_rope_chain(
            stage256_dir=stage_root / "stage256",
            stage1024_dir=stage_root / "stage1024",
            stage2048_dir=stage_root / "stage2048",
            benchmark_dir=benchmark_dir,
            experiment_config=runner.project_root / spec["config"],
            seed=1337,
            hidden_size=spec["hidden"],
            data_overrides=tiny_overrides,
            extra_overrides=[f"sparse.global_sparsity={spec['sparsity']:.2f}"],
            stage256_steps=400,
            stage1024_steps=700,
            stage2048_steps=900,
            stage256_warmup=100,
            stage1024_warmup=30,
            stage2048_warmup=20,
            stage256_eval_interval=100,
            stage1024_eval_interval=100,
            stage2048_eval_interval=100,
            stage256_log_interval=100,
            stage1024_log_interval=50,
            stage2048_log_interval=50,
            **width_schedule(spec["hidden"]),
        )

    summary_dir = runner.analysis_root / "high_sparsity_formula_probe"
    manifest = manifest_for(runner)
    runner.run_summary_manifest("high_sparsity_formula_probe", manifest, summary_dir)
    write_findings(summary_dir, load_active_params(runner))
    archive_outputs(summary_dir)


if __name__ == "__main__":
    main()
