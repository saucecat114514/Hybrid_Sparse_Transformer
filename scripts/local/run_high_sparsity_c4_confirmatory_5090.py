from __future__ import annotations

import argparse
import csv
import json
from argparse import Namespace
from pathlib import Path

from run_full_chain_331_local5090 import FullChain331Local5090


REPO_ROOT = Path(__file__).resolve().parents[2]
PROJECT_RESULTS_ROOT = REPO_ROOT / "results" / "paper_ready_5090_20260418_high_sparsity"
SCREEN_SUMMARY_DEFAULT = PROJECT_RESULTS_ROOT / "tinystories_screen" / "high_sparsity_tinystories_summary_rows.csv"

COLORS = {
    "dense_w512_ref": "#4C72B0",
    "gated_w512_ref": "#55A868",
    "hybrid_w544_u05_ref": "#C44E52",
    "hybrid_w544_u10_ref": "#8172B3",
    "hybrid_w544_u15_ref": "#CCB974",
    "hybrid_w576_u02_ref": "#64B5CD",
    "hybrid_w416_u50": "#E17C05",
    "hybrid_w512_u50": "#937860",
    "hybrid_w576_u90": "#DA8BC3",
    "hybrid_w608_u90": "#8C564B",
    "hybrid_w640_u90": "#17BECF",
}

ALL_SPECS = {
    "hybrid_w416_u50": {"key": "hybrid_w416_u50", "label": "Hybrid w416 u50", "hidden": 416, "sparsity": 0.50, "config": "configs/experiments/hybrid_uniform50.yaml"},
    "hybrid_w448_u50": {"key": "hybrid_w448_u50", "label": "Hybrid w448 u50", "hidden": 448, "sparsity": 0.50, "config": "configs/experiments/hybrid_uniform50.yaml"},
    "hybrid_w480_u50": {"key": "hybrid_w480_u50", "label": "Hybrid w480 u50", "hidden": 480, "sparsity": 0.50, "config": "configs/experiments/hybrid_uniform50.yaml"},
    "hybrid_w512_u50": {"key": "hybrid_w512_u50", "label": "Hybrid w512 u50", "hidden": 512, "sparsity": 0.50, "config": "configs/experiments/hybrid_uniform50.yaml"},
    "hybrid_w416_u90": {"key": "hybrid_w416_u90", "label": "Hybrid w416 u90", "hidden": 416, "sparsity": 0.90, "config": "configs/experiments/hybrid_uniform90.yaml"},
    "hybrid_w576_u90": {"key": "hybrid_w576_u90", "label": "Hybrid w576 u90", "hidden": 576, "sparsity": 0.90, "config": "configs/experiments/hybrid_uniform90.yaml"},
    "hybrid_w608_u90": {"key": "hybrid_w608_u90", "label": "Hybrid w608 u90", "hidden": 608, "sparsity": 0.90, "config": "configs/experiments/hybrid_uniform90.yaml"},
    "hybrid_w640_u90": {"key": "hybrid_w640_u90", "label": "Hybrid w640 u90", "hidden": 640, "sparsity": 0.90, "config": "configs/experiments/hybrid_uniform90.yaml"},
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run C4 confirmatory follow-ups for promoted high-sparsity TinyStories candidates.")
    parser.add_argument("--project-root", default=str(REPO_ROOT))
    parser.add_argument("--conda-exe", default="D:/tools/Anaconda3/Scripts/conda.exe")
    parser.add_argument("--env-name", default="pytorch-cu128")
    parser.add_argument("--output-root", default="E:/Network_Sparsity/high_sparsity_exploration_20260418/c4_confirmatory")
    parser.add_argument("--screen-summary", default=str(SCREEN_SUMMARY_DEFAULT))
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
    if hidden_size <= 512:
        return {
            "stage256_micro_batch": 16,
            "stage1024_micro_batch": 8,
            "stage2048_micro_batch": 4,
            "stage256_grad_accum": 1,
            "stage1024_grad_accum": 2,
            "stage2048_grad_accum": 2,
        }
    if hidden_size <= 576:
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


def load_promoted_specs(path: Path) -> list[dict]:
    rows = []
    with open(path, "r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            if row["group"] not in ALL_SPECS:
                continue
            if row["context_length"] != "2048":
                continue
            rows.append({"key": row["group"], "val_loss": float(row["val_loss"])})
    if not rows:
        raise FileNotFoundError(f"No high-sparsity screening rows found in {path}")

    promoted = []
    for sparsity in [0.50, 0.90]:
        bucket = [row for row in rows if abs(ALL_SPECS[row["key"]]["sparsity"] - sparsity) < 1e-9]
        bucket.sort(key=lambda item: item["val_loss"])
        promoted.extend(bucket[:2])
    promoted_specs = [ALL_SPECS[item["key"]] for item in promoted]
    if not promoted_specs:
        raise RuntimeError("No promoted C4 candidates selected from TinyStories screening.")
    return promoted_specs


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def make_manifest(runner: FullChain331Local5090, promoted_specs: list[dict]) -> dict:
    reference_root = Path("E:/Network_Sparsity/full_chain_331_local5090_20260404/benchmarks")
    supplement_root = Path("E:/Network_Sparsity/c4_large_width_supplement_20260405/benchmarks")
    groups = [
        {"key": "dense_w512_ref", "label": "Dense w512", "color": COLORS["dense_w512_ref"], "paths": [str(reference_root / "c4_large_width_seed1337" / "dense_w512" / "ppl_sweep_formal_2048.json")]},
        {"key": "gated_w512_ref", "label": "Gated w512", "color": COLORS["gated_w512_ref"], "paths": [str(reference_root / "c4_large_width_seed1337" / "gated_w512" / "ppl_sweep_formal_2048.json")]},
        {"key": "hybrid_w544_u05_ref", "label": "Hybrid w544 u05", "color": COLORS["hybrid_w544_u05_ref"], "paths": [str(reference_root / "c4_large_width_seed1337" / "hybrid_w544_u05" / "ppl_sweep_formal_2048.json")]},
        {"key": "hybrid_w544_u10_ref", "label": "Hybrid w544 u10", "color": COLORS["hybrid_w544_u10_ref"], "paths": [str(reference_root / "c4_large_width_seed1337" / "hybrid_w544_u10" / "ppl_sweep_formal_2048.json")]},
        {"key": "hybrid_w544_u15_ref", "label": "Hybrid w544 u15", "color": COLORS["hybrid_w544_u15_ref"], "paths": [str(reference_root / "c4_large_width_seed1337" / "hybrid_w544_u15" / "ppl_sweep_formal_2048.json")]},
        {"key": "hybrid_w576_u02_ref", "label": "Hybrid w576 u02", "color": COLORS["hybrid_w576_u02_ref"], "paths": [str(supplement_root / "c4_large_width_supp_seed1337" / "hybrid_w576_u02" / "ppl_sweep_formal_2048.json")]},
    ]
    pairwise = []
    for spec in promoted_specs:
        groups.append(
            {
                "key": spec["key"],
                "label": spec["label"],
                "color": COLORS.get(spec["key"], "#000000"),
                "paths": [str(runner.benchmark_root / "high_sparsity_c4_seed1337" / spec["key"] / "ppl_sweep_formal_2048.json")],
            }
        )
        pairwise.append([spec["key"], "hybrid_w544_u05_ref"])
        pairwise.append([spec["key"], "hybrid_w576_u02_ref"])
    return {
        "summary_name": "high_sparsity_c4_summary",
        "title": "C4 high-sparsity Hybrid confirmatory sweep",
        "plot_title": "C4 high-sparsity confirmatory sweep (RoPE-2048, seed1337)",
        "lengths": [256, 512, 1024, 2048],
        "groups": groups,
        "pairwise": pairwise,
    }


def archive_summary(runner: FullChain331Local5090, summary_dir: Path) -> None:
    target = PROJECT_RESULTS_ROOT / "c4_confirmatory"
    target.mkdir(parents=True, exist_ok=True)
    for name in [
        "high_sparsity_c4_summary.json",
        "high_sparsity_c4_summary_rows.csv",
        "fig_high_sparsity_c4_summary_val_loss.png",
        "high_sparsity_c4_findings.md",
        "high_sparsity_c4_grid.json",
    ]:
        source = summary_dir / name
        if source.exists():
            (target / source.name).write_bytes(source.read_bytes())


def write_findings(summary_json: Path, output_path: Path) -> None:
    summary = json.loads(summary_json.read_text(encoding="utf-8"))
    rows_2048 = []
    for key, payload in summary["groups"].items():
        if key.endswith("_ref"):
            continue
        length_payload = payload["lengths"]["2048"]
        rows_2048.append((payload["label"], float(length_payload["val_loss"]["mean"])))
    rows_2048.sort(key=lambda item: item[1])
    lines = [
        "# C4 high-sparsity confirmatory findings",
        "",
        "## Candidate ranking @2048",
        "",
    ]
    for rank, (label, score) in enumerate(rows_2048, start=1):
        lines.append(f"{rank}. `{label}`: val_loss={score:.4f}")
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    runner = build_runner(args)
    runner.write_runtime_manifest()

    promoted_specs = load_promoted_specs(Path(args.screen_summary))
    write_json(
        runner.analysis_root / "high_sparsity_c4_grid.json",
        {
            "title": "C4 promoted high-sparsity grid",
            "promoted_specs": promoted_specs,
            "selection_source": str(Path(args.screen_summary)),
        },
    )

    c4_overrides = runner.common_data_overrides(
        Path(args.c4_data),
        dataset_name="allenai/c4",
        dataset_config_name="en",
        text_column="text",
    )

    for spec in promoted_specs:
        schedule = width_schedule(spec["hidden"])
        stage_root = runner.run_root / "high_sparsity_c4_seed1337" / spec["key"]
        benchmark_dir = runner.benchmark_root / "high_sparsity_c4_seed1337" / spec["key"]
        runner.log(f"=== High-sparsity C4 confirmatory: {spec['key']} ===")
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
            **schedule,
        )

    summary_dir = runner.analysis_root / "high_sparsity_c4_confirmatory"
    manifest = make_manifest(runner, promoted_specs)
    runner.run_summary_manifest("high_sparsity_c4", manifest, summary_dir)
    write_findings(summary_dir / "high_sparsity_c4_summary.json", summary_dir / "high_sparsity_c4_findings.md")
    archive_summary(runner, summary_dir)


if __name__ == "__main__":
    main()
