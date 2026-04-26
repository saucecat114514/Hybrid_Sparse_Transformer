from __future__ import annotations

import argparse
import json
from argparse import Namespace
from pathlib import Path

from run_full_chain_331_local5090 import FullChain331Local5090


REPO_ROOT = Path(__file__).resolve().parents[2]
PROJECT_RESULTS_ROOT = REPO_ROOT / "results" / "paper_ready_5090_20260418_high_sparsity"

COLORS = {
    "dense_ref": "#4C72B0",
    "gated_ref": "#55A868",
    "hybrid_u10_ref": "#8172B3",
    "hybrid_u30_ref": "#CCB974",
    "hybrid_w416_u50": "#C44E52",
    "hybrid_w416_u90": "#64B5CD",
    "hybrid_w448_u50": "#8C8C8C",
    "hybrid_w480_u50": "#E17C05",
    "hybrid_w512_u50": "#937860",
    "hybrid_w576_u90": "#DA8BC3",
    "hybrid_w608_u90": "#8C564B",
    "hybrid_w640_u90": "#17BECF",
}

SPECS = [
    {"key": "hybrid_w416_u50", "label": "Hybrid w416 u50", "hidden": 416, "sparsity": 0.50, "config": "configs/experiments/hybrid_uniform50.yaml"},
    {"key": "hybrid_w416_u90", "label": "Hybrid w416 u90", "hidden": 416, "sparsity": 0.90, "config": "configs/experiments/hybrid_uniform90.yaml"},
    {"key": "hybrid_w448_u50", "label": "Hybrid w448 u50", "hidden": 448, "sparsity": 0.50, "config": "configs/experiments/hybrid_uniform50.yaml"},
    {"key": "hybrid_w480_u50", "label": "Hybrid w480 u50", "hidden": 480, "sparsity": 0.50, "config": "configs/experiments/hybrid_uniform50.yaml"},
    {"key": "hybrid_w512_u50", "label": "Hybrid w512 u50", "hidden": 512, "sparsity": 0.50, "config": "configs/experiments/hybrid_uniform50.yaml"},
    {"key": "hybrid_w576_u90", "label": "Hybrid w576 u90", "hidden": 576, "sparsity": 0.90, "config": "configs/experiments/hybrid_uniform90.yaml"},
    {"key": "hybrid_w608_u90", "label": "Hybrid w608 u90", "hidden": 608, "sparsity": 0.90, "config": "configs/experiments/hybrid_uniform90.yaml"},
    {"key": "hybrid_w640_u90", "label": "Hybrid w640 u90", "hidden": 640, "sparsity": 0.90, "config": "configs/experiments/hybrid_uniform90.yaml"},
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run TinyStories high-sparsity Hybrid screening on a local RTX 5090.")
    parser.add_argument("--project-root", default=str(REPO_ROOT))
    parser.add_argument("--conda-exe", default="D:/tools/Anaconda3/Scripts/conda.exe")
    parser.add_argument("--env-name", default="pytorch-cu128")
    parser.add_argument("--output-root", default="E:/Network_Sparsity/high_sparsity_exploration_20260418/tinystories_screen")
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


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def baseline_group_paths(benchmark_root: Path) -> list[dict]:
    return [
        {
            "key": "dense_ref",
            "label": "Dense w400 (seed1337)",
            "color": COLORS["dense_ref"],
            "paths": [str(benchmark_root / "formal" / "seed1337" / "dense" / "ppl_sweep_formal_2048.json")],
        },
        {
            "key": "gated_ref",
            "label": "Gated w400 (seed1337)",
            "color": COLORS["gated_ref"],
            "paths": [str(benchmark_root / "formal" / "seed1337" / "gated" / "ppl_sweep_formal_2048.json")],
        },
        {
            "key": "hybrid_u10_ref",
            "label": "Hybrid w416 u10 (seed1337)",
            "color": COLORS["hybrid_u10_ref"],
            "paths": [str(benchmark_root / "hybrid_uniform10_candidate_seed1337" / "ppl_sweep_formal_2048.json")],
        },
        {
            "key": "hybrid_u30_ref",
            "label": "Hybrid w416 u30 (seed1337)",
            "color": COLORS["hybrid_u30_ref"],
            "paths": [str(benchmark_root / "hybrid_uniform30_candidate_seed1337" / "ppl_sweep_formal_2048.json")],
        },
    ]


def candidate_group_paths(runner: FullChain331Local5090) -> list[dict]:
    groups = []
    for spec in SPECS:
        groups.append(
            {
                "key": spec["key"],
                "label": spec["label"],
                "color": COLORS[spec["key"]],
                "paths": [str(runner.benchmark_root / "high_sparsity_screen_seed1337" / spec["key"] / "ppl_sweep_formal_2048.json")],
            }
        )
    return groups


def make_manifest(runner: FullChain331Local5090) -> dict:
    groups = baseline_group_paths(Path("E:/Network_Sparsity/full_chain_331_local5090_20260404/benchmarks"))
    groups.extend(candidate_group_paths(runner))
    pairwise = []
    for spec in SPECS:
        pairwise.append([spec["key"], "hybrid_u10_ref"])
        pairwise.append([spec["key"], "hybrid_u30_ref"])
        pairwise.append([spec["key"], "gated_ref"])
    return {
        "summary_name": "high_sparsity_tinystories_summary",
        "title": "TinyStories high-sparsity Hybrid screening",
        "plot_title": "TinyStories high-sparsity screening (RoPE-2048, seed1337)",
        "lengths": [256, 512, 1024, 2048],
        "groups": groups,
        "pairwise": pairwise,
    }


def archive_summary(runner: FullChain331Local5090, summary_dir: Path) -> None:
    target = PROJECT_RESULTS_ROOT / "tinystories_screen"
    target.mkdir(parents=True, exist_ok=True)
    for name in [
        "high_sparsity_tinystories_summary.json",
        "high_sparsity_tinystories_summary_rows.csv",
        "fig_high_sparsity_tinystories_summary_val_loss.png",
        "high_sparsity_tinystories_findings.md",
        "high_sparsity_tinystories_grid.json",
    ]:
        source = summary_dir / name if (summary_dir / name).exists() else runner.analysis_root / name
        if source.exists():
            (target / source.name).write_bytes(source.read_bytes())


def write_findings(summary_json: Path, output_path: Path) -> None:
    summary = json.loads(summary_json.read_text(encoding="utf-8"))
    rows_2048 = []
    for key, payload in summary["groups"].items():
        length_payload = payload["lengths"]["2048"]
        rows_2048.append((key, payload["label"], float(length_payload["val_loss"]["mean"])))
    rows_2048.sort(key=lambda item: item[2])
    lines = [
        "# TinyStories high-sparsity screening findings",
        "",
        "## 2048 ranking",
        "",
    ]
    for rank, (_, label, score) in enumerate(rows_2048, start=1):
        lines.append(f"{rank}. `{label}`: val_loss={score:.4f}")
    lines.extend(["", "## Sparsity buckets", ""])
    for rho, keys in [("u50", [s["key"] for s in SPECS if s["sparsity"] == 0.50]), ("u90", [s["key"] for s in SPECS if s["sparsity"] == 0.90])]:
        bucket = [item for item in rows_2048 if item[0] in keys]
        if bucket:
            best = bucket[0]
            lines.append(f"- `{rho}` best: `{best[1]}` with val_loss `{best[2]:.4f}`")
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    runner = build_runner(args)
    runner.write_runtime_manifest()

    tiny_overrides = runner.common_data_overrides(Path(args.tiny_data))
    grid_path = runner.analysis_root / "high_sparsity_tinystories_grid.json"
    write_json(
        grid_path,
        {
            "title": "TinyStories high-sparsity screening grid",
            "specs": SPECS,
            "formula_anchor": {"alpha": 0.60, "base_width": 416},
        },
    )

    for spec in SPECS:
        schedule = width_schedule(spec["hidden"])
        stage_root = runner.run_root / "high_sparsity_screen_seed1337" / spec["key"]
        benchmark_dir = runner.benchmark_root / "high_sparsity_screen_seed1337" / spec["key"]
        runner.log(f"=== High-sparsity TinyStories screening: {spec['key']} ===")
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
            **schedule,
        )

    summary_dir = runner.analysis_root / "high_sparsity_tinystories_screen"
    manifest = make_manifest(runner)
    runner.run_summary_manifest("high_sparsity_tinystories", manifest, summary_dir)
    write_findings(
        summary_dir / "high_sparsity_tinystories_summary.json",
        summary_dir / "high_sparsity_tinystories_findings.md",
    )
    archive_summary(runner, summary_dir)


if __name__ == "__main__":
    main()
