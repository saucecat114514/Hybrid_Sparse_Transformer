import argparse
import json
import shutil
from argparse import Namespace
from pathlib import Path

from run_full_chain_331_local5090 import FullChain331Local5090


SUPPLEMENT_COLORS = {
    "gated_w512_ref": "#55A868",
    "hybrid_w544_u05_ref": "#C44E52",
    "hybrid_w576_u02": "#8172B3",
    "hybrid_w576_u05": "#CCB974",
    "hybrid_w640_u02": "#64B5CD",
    "hybrid_w640_u05": "#8C8C8C",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a supplemental wider-width C4 sweep on local RTX 5090.")
    parser.add_argument("--project-root", default="C:/Users/19723/OneDrive/study/Paper/Network_Sparsity")
    parser.add_argument("--conda-exe", default="D:/tools/Anaconda3/Scripts/conda.exe")
    parser.add_argument("--env-name", default="pytorch-cu128")
    parser.add_argument("--output-root", default="E:/Network_Sparsity/c4_large_width_supplement_20260405")
    parser.add_argument(
        "--reference-root",
        default="C:/Users/19723/OneDrive/study/Paper/Network_Sparsity/saved_results/full_chain_331_local5090_20260405",
    )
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
    if hidden_size <= 576:
        return {
            "stage256_micro_batch": 16,
            "stage1024_micro_batch": 8,
            "stage2048_micro_batch": 4,
            "stage256_grad_accum": 1,
            "stage1024_grad_accum": 2,
            "stage2048_grad_accum": 2,
        }
    return {
        "stage256_micro_batch": 12,
        "stage1024_micro_batch": 6,
        "stage2048_micro_batch": 3,
        "stage256_grad_accum": 1,
        "stage1024_grad_accum": 2,
        "stage2048_grad_accum": 2,
    }


def write_probe_manifest(runner: FullChain331Local5090, specs: list[dict]) -> None:
    payload = {
        "title": "C4 wider-width supplement sweep",
        "specs": specs,
    }
    runner.write_json(runner.analysis_root / "supplement_grid.json", payload)


def run_probe(runner: FullChain331Local5090, largest_spec: dict, c4_overrides: list[str]) -> None:
    probe_dir = runner.output_root / "probes" / largest_spec["key"]
    schedule = width_schedule(largest_spec["hidden"])
    runner.log(f"=== Probe: {largest_spec['key']} ===")
    runner.train_run(
        experiment_config=runner.project_root / "configs/experiments/hybrid_uniform10.yaml",
        compute_config=runner.compute_long,
        output_dir=probe_dir,
        seed=1337,
        num_layers=8,
        num_heads=8,
        hidden_size=largest_spec["hidden"],
        block_size=2048,
        max_steps=2,
        warmup_steps=1,
        eval_interval=2,
        log_interval=1,
        save_interval=2,
        micro_batch_size=schedule["stage2048_micro_batch"],
        grad_accum=schedule["stage2048_grad_accum"],
        position_encoding="rope",
        max_position_embeddings=2048,
        eval_batches=2,
        extra_overrides=c4_overrides + [f"sparse.global_sparsity={largest_spec['sparsity']:.2f}"],
    )


def run_specs(runner: FullChain331Local5090, specs: list[dict], reference_root: Path) -> Path:
    c4_overrides = runner.common_data_overrides(
        runner.c4_data,
        dataset_name="allenai/c4",
        dataset_config_name="en",
        text_column="text",
    )
    write_probe_manifest(runner, specs)
    run_probe(runner, specs[-1], c4_overrides)

    experiment_config = runner.project_root / "configs/experiments/hybrid_uniform10.yaml"
    for spec in specs:
        schedule = width_schedule(spec["hidden"])
        base = runner.run_root / "c4_large_width_supp_seed1337" / spec["key"]
        benchmark_dir = runner.benchmark_root / "c4_large_width_supp_seed1337" / spec["key"]
        runner.run_rope_chain(
            stage256_dir=base / "stage256",
            stage1024_dir=base / "stage1024",
            stage2048_dir=base / "stage2048",
            benchmark_dir=benchmark_dir,
            experiment_config=experiment_config,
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

    summary_manifest = {
        "summary_name": "c4_large_width_supplement_summary",
        "title": "C4 wider-width supplement sweep",
        "plot_title": "C4 wider-width supplement sweep",
        "lengths": [256, 512, 1024, 2048],
        "groups": [
            {
                "key": "gated_w512_ref",
                "label": "Gated w512 (ref)",
                "color": SUPPLEMENT_COLORS["gated_w512_ref"],
                "paths": [str(reference_root / "benchmarks" / "c4_large_width_seed1337" / "gated_w512" / "ppl_sweep_formal_2048.json")],
            },
            {
                "key": "hybrid_w544_u05_ref",
                "label": "Hybrid w544 u05 (ref)",
                "color": SUPPLEMENT_COLORS["hybrid_w544_u05_ref"],
                "paths": [str(reference_root / "benchmarks" / "c4_large_width_seed1337" / "hybrid_w544_u05" / "ppl_sweep_formal_2048.json")],
            },
        ],
        "pairwise": [],
    }

    for spec in specs:
        summary_manifest["groups"].append(
            {
                "key": spec["key"],
                "label": spec["label"],
                "color": SUPPLEMENT_COLORS[spec["key"]],
                "paths": [str(runner.benchmark_root / "c4_large_width_supp_seed1337" / spec["key"] / "ppl_sweep_formal_2048.json")],
            }
        )
        summary_manifest["pairwise"].append([spec["key"], "hybrid_w544_u05_ref"])
        summary_manifest["pairwise"].append([spec["key"], "gated_w512_ref"])

    output_dir = runner.analysis_root / "c4_large_width_supplement"
    runner.run_summary_manifest("c4_large_width_supplement", summary_manifest, output_dir)
    return output_dir / "c4_large_width_supplement_summary.json"


def write_findings(summary_path: Path, output_path: Path) -> None:
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    scores_2048 = {
        key: group["lengths"]["2048"]["val_loss"]["mean"]
        for key, group in summary["groups"].items()
    }
    ordered = sorted(scores_2048.items(), key=lambda item: item[1])
    best_key, best_score = ordered[0]
    lines = [
        "# C4 wider-width supplement findings",
        "",
        f"- Best at 2048: `{best_key}` with val_loss `{best_score:.6f}`",
        "- 2048 ranking:",
    ]
    for key, score in ordered:
        lines.append(f"  - `{key}`: `{score:.6f}`")
    lines.append("")
    lines.append("- Pairwise deltas at 2048:")
    for key, value in summary["pairwise"].items():
        row = value["2048"]
        lines.append(f"  - `{key}`: mean `{row['mean']:.6f}`, wins `{row['wins']}/{row['num_runs']}`")
    output_path.write_text("\n".join(lines), encoding="utf-8")


def copy_tree(src: Path, dst: Path) -> None:
    if not src.exists():
        return
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst)


def archive_results(runner: FullChain331Local5090, archive_root: Path) -> None:
    archive_root.mkdir(parents=True, exist_ok=True)
    copy_tree(runner.analysis_root / "c4_large_width_supplement", archive_root / "analysis" / "c4_large_width_supplement")
    copy_tree(runner.benchmark_root / "c4_large_width_supp_seed1337", archive_root / "benchmarks" / "c4_large_width_supp_seed1337")
    copy_tree(runner.output_root / "probes", archive_root / "probes")
    for name in ["runtime_manifest.json"]:
        src = runner.output_root / name
        if src.exists():
            (archive_root / name).write_text(src.read_text(encoding="utf-8"), encoding="utf-8")


def main() -> None:
    args = parse_args()
    runner = build_runner(args)
    runner.write_runtime_manifest()

    specs = [
        {"key": "hybrid_w576_u02", "label": "Hybrid w576 u02", "hidden": 576, "sparsity": 0.02},
        {"key": "hybrid_w576_u05", "label": "Hybrid w576 u05", "hidden": 576, "sparsity": 0.05},
        {"key": "hybrid_w640_u02", "label": "Hybrid w640 u02", "hidden": 640, "sparsity": 0.02},
        {"key": "hybrid_w640_u05", "label": "Hybrid w640 u05", "hidden": 640, "sparsity": 0.05},
    ]

    summary_path = run_specs(runner, specs, Path(args.reference_root))
    findings_path = runner.analysis_root / "c4_large_width_supplement" / "supplement_findings.md"
    write_findings(summary_path, findings_path)
    archive_results(runner, Path(args.reference_root).parent / "c4_large_width_supplement_20260405")


if __name__ == "__main__":
    main()
