from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from argparse import Namespace
from datetime import datetime
from pathlib import Path

from run_full_chain_331_local5090 import FullChain331Local5090


REPO_ROOT = Path(__file__).resolve().parents[2]
SEEDS = [2024, 3407]

INTERNAL_MODELS = [
    {
        "key": "dense_w400",
        "label": "Dense w400",
        "experiment": "configs/experiments/dense.yaml",
        "hidden": 400,
        "extra": [],
        "run_synthetic_4096": False,
    },
    {
        "key": "gated_w400",
        "label": "Gated w400",
        "experiment": "configs/experiments/gated.yaml",
        "hidden": 400,
        "extra": [],
        "run_synthetic_4096": False,
    },
    {
        "key": "hybrid_fair400_u10",
        "label": "Hybrid fair400 u10",
        "experiment": "configs/experiments/hybrid_uniform10.yaml",
        "hidden": 400,
        "extra": ["sparse.global_sparsity=0.10"],
        "run_synthetic_4096": False,
    },
    {
        "key": "hybrid_w416_u10",
        "label": "Hybrid w416 u10",
        "experiment": "configs/experiments/hybrid_uniform10.yaml",
        "hidden": 416,
        "extra": ["sparse.global_sparsity=0.10"],
        "run_synthetic_4096": False,
    },
    {
        "key": "hybrid_w576_u02",
        "label": "Hybrid w576 u02",
        "experiment": "configs/experiments/hybrid_uniform10.yaml",
        "hidden": 576,
        "extra": ["sparse.global_sparsity=0.02"],
        "run_synthetic_4096": True,
    },
]

REPRESENTATIVE_MODELS = [
    {
        "key": "mamba_576x12",
        "label": "Mamba 576x12",
        "script": "scripts/local/run_c4_external_mamba_matched_budget_5090.py",
        "args": [],
    },
    {
        "key": "retnet_512x8",
        "label": "RetNet 512x8",
        "script": "scripts/local/run_c4_external_retnet_matched_budget_5090.py",
        "args": [],
    },
    {
        "key": "mega_512x9",
        "label": "MEGA 512x9",
        "script": "scripts/local/run_c4_external_mega_matched_budget_5090.py",
        "args": [],
    },
    {
        "key": "rwkv7_384x9",
        "label": "RWKV-7 384x9",
        "script": "scripts/local/run_c4_external_rwkv7_matched_budget_5090.py",
        "args": ["--n-layer", "9", "--n-embd", "384"],
    },
    {
        "key": "longconv_456x8",
        "label": "LongConv 456x8",
        "script": "scripts/local/run_c4_external_longconv_matched_budget_5090.py",
        "args": ["--n-layer", "8", "--d-model", "456", "--d-inner", "1824"],
    },
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the major-revision C4 multi-seed supplement in the background."
    )
    parser.add_argument("--project-root", default=str(REPO_ROOT))
    parser.add_argument("--conda-exe", default="D:/tools/Anaconda3/Scripts/conda.exe")
    parser.add_argument("--env-name", default="pytorch-cu128")
    parser.add_argument("--python-exe", default="D:/tools/conda-envs/pytorch-cu128/python.exe")
    parser.add_argument("--c4-data", default="E:/Network_Sparsity/data/c4_en_100m")
    parser.add_argument(
        "--output-root",
        default="E:/Network_Sparsity/c4_major_revision_multiseed_20260422",
    )
    parser.add_argument(
        "--results-root",
        default="C:/Users/19723/OneDrive/study/Paper/Network_Sparsity/results/paper_ready_5090_20260422_c4_major_revision_multiseed",
    )
    parser.add_argument("--force-train", action="store_true")
    parser.add_argument("--force-eval", action="store_true")
    parser.add_argument(
        "--phases",
        nargs="+",
        default=["all"],
        choices=["all", "internal", "representative"],
    )
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=SEEDS,
        help="Training seeds to run. Defaults to the original major-revision supplement seeds.",
    )
    parser.add_argument(
        "--internal-models",
        nargs="+",
        default=[spec["key"] for spec in INTERNAL_MODELS],
        choices=[spec["key"] for spec in INTERNAL_MODELS],
        help="Subset of internal models to run.",
    )
    parser.add_argument(
        "--representative-models",
        nargs="+",
        default=[spec["key"] for spec in REPRESENTATIVE_MODELS],
        choices=[spec["key"] for spec in REPRESENTATIVE_MODELS],
        help="Subset of representative architectures to run.",
    )
    return parser.parse_args()


class MajorRevisionC4Runner:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.project_root = Path(args.project_root).resolve()
        self.python_exe = Path(args.python_exe).resolve()
        self.output_root = Path(args.output_root)
        self.results_root = Path(args.results_root)
        self.logs_root = self.output_root / "logs"
        self.status_path = self.results_root / "c4_multiseed_status.json"
        self.summary_path = self.results_root / "c4_multiseed_completed_tasks.csv"

        ns = Namespace(
            conda_exe=args.conda_exe,
            env_name=args.env_name,
            project_root=str(self.project_root),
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
            output_root=str(self.output_root / "internal"),
            docx_path=str(self.project_root / "Full_Chain_4-5.docx"),
            resume_checkpoint_root=str(
                self.project_root / "saved_results/full_chain_331_local5090_20260405/resume_checkpoints"
            ),
            phases=["all"],
            force_train=args.force_train,
            force_eval=args.force_eval,
        )
        self.internal_runner = FullChain331Local5090(ns)

    def ensure_dirs(self) -> None:
        self.output_root.mkdir(parents=True, exist_ok=True)
        self.results_root.mkdir(parents=True, exist_ok=True)
        self.logs_root.mkdir(parents=True, exist_ok=True)
        self.internal_runner.write_runtime_manifest()

    def log(self, message: str) -> None:
        line = f"[{datetime.now().isoformat(timespec='seconds')}] {message}"
        print(line, flush=True)

    def update_status(self, **kwargs) -> None:
        payload = {}
        if self.status_path.exists():
            payload = json.loads(self.status_path.read_text(encoding="utf-8"))
        payload.update(kwargs)
        payload["updated_at"] = datetime.now().isoformat(timespec="seconds")
        self.status_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def append_completed_task(self, row: dict[str, str]) -> None:
        self.summary_path.parent.mkdir(parents=True, exist_ok=True)
        exists = self.summary_path.exists()
        with open(self.summary_path, "a", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(row.keys()))
            if not exists:
                writer.writeheader()
            writer.writerow(row)

    def prune_completed_stage_artifacts(self, task_root: Path) -> None:
        if not task_root.exists():
            return
        removable = ["latest.pt", "latest_inference.pt"]
        for stage_dir in sorted(task_root.rglob("stage*")):
            if not stage_dir.is_dir():
                continue
            best_path = stage_dir / "best.pt"
            if not best_path.exists():
                continue
            for name in removable:
                candidate = stage_dir / name
                if candidate.exists():
                    try:
                        candidate.unlink()
                    except OSError:
                        pass

    def is_task_completed(self, phase: str, model: str, seed: int) -> bool:
        if not self.summary_path.exists():
            return False
        with open(self.summary_path, "r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                if row.get("phase") == phase and row.get("model") == model and row.get("seed") == str(seed):
                    return True
        return False

    def c4_overrides(self) -> list[str]:
        return self.internal_runner.common_data_overrides(
            Path(self.args.c4_data),
            dataset_name="allenai/c4",
            dataset_config_name="en",
            text_column="text",
        )

    def run_internal(self) -> None:
        self.log("Starting internal C4 multi-seed supplement.")
        benchmark_full_cfg = self.project_root / "configs/benchmarks/long_context_formal_4096_full.yaml"
        benchmark_full_compute = self.project_root / "configs/benchmarks/local_5090_formal_4096_full.yaml"
        selected_models = {str(key) for key in self.args.internal_models}
        for seed in self.args.seeds:
            for spec in INTERNAL_MODELS:
                if spec["key"] not in selected_models:
                    continue
                if self.is_task_completed("internal", spec["key"], seed):
                    self.log(f"Skipping completed task internal::{spec['key']}::seed{seed}")
                    continue
                task_name = f"internal::{spec['key']}::seed{seed}"
                self.update_status(current_task=task_name, phase="internal", seed=seed, model=spec["key"])
                base = self.internal_runner.run_root / f"c4_major_revision_seed{seed}" / spec["key"]
                benchmark_2048 = self.internal_runner.benchmark_root / f"c4_major_revision_seed{seed}" / spec["key"] / "formal_2048"
                benchmark_4096 = self.internal_runner.benchmark_root / f"c4_major_revision_seed{seed}" / spec["key"] / "formal_4096"
                self.log(f"Running {task_name}")
                self.internal_runner.run_rope_chain(
                    stage256_dir=base / "stage256",
                    stage1024_dir=base / "stage1024",
                    stage2048_dir=base / "stage2048",
                    benchmark_dir=benchmark_2048,
                    experiment_config=self.project_root / spec["experiment"],
                    seed=seed,
                    hidden_size=spec["hidden"],
                    data_overrides=self.c4_overrides(),
                    extra_overrides=spec["extra"],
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
                    benchmark_config=self.internal_runner.benchmark_config_2048,
                    benchmark_compute=self.internal_runner.benchmark_compute_2048,
                )
                checkpoint_4096 = self.internal_runner.run_4096_continuation(
                    source_stage2048_dir=base / "stage2048",
                    stage4096_dir=base / "stage4096",
                    benchmark_dir=benchmark_4096,
                    experiment_config=self.project_root / spec["experiment"],
                    seed=seed,
                    hidden_size=spec["hidden"],
                    data_overrides=self.c4_overrides(),
                    extra_overrides=spec["extra"],
                )
                if spec["run_synthetic_4096"]:
                    self.internal_runner.synthetic_benchmark(
                        checkpoint=checkpoint_4096,
                        output_dir=benchmark_4096,
                        benchmark_config=benchmark_full_cfg,
                        benchmark_compute=benchmark_full_compute,
                        eval_tag="formal_4096",
                    )
                self.append_completed_task(
                    {
                        "phase": "internal",
                        "model": spec["key"],
                        "seed": str(seed),
                        "completed_at": datetime.now().isoformat(timespec="seconds"),
                        "benchmark_2048": str(benchmark_2048),
                        "benchmark_4096": str(benchmark_4096),
                    }
                )
                self.prune_completed_stage_artifacts(base)
        self.log("Completed internal C4 multi-seed supplement.")

    def run_representative(self) -> None:
        self.log("Starting representative-architecture C4 multi-seed supplement.")
        selected_models = {str(key) for key in self.args.representative_models}
        for seed in self.args.seeds:
            for spec in REPRESENTATIVE_MODELS:
                if spec["key"] not in selected_models:
                    continue
                if self.is_task_completed("representative", spec["key"], seed):
                    self.log(f"Skipping completed task representative::{spec['key']}::seed{seed}")
                    continue
                task_name = f"representative::{spec['key']}::seed{seed}"
                self.update_status(current_task=task_name, phase="representative", seed=seed, model=spec["key"])
                output_root = self.output_root / "representative" / f"{spec['key']}_seed{seed}"
                output_root.mkdir(parents=True, exist_ok=True)
                self.log(f"Running {task_name}")
                command = [
                    str(self.python_exe),
                    str(self.project_root / spec["script"]),
                    "--output-root",
                    str(output_root).replace("\\", "/"),
                    "--seed",
                    str(seed),
                ]
                command.extend(spec["args"])
                if self.args.force_train:
                    command.append("--force-train")
                if self.args.force_eval:
                    command.append("--force-eval")
                completed = subprocess.run(command, cwd=self.project_root)
                if completed.returncode != 0:
                    raise RuntimeError(f"Representative task failed: {task_name}")
                self.append_completed_task(
                    {
                        "phase": "representative",
                        "model": spec["key"],
                        "seed": str(seed),
                        "completed_at": datetime.now().isoformat(timespec="seconds"),
                        "output_root": str(output_root),
                    }
                )
                self.prune_completed_stage_artifacts(output_root / "runs")
        self.log("Completed representative-architecture C4 multi-seed supplement.")

    def run(self) -> None:
        self.ensure_dirs()
        self.update_status(
            started_at=datetime.now().isoformat(timespec="seconds"),
            phases=self.args.phases,
            seeds=self.args.seeds,
            note="C4 major-revision supplementary training running in background.",
        )
        phases = self.args.phases
        if "all" in phases or "internal" in phases:
            self.run_internal()
        if "all" in phases or "representative" in phases:
            self.run_representative()
        self.update_status(
            current_task=None,
            finished_at=datetime.now().isoformat(timespec="seconds"),
            status="completed",
        )


def main() -> None:
    args = parse_args()
    runner = MajorRevisionC4Runner(args)
    runner.run()


if __name__ == "__main__":
    main()
