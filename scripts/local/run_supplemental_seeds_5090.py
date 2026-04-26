"""
run_supplemental_seeds_5090.py
==============================
Supplements the existing full_chain_331 run by training seeds 17, 123, 42 through:
  - formal_main  : TinyStories RoPE-2048 formal (Dense / Gated / Hybrid w416)
  - wikitext     : WikiText-103 raw 3-stage chain (Dense / Gated / Hybrid fair400 / Hybrid w416)

Does NOT re-run c4_confirm (which is fixed at seed=1337) or any other phases.
Output lands in the same run root as the original chain:
  E:/Network_Sparsity/full_chain_331_local5090_20260404/

Usage:
  conda run -n pytorch-cu128 python scripts/local/run_supplemental_seeds_5090.py
  conda run -n pytorch-cu128 python scripts/local/run_supplemental_seeds_5090.py --phases formal_main
  conda run -n pytorch-cu128 python scripts/local/run_supplemental_seeds_5090.py --phases wikitext
  conda run -n pytorch-cu128 python scripts/local/run_supplemental_seeds_5090.py --force-train
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]

# New seeds to supplement the original three (1337, 2024, 3407)
SUPPLEMENTAL_SEEDS = [17, 123, 42]
SEED_SUFFIX = {17: "_seed17", 123: "_seed123", 42: "_seed42"}

COLORS = {
    "dense": "#4C72B0",
    "gated": "#55A868",
    "hybrid": "#C44E52",
    "hybrid_fair400": "#64B5CD",
    "hybrid_w416": "#8172B3",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run supplemental seeds (17, 123, 42) for formal_main and wikitext phases."
    )
    parser.add_argument("--conda-exe", default="D:/tools/Anaconda3/Scripts/conda.exe")
    parser.add_argument("--env-name", default="pytorch-cu128")
    parser.add_argument(
        "--python-exe",
        default=None,
        help="Optional direct python executable to use instead of nested conda run.",
    )
    parser.add_argument("--project-root", default=str(REPO_ROOT))
    parser.add_argument("--base-config", default="configs/base.yaml")
    parser.add_argument("--compute-stage256", default="configs/compute/local_5090_stage256.yaml")
    parser.add_argument("--compute-long", default="configs/compute/local_5090_longctx.yaml")
    parser.add_argument("--benchmark-config-2048", default="configs/benchmarks/long_context_formal.yaml")
    parser.add_argument("--benchmark-compute-2048", default="configs/benchmarks/local_5090_formal.yaml")
    parser.add_argument("--tiny-data", default="E:/Network_Sparsity/data/tinystories")
    parser.add_argument("--wikitext-data", default="E:/Network_Sparsity/data/wikitext103_raw")
    parser.add_argument(
        "--output-root",
        default="E:/Network_Sparsity/full_chain_331_local5090_20260404",
        help="Must be the same root as the original chain run.",
    )
    parser.add_argument(
        "--results-root",
        default="C:/Users/19723/OneDrive/study/Paper/Network_Sparsity/results/paper_ready_5090_20260415",
    )
    parser.add_argument(
        "--phases",
        nargs="+",
        default=["all"],
        choices=["all", "formal_main", "wikitext", "summaries"],
        help="Phases to execute.",
    )
    parser.add_argument("--force-train", action="store_true")
    parser.add_argument("--force-eval", action="store_true")
    return parser.parse_args()


class SupplementalSeedsRunner:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.conda_exe = Path(args.conda_exe)
        self.env_name = args.env_name
        self.python_exe = Path(args.python_exe).resolve() if args.python_exe else None
        self.project_root = Path(args.project_root).resolve()
        self.base_config = self.project_root / args.base_config
        self.compute_stage256 = self.project_root / args.compute_stage256
        self.compute_long = self.project_root / args.compute_long
        self.benchmark_config_2048 = self.project_root / args.benchmark_config_2048
        self.benchmark_compute_2048 = self.project_root / args.benchmark_compute_2048
        self.tiny_data = Path(args.tiny_data)
        self.wikitext_data = Path(args.wikitext_data)
        self.output_root = Path(args.output_root)
        self.results_root = Path(args.results_root)
        self.force_train = args.force_train
        self.force_eval = args.force_eval

        self.run_root = self.output_root / "runs"
        self.benchmark_root = self.output_root / "benchmarks"
        self.analysis_root = self.output_root / "analysis"
        self.logs_root = self.output_root / "logs"

    def log(self, message: str) -> None:
        print(message, flush=True)

    def ensure_dir(self, path: Path) -> None:
        path.mkdir(parents=True, exist_ok=True)

    def to_posix(self, path: Path | str) -> str:
        return Path(path).resolve().as_posix()

    def relative_project(self, path: Path) -> str:
        try:
            return path.resolve().relative_to(self.project_root).as_posix()
        except ValueError:
            return path.resolve().as_posix()

    def run_conda_python(self, python_args: list[str]) -> None:
        if self.python_exe is not None:
            command = [str(self.python_exe), *python_args]
        else:
            command = [
                str(self.conda_exe), "run", "--no-capture-output",
                "-n", self.env_name, "python", *python_args,
            ]
        completed = subprocess.run(command, cwd=self.project_root)
        if completed.returncode != 0:
            raise RuntimeError(f"Command failed: {' '.join(python_args[:3])}")

    def resolve_checkpoint(self, run_dir: Path) -> Path:
        for name in ["best.pt", "latest.pt"]:
            candidate = run_dir / name
            if candidate.exists():
                return candidate
        raise FileNotFoundError(f"No checkpoint found in {run_dir}")

    def common_data_overrides(
        self,
        cache_dir: Path,
        dataset_name: str | None = None,
        dataset_config_name: str | None = None,
        text_column: str | None = None,
    ) -> list[str]:
        overrides = [f"data.cache_dir='{self.to_posix(cache_dir)}'"]
        if dataset_name is not None:
            overrides.append(f"data.dataset_name='{dataset_name}'")
        if dataset_config_name is not None:
            overrides.append(f"data.dataset_config_name='{dataset_config_name}'")
        if text_column is not None:
            overrides.append(f"data.text_column='{text_column}'")
        return overrides

    def train_run(
        self,
        *,
        experiment_config: Path,
        compute_config: Path,
        output_dir: Path,
        seed: int,
        num_layers: int = 8,
        num_heads: int = 8,
        hidden_size: int,
        block_size: int,
        max_steps: int,
        warmup_steps: int,
        eval_interval: int,
        log_interval: int,
        save_interval: int,
        micro_batch_size: int,
        grad_accum: int,
        position_encoding: str = "rope",
        max_position_embeddings: int = 2048,
        resume_from: Path | None = None,
        eval_batches: int = 10,
        extra_overrides: list[str] | None = None,
    ) -> None:
        latest_checkpoint = output_dir / "latest.pt"
        if latest_checkpoint.exists() and not self.force_train:
            self.log(f"  [skip train] {output_dir.name}")
            return

        self.ensure_dir(output_dir)
        overrides = [
            f"train.output_dir='{self.to_posix(output_dir)}'",
            f"train.seed={seed}",
            f"sparse.seed={seed}",
            f"model.n_layer={num_layers}",
            f"model.n_head={num_heads}",
            f"model.n_embd={hidden_size}",
            f"model.block_size={block_size}",
            f"train.max_steps={max_steps}",
            f"train.warmup_steps={warmup_steps}",
            f"train.eval_interval={eval_interval}",
            f"train.eval_batches={eval_batches}",
            f"train.log_interval={log_interval}",
            f"train.save_interval={save_interval}",
            f"train.micro_batch_size={micro_batch_size}",
            f"train.gradient_accumulation_steps={grad_accum}",
            "train.device='cuda'",
            "model.position_encoding='rope'",
            f"model.max_position_embeddings={max_position_embeddings}",
        ]
        if resume_from is not None:
            overrides.append(f"train.resume_from='{self.to_posix(resume_from)}'")
        if extra_overrides:
            overrides.extend(extra_overrides)

        python_args = [
            "train.py",
            "--config", self.relative_project(self.base_config),
            "--compute-config", self.relative_project(compute_config),
            "--experiment-config", self.relative_project(experiment_config),
        ]
        for override in overrides:
            python_args += ["--override", override]

        self.log(f"  [train] {output_dir.name}")
        self.run_conda_python(python_args)

    def ppl_sweep(self, *, checkpoint: Path, output_dir: Path, eval_tag: str = "formal_2048") -> None:
        target = output_dir / f"ppl_sweep_{eval_tag}.json"
        if target.exists() and not self.force_eval:
            self.log(f"  [skip ppl_sweep] {output_dir.name}")
            return
        self.ensure_dir(output_dir)
        self.run_conda_python([
            "benchmarks/long_context/run_ppl_sweep.py",
            "--checkpoint", self.to_posix(checkpoint),
            "--benchmark-config", self.relative_project(self.benchmark_config_2048),
            "--compute-config", self.relative_project(self.benchmark_compute_2048),
            "--output-dir", self.to_posix(output_dir),
            "--eval-tag", eval_tag,
        ])

    def synthetic_benchmark(self, *, checkpoint: Path, output_dir: Path, eval_tag: str = "formal_2048") -> None:
        target = output_dir / f"synthetic_{eval_tag}_summary.json"
        if target.exists() and not self.force_eval:
            self.log(f"  [skip synthetic] {output_dir.name}")
            return
        self.ensure_dir(output_dir)
        self.run_conda_python([
            "benchmarks/long_context/run_synthetic_benchmark.py",
            "--checkpoint", self.to_posix(checkpoint),
            "--benchmark-config", self.relative_project(self.benchmark_config_2048),
            "--compute-config", self.relative_project(self.benchmark_compute_2048),
            "--output-dir", self.to_posix(output_dir),
            "--eval-tag", eval_tag,
        ])

    def run_rope_chain(
        self,
        *,
        stage256_dir: Path,
        stage1024_dir: Path,
        stage2048_dir: Path,
        benchmark_dir: Path,
        experiment_config: Path,
        seed: int,
        hidden_size: int,
        num_heads: int = 8,
        num_layers: int = 8,
        stage256_steps: int = 400,
        stage1024_steps: int = 700,
        stage2048_steps: int = 900,
        stage256_warmup: int = 100,
        stage1024_warmup: int = 30,
        stage2048_warmup: int = 20,
        stage256_micro_batch: int = 16,
        stage1024_micro_batch: int = 8,
        stage2048_micro_batch: int = 4,
        stage256_grad_accum: int = 1,
        stage1024_grad_accum: int = 2,
        stage2048_grad_accum: int = 2,
        data_overrides: list[str] | None = None,
        run_synthetic: bool = False,
    ) -> None:
        self.train_run(
            experiment_config=experiment_config,
            compute_config=self.compute_stage256,
            output_dir=stage256_dir,
            seed=seed,
            num_layers=num_layers,
            num_heads=num_heads,
            hidden_size=hidden_size,
            block_size=256,
            max_steps=stage256_steps,
            warmup_steps=stage256_warmup,
            eval_interval=100,
            log_interval=100,
            save_interval=stage256_steps,
            micro_batch_size=stage256_micro_batch,
            grad_accum=stage256_grad_accum,
            max_position_embeddings=512,
            extra_overrides=data_overrides,
        )
        self.train_run(
            experiment_config=experiment_config,
            compute_config=self.compute_long,
            output_dir=stage1024_dir,
            seed=seed,
            num_layers=num_layers,
            num_heads=num_heads,
            hidden_size=hidden_size,
            block_size=1024,
            max_steps=stage1024_steps,
            warmup_steps=stage1024_warmup,
            eval_interval=50,
            log_interval=25,
            save_interval=stage1024_steps,
            micro_batch_size=stage1024_micro_batch,
            grad_accum=stage1024_grad_accum,
            resume_from=self.resolve_checkpoint(stage256_dir),
            extra_overrides=data_overrides,
        )
        self.train_run(
            experiment_config=experiment_config,
            compute_config=self.compute_long,
            output_dir=stage2048_dir,
            seed=seed,
            num_layers=num_layers,
            num_heads=num_heads,
            hidden_size=hidden_size,
            block_size=2048,
            max_steps=stage2048_steps,
            warmup_steps=stage2048_warmup,
            eval_interval=50,
            log_interval=25,
            save_interval=stage2048_steps,
            micro_batch_size=stage2048_micro_batch,
            grad_accum=stage2048_grad_accum,
            resume_from=self.resolve_checkpoint(stage1024_dir),
            extra_overrides=data_overrides,
        )
        checkpoint = self.resolve_checkpoint(stage2048_dir)
        self.ppl_sweep(checkpoint=checkpoint, output_dir=benchmark_dir)
        if run_synthetic:
            self.synthetic_benchmark(checkpoint=checkpoint, output_dir=benchmark_dir)

    # -------------------------------------------------------------------------
    # Phase: formal_main (TinyStories, seeds 17 / 123 / 42)
    # -------------------------------------------------------------------------
    def invoke_formal_main_phase(self) -> None:
        self.log("=== Phase: formal_main (supplemental seeds) ===")
        tiny_overrides = self.common_data_overrides(self.tiny_data)

        # Mirror the structure of the original formal_main phase exactly.
        # Models: dense (w400), gated (w400), hybrid (w416, uniform20).
        stage2_groups = [
            {
                "key": "dense",
                "prefix200": "stage2_dense_rope_wide400_200",
                "prefix400": "stage2_dense_rope_wide400_400",
                "experiment": self.project_root / "configs/experiments/dense.yaml",
                "hidden": 400,
            },
            {
                "key": "gated",
                "prefix200": "stage2_gated_rope_wide400_200",
                "prefix400": "stage2_gated_rope_wide400_400",
                "experiment": self.project_root / "configs/experiments/gated.yaml",
                "hidden": 400,
            },
            {
                "key": "hybrid",
                "prefix200": "stage2_hybrid_rope_uniform20_wide416_200",
                "prefix400": "stage2_hybrid_rope_uniform20_wide416_400",
                "experiment": self.project_root / "configs/experiments/hybrid_uniform20.yaml",
                "hidden": 416,
            },
        ]

        for group in stage2_groups:
            for seed in SUPPLEMENTAL_SEEDS:
                sfx = SEED_SUFFIX[seed]
                run200 = self.run_root / f"{group['prefix200']}{sfx}"
                self.train_run(
                    experiment_config=group["experiment"],
                    compute_config=self.compute_stage256,
                    output_dir=run200,
                    seed=seed,
                    hidden_size=group["hidden"],
                    block_size=256,
                    max_steps=200,
                    warmup_steps=100,
                    eval_interval=50,
                    log_interval=50,
                    save_interval=200,
                    micro_batch_size=16,
                    grad_accum=1,
                    max_position_embeddings=512,
                    extra_overrides=tiny_overrides,
                )
                run400 = self.run_root / f"{group['prefix400']}{sfx}"
                self.train_run(
                    experiment_config=group["experiment"],
                    compute_config=self.compute_stage256,
                    output_dir=run400,
                    seed=seed,
                    hidden_size=group["hidden"],
                    block_size=256,
                    max_steps=400,
                    warmup_steps=100,
                    eval_interval=100,
                    log_interval=100,
                    save_interval=400,
                    micro_batch_size=16,
                    grad_accum=1,
                    max_position_embeddings=512,
                    resume_from=self.resolve_checkpoint(run200),
                    extra_overrides=tiny_overrides,
                )
                formal_seed_root = self.run_root / f"formal_seed{seed}"
                benchmark_dir = self.benchmark_root / "formal" / f"seed{seed}" / group["key"]
                self.train_run(
                    experiment_config=group["experiment"],
                    compute_config=self.compute_long,
                    output_dir=formal_seed_root / f"{group['key']}_stage1024",
                    seed=seed,
                    hidden_size=group["hidden"],
                    block_size=1024,
                    max_steps=700,
                    warmup_steps=30,
                    eval_interval=50,
                    log_interval=25,
                    save_interval=700,
                    micro_batch_size=8,
                    grad_accum=2,
                    resume_from=self.resolve_checkpoint(run400),
                    extra_overrides=tiny_overrides,
                )
                self.train_run(
                    experiment_config=group["experiment"],
                    compute_config=self.compute_long,
                    output_dir=formal_seed_root / f"{group['key']}_stage2048",
                    seed=seed,
                    hidden_size=group["hidden"],
                    block_size=2048,
                    max_steps=900,
                    warmup_steps=20,
                    eval_interval=50,
                    log_interval=25,
                    save_interval=900,
                    micro_batch_size=4,
                    grad_accum=2,
                    resume_from=self.resolve_checkpoint(formal_seed_root / f"{group['key']}_stage1024"),
                    extra_overrides=tiny_overrides,
                )
                checkpoint = self.resolve_checkpoint(formal_seed_root / f"{group['key']}_stage2048")
                self.ppl_sweep(checkpoint=checkpoint, output_dir=benchmark_dir)
                self.synthetic_benchmark(checkpoint=checkpoint, output_dir=benchmark_dir)

    # -------------------------------------------------------------------------
    # Phase: wikitext (WikiText-103, seeds 17 / 123 / 42)
    # -------------------------------------------------------------------------
    def invoke_wikitext_phase(self) -> None:
        self.log("=== Phase: wikitext (supplemental seeds) ===")
        wiki_overrides = self.common_data_overrides(
            self.wikitext_data,
            dataset_name="Salesforce/wikitext",
            dataset_config_name="wikitext-103-raw-v1",
            text_column="text",
        )
        model_specs = [
            {
                "key": "dense",
                "experiment": self.project_root / "configs/experiments/dense.yaml",
                "hidden": 400,
            },
            {
                "key": "gated",
                "experiment": self.project_root / "configs/experiments/gated.yaml",
                "hidden": 400,
            },
            {
                "key": "hybrid_fair400",
                "experiment": self.project_root / "configs/experiments/hybrid_uniform10.yaml",
                "hidden": 400,
            },
            {
                "key": "hybrid_w416",
                "experiment": self.project_root / "configs/experiments/hybrid_uniform10.yaml",
                "hidden": 416,
            },
        ]
        for seed in SUPPLEMENTAL_SEEDS:
            for spec in model_specs:
                base = self.run_root / "wikitext103_raw" / f"seed{seed}" / spec["key"]
                benchmark_dir = self.benchmark_root / "wikitext103_raw" / f"seed{seed}" / spec["key"]
                self.run_rope_chain(
                    stage256_dir=base / "stage256",
                    stage1024_dir=base / "stage1024",
                    stage2048_dir=base / "stage2048",
                    benchmark_dir=benchmark_dir,
                    experiment_config=spec["experiment"],
                    seed=seed,
                    hidden_size=spec["hidden"],
                    data_overrides=wiki_overrides,
                )

    # -------------------------------------------------------------------------
    # Phase: summaries (regenerate 6-seed internal summary)
    # -------------------------------------------------------------------------
    def invoke_summaries_phase(self) -> None:
        self.log("=== Phase: summaries (6-seed) ===")
        all_six_seeds = [1337, 2024, 3407, 17, 123, 42]

        output_dir = self.results_root / "internal_6seed"
        output_dir.mkdir(parents=True, exist_ok=True)

        self.log("  Running summarize_internal_6seed.py ...")
        self.run_conda_python([
            str(self.project_root / "scripts/local/summarize_internal_6seed.py"),
            "--benchmark-root", self.to_posix(self.benchmark_root),
            "--seeds", *[str(s) for s in all_six_seeds],
            "--output-dir", self.to_posix(output_dir),
        ])

    # -------------------------------------------------------------------------
    # Main dispatch
    # -------------------------------------------------------------------------
    def run(self) -> None:
        phases = self.args.phases
        run_all = "all" in phases

        if run_all or "formal_main" in phases:
            self.invoke_formal_main_phase()
        if run_all or "wikitext" in phases:
            self.invoke_wikitext_phase()
        if run_all or "summaries" in phases:
            self.invoke_summaries_phase()

        self.log("=== Supplemental seeds run complete. ===")


def main() -> None:
    args = parse_args()
    runner = SupplementalSeedsRunner(args)
    runner.run()


if __name__ == "__main__":
    main()
