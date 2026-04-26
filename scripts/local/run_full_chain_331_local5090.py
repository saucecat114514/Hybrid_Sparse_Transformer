from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[2]
THREE_SEEDS = [1337, 2024, 3407]
FIVE_SEEDS = [1337, 2024, 3407, 17, 123]
SEED_SUFFIX_3 = {1337: "", 2024: "_seed2024", 3407: "_seed3407"}
COLORS = {
    "dense": "#4C72B0",
    "gated": "#55A868",
    "hybrid": "#C44E52",
    "hybrid_uniform10": "#8172B3",
    "hybrid_uniform30": "#CCB974",
    "hybrid_fair400": "#64B5CD",
    "ffnonly400": "#E8684A",
    "hybrid_w416": "#8172B3",
    "w384": "#64B5CD",
    "w368": "#C44E52",
    "w200_h4": "#55A868",
    "w100_h2": "#4C72B0",
    "dense_w512": "#4C72B0",
    "gated_w512": "#55A868",
    "hybrid_w544_u05": "#C44E52",
    "hybrid_w544_u10": "#8172B3",
    "hybrid_w544_u15": "#CCB974",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the Full_Chain_3-31 local 5090 reproduction.")
    parser.add_argument("--conda-exe", default="D:/tools/Anaconda3/Scripts/conda.exe")
    parser.add_argument("--env-name", default="pytorch-cu128")
    parser.add_argument("--project-root", default=str(REPO_ROOT))
    parser.add_argument("--base-config", default="configs/base.yaml")
    parser.add_argument("--compute-stage256", default="configs/compute/local_5090_stage256.yaml")
    parser.add_argument("--compute-long", default="configs/compute/local_5090_longctx.yaml")
    parser.add_argument("--benchmark-config-2048", default="configs/benchmarks/long_context_formal.yaml")
    parser.add_argument("--benchmark-compute-2048", default="configs/benchmarks/local_5090_formal.yaml")
    parser.add_argument("--benchmark-config-4096", default="configs/benchmarks/long_context_formal_4096.yaml")
    parser.add_argument("--benchmark-compute-4096", default="configs/benchmarks/local_5090_formal_4096.yaml")
    parser.add_argument("--tiny-data", default="E:/Network_Sparsity/data/tinystories")
    parser.add_argument("--wikitext-data", default="E:/Network_Sparsity/data/wikitext103_raw")
    parser.add_argument("--c4-data", default="E:/Network_Sparsity/data/c4_en_100m")
    parser.add_argument("--output-root", default="E:/Network_Sparsity/full_chain_331_local5090_20260404")
    parser.add_argument("--docx-path", default="C:/Users/19723/OneDrive/study/Paper/Network_Sparsity/Full_Chain_3-31.docx")
    parser.add_argument(
        "--resume-checkpoint-root",
        default="C:/Users/19723/OneDrive/study/Paper/Network_Sparsity/saved_results/full_chain_331_local5090_20260405/resume_checkpoints",
    )
    parser.add_argument("--phases", nargs="+", default=["all"])
    parser.add_argument("--force-train", action="store_true")
    parser.add_argument("--force-eval", action="store_true")
    return parser.parse_args()


class FullChain331Local5090:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.conda_exe = Path(args.conda_exe)
        self.env_name = args.env_name
        self.project_root = Path(args.project_root).resolve()
        self.base_config = self.project_root / args.base_config
        self.compute_stage256 = self.project_root / args.compute_stage256
        self.compute_long = self.project_root / args.compute_long
        self.benchmark_config_2048 = self.project_root / args.benchmark_config_2048
        self.benchmark_compute_2048 = self.project_root / args.benchmark_compute_2048
        self.benchmark_config_4096 = self.project_root / args.benchmark_config_4096
        self.benchmark_compute_4096 = self.project_root / args.benchmark_compute_4096
        self.tiny_data = Path(args.tiny_data)
        self.wikitext_data = Path(args.wikitext_data)
        self.c4_data = Path(args.c4_data)
        self.output_root = Path(args.output_root)
        self.docx_path = Path(args.docx_path)
        self.resume_checkpoint_root = Path(args.resume_checkpoint_root)
        self.force_train = args.force_train
        self.force_eval = args.force_eval

        self.run_root = self.output_root / "runs"
        self.benchmark_root = self.output_root / "benchmarks"
        self.analysis_root = self.output_root / "analysis"
        self.logs_root = self.output_root / "logs"
        self.output_data_root = self.output_root / "data"
        self.manifest_root = self.analysis_root / "manifests"

    def log(self, message: str) -> None:
        print(message, flush=True)

    def ensure_dir(self, path: Path) -> None:
        path.mkdir(parents=True, exist_ok=True)

    def to_config_path(self, path: Path | str) -> str:
        return Path(path).resolve().as_posix()

    def relative_project_path(self, path: Path) -> str:
        try:
            return path.resolve().relative_to(self.project_root).as_posix()
        except ValueError:
            return path.resolve().as_posix()

    def run_conda_python(self, python_args: list[str], streaming: bool = True) -> str:
        command = [str(self.conda_exe), "run"]
        if streaming:
            command.append("--no-capture-output")
        command.extend(["-n", self.env_name, "python", *python_args])
        if streaming:
            completed = subprocess.run(command, cwd=self.project_root)
            if completed.returncode != 0:
                raise RuntimeError(f"Command failed: {' '.join(python_args)}")
            return ""

        completed = subprocess.run(
            command,
            cwd=self.project_root,
            capture_output=True,
            text=True,
        )
        output = (completed.stdout or "") + (completed.stderr or "")
        if completed.returncode != 0:
            if output:
                print(output, file=sys.stderr)
            raise RuntimeError(f"Command failed: {' '.join(python_args)}")
        return output

    def common_data_overrides(
        self,
        cache_dir: Path,
        dataset_name: str | None = None,
        dataset_config_name: str | None = None,
        text_column: str | None = None,
    ) -> list[str]:
        overrides = [f"data.cache_dir='{self.to_config_path(cache_dir)}'"]
        if dataset_name is not None:
            overrides.append(f"data.dataset_name='{dataset_name}'")
        if dataset_config_name is not None:
            overrides.append(f"data.dataset_config_name='{dataset_config_name}'")
        if text_column is not None:
            overrides.append(f"data.text_column='{text_column}'")
        return overrides

    def resolve_checkpoint(self, run_dir: Path) -> Path:
        for name in ["best.pt", "latest.pt"]:
            candidate = run_dir / name
            if candidate.exists():
                return candidate
        raise FileNotFoundError(f"No checkpoint found in {run_dir}")

    def uniform10_candidate_paths(self, seed: int) -> dict[str, Path]:
        if seed == 1337:
            return {
                "base256": self.run_root / "scan_hybrid_uniform10_rope_wide416_400",
                "stage1024": self.run_root / "scan_hybrid_uniform10_stage1024",
                "stage2048": self.run_root / "scan_hybrid_uniform10_stage2048",
                "benchmark": self.benchmark_root / "hybrid_uniform10_candidate_seed1337",
            }

        prefix = f"hybrid_uniform10_candidate_seed{seed}"
        return {
            "base256": self.run_root / f"{prefix}_rope256_400",
            "stage1024": self.run_root / f"{prefix}_stage1024",
            "stage2048": self.run_root / f"{prefix}_stage2048",
            "benchmark": self.benchmark_root / prefix,
        }

    def c4_confirm_stage_path(self, key: str, stage_name: str) -> Path:
        primary = self.run_root / "c4_confirm_seed1337" / key / stage_name
        if primary.exists():
            return primary
        fallback = self.resume_checkpoint_root / "c4_confirm_seed1337" / key / stage_name
        if fallback.exists():
            self.log(f"Using archived checkpoint directory for resume: {fallback}")
            return fallback
        raise FileNotFoundError(
            f"No C4 confirm checkpoint directory found for key={key}, stage={stage_name} "
            f"in either {primary} or {fallback}"
        )

    def train_run(
        self,
        *,
        experiment_config: Path,
        compute_config: Path,
        output_dir: Path,
        seed: int,
        num_layers: int,
        num_heads: int,
        hidden_size: int,
        block_size: int,
        max_steps: int,
        warmup_steps: int,
        eval_interval: int,
        log_interval: int,
        save_interval: int,
        micro_batch_size: int,
        grad_accum: int,
        position_encoding: str = "learned",
        max_position_embeddings: int | None = None,
        resume_from: Path | None = None,
        eval_batches: int = 10,
        extra_overrides: list[str] | None = None,
    ) -> None:
        latest_checkpoint = output_dir / "latest.pt"
        if latest_checkpoint.exists() and not self.force_train:
            self.log(f"Skipping train run because checkpoint exists: {output_dir}")
            return

        self.ensure_dir(output_dir)
        overrides = [
            f"train.output_dir='{self.to_config_path(output_dir)}'",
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
        ]
        if position_encoding == "rope":
            overrides.append("model.position_encoding='rope'")
            if max_position_embeddings is not None:
                overrides.append(f"model.max_position_embeddings={max_position_embeddings}")
        elif max_position_embeddings is not None:
            overrides.append(f"model.max_position_embeddings={max_position_embeddings}")
        if resume_from is not None:
            overrides.append(f"train.resume_from='{self.to_config_path(resume_from)}'")
        if extra_overrides:
            overrides.extend(extra_overrides)

        python_args = [
            "train.py",
            "--config",
            self.relative_project_path(self.base_config),
            "--compute-config",
            self.relative_project_path(compute_config),
            "--experiment-config",
            self.relative_project_path(experiment_config),
        ]
        for override in overrides:
            python_args.extend(["--override", override])

        self.log(f"Starting train run: {output_dir}")
        self.run_conda_python(python_args, streaming=True)

    def deterministic_eval(
        self,
        *,
        checkpoint: Path,
        output_path: Path,
        override_block_size: int | None = None,
        override_micro_batch_size: int = 4,
        eval_batches: int = 50,
    ) -> None:
        if output_path.exists() and not self.force_eval:
            self.log(f"Skipping deterministic eval because output exists: {output_path}")
            return
        self.ensure_dir(output_path.parent)
        python_args = [
            "eval.py",
            "--checkpoint",
            self.to_config_path(checkpoint),
            "--deterministic",
            "--eval-batches",
            str(eval_batches),
            "--override-micro-batch-size",
            str(override_micro_batch_size),
        ]
        if override_block_size is not None:
            python_args.extend(["--override-block-size", str(override_block_size)])
        output = self.run_conda_python(python_args, streaming=False)
        output_path.write_text(output, encoding="utf-8")

    def ppl_sweep(
        self,
        *,
        checkpoint: Path,
        output_dir: Path,
        benchmark_config: Path,
        benchmark_compute: Path,
        eval_tag: str,
    ) -> None:
        target_path = output_dir / f"ppl_sweep_{eval_tag}.json"
        if target_path.exists() and not self.force_eval:
            self.log(f"Skipping PPL sweep because output exists: {target_path}")
            return
        self.ensure_dir(output_dir)
        self.run_conda_python(
            [
                "benchmarks/long_context/run_ppl_sweep.py",
                "--checkpoint",
                self.to_config_path(checkpoint),
                "--benchmark-config",
                self.relative_project_path(benchmark_config),
                "--compute-config",
                self.relative_project_path(benchmark_compute),
                "--output-dir",
                self.to_config_path(output_dir),
                "--eval-tag",
                eval_tag,
            ],
            streaming=True,
        )

    def synthetic_benchmark(
        self,
        *,
        checkpoint: Path,
        output_dir: Path,
        benchmark_config: Path,
        benchmark_compute: Path,
        eval_tag: str,
    ) -> None:
        target_path = output_dir / f"synthetic_{eval_tag}_summary.json"
        if target_path.exists() and not self.force_eval:
            self.log(f"Skipping synthetic benchmark because output exists: {target_path}")
            return
        self.ensure_dir(output_dir)
        self.run_conda_python(
            [
                "benchmarks/long_context/run_synthetic_benchmark.py",
                "--checkpoint",
                self.to_config_path(checkpoint),
                "--benchmark-config",
                self.relative_project_path(benchmark_config),
                "--compute-config",
                self.relative_project_path(benchmark_compute),
                "--output-dir",
                self.to_config_path(output_dir),
                "--eval-tag",
                eval_tag,
            ],
            streaming=True,
        )

    def run_rope_chain(
        self,
        *,
        stage256_dir: Path,
        stage1024_dir: Path,
        stage2048_dir: Path,
        benchmark_dir: Path | None,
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
        stage256_eval_interval: int = 100,
        stage1024_eval_interval: int = 100,
        stage2048_eval_interval: int = 100,
        stage256_log_interval: int = 100,
        stage1024_log_interval: int = 50,
        stage2048_log_interval: int = 50,
        stage256_save_interval: int | None = None,
        stage1024_save_interval: int | None = None,
        stage2048_save_interval: int | None = None,
        stage256_micro_batch: int = 16,
        stage1024_micro_batch: int = 8,
        stage2048_micro_batch: int = 4,
        stage256_grad_accum: int = 1,
        stage1024_grad_accum: int = 2,
        stage2048_grad_accum: int = 2,
        data_overrides: list[str] | None = None,
        extra_overrides: list[str] | None = None,
        eval_tag: str = "formal_2048",
        run_benchmark: bool = True,
        run_synthetic: bool = False,
        benchmark_config: Path | None = None,
        benchmark_compute: Path | None = None,
    ) -> dict[str, Path]:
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
            eval_interval=stage256_eval_interval,
            log_interval=stage256_log_interval,
            save_interval=stage256_save_interval or stage256_steps,
            micro_batch_size=stage256_micro_batch,
            grad_accum=stage256_grad_accum,
            position_encoding="rope",
            max_position_embeddings=512,
            extra_overrides=(data_overrides or []) + (extra_overrides or []),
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
            eval_interval=stage1024_eval_interval,
            log_interval=stage1024_log_interval,
            save_interval=stage1024_save_interval or stage1024_steps,
            micro_batch_size=stage1024_micro_batch,
            grad_accum=stage1024_grad_accum,
            position_encoding="rope",
            max_position_embeddings=2048,
            resume_from=self.resolve_checkpoint(stage256_dir),
            extra_overrides=(data_overrides or []) + (extra_overrides or []),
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
            eval_interval=stage2048_eval_interval,
            log_interval=stage2048_log_interval,
            save_interval=stage2048_save_interval or stage2048_steps,
            micro_batch_size=stage2048_micro_batch,
            grad_accum=stage2048_grad_accum,
            position_encoding="rope",
            max_position_embeddings=2048,
            resume_from=self.resolve_checkpoint(stage1024_dir),
            extra_overrides=(data_overrides or []) + (extra_overrides or []),
        )
        checkpoint = self.resolve_checkpoint(stage2048_dir)
        if run_benchmark and benchmark_dir is not None:
            self.ppl_sweep(
                checkpoint=checkpoint,
                output_dir=benchmark_dir,
                benchmark_config=benchmark_config or self.benchmark_config_2048,
                benchmark_compute=benchmark_compute or self.benchmark_compute_2048,
                eval_tag=eval_tag,
            )
        if run_synthetic and benchmark_dir is not None:
            self.synthetic_benchmark(
                checkpoint=checkpoint,
                output_dir=benchmark_dir,
                benchmark_config=benchmark_config or self.benchmark_config_2048,
                benchmark_compute=benchmark_compute or self.benchmark_compute_2048,
                eval_tag=eval_tag,
            )
        return {
            "stage256": stage256_dir,
            "stage1024": stage1024_dir,
            "stage2048": stage2048_dir,
            "checkpoint": checkpoint,
        }

    def run_4096_continuation(
        self,
        *,
        source_stage2048_dir: Path,
        stage4096_dir: Path,
        benchmark_dir: Path,
        experiment_config: Path,
        seed: int,
        hidden_size: int,
        num_heads: int = 8,
        num_layers: int = 8,
        data_overrides: list[str] | None = None,
        extra_overrides: list[str] | None = None,
    ) -> Path:
        self.train_run(
            experiment_config=experiment_config,
            compute_config=self.compute_long,
            output_dir=stage4096_dir,
            seed=seed,
            num_layers=num_layers,
            num_heads=num_heads,
            hidden_size=hidden_size,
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
            resume_from=self.resolve_checkpoint(source_stage2048_dir),
            extra_overrides=(data_overrides or []) + (extra_overrides or []),
        )
        checkpoint = self.resolve_checkpoint(stage4096_dir)
        self.ppl_sweep(
            checkpoint=checkpoint,
            output_dir=benchmark_dir,
            benchmark_config=self.benchmark_config_4096,
            benchmark_compute=self.benchmark_compute_4096,
            eval_tag="formal_4096",
        )
        return checkpoint

    def write_json(self, path: Path, payload: dict[str, Any]) -> None:
        self.ensure_dir(path.parent)
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2)

    def write_runtime_manifest(self) -> None:
        self.ensure_dir(self.output_root)
        self.ensure_dir(self.output_data_root)
        e_usage = shutil.disk_usage(self.output_root.anchor)
        c_usage = shutil.disk_usage(Path("C:/"))
        manifest = {
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "docx_path": str(self.docx_path),
            "project_root": str(self.project_root),
            "output_root": str(self.output_root),
            "data_roots": {
                "tinystories": str(self.tiny_data),
                "wikitext103_raw": str(self.wikitext_data),
                "c4_en_100m": str(self.c4_data),
            },
            "runtime": {
                "compile": False,
                "dtype": "bfloat16",
                "gradient_checkpointing": False,
                "stage256": {"micro_batch_size": 16, "gradient_accumulation_steps": 1},
                "stage1024": {"micro_batch_size": 8, "gradient_accumulation_steps": 2},
                "stage2048": {"micro_batch_size": 4, "gradient_accumulation_steps": 2},
                "stage4096": {"micro_batch_size": 2, "gradient_accumulation_steps": 2},
                "benchmark_2048": {"256": 32, "512": 16, "1024": 8, "2048": 4},
                "benchmark_4096": {"512": 16, "1024": 8, "2048": 4, "4096": 2},
            },
            "storage": {
                "E_total_gb": round(e_usage.total / (1024 ** 3), 2),
                "E_free_gb": round(e_usage.free / (1024 ** 3), 2),
                "C_total_gb": round(c_usage.total / (1024 ** 3), 2),
                "C_free_gb": round(c_usage.free / (1024 ** 3), 2),
            },
        }
        self.write_json(self.output_root / "runtime_manifest.json", manifest)
        self.write_json(
            self.output_data_root / "datasets.json",
            {
                "tinystories": {"cache_dir": str(self.tiny_data)},
                "wikitext103_raw": {"cache_dir": str(self.wikitext_data)},
                "c4_en_100m": {"cache_dir": str(self.c4_data), "train_tokens": 100_000_000, "val_tokens": 5_000_000},
            },
        )

    def invoke_preflight_phase(self) -> None:
        self.log("=== Phase: preflight ===")
        for path in [self.output_root, self.run_root, self.benchmark_root, self.analysis_root, self.logs_root, self.output_data_root, self.manifest_root]:
            self.ensure_dir(path)
        gpu_info = self.run_conda_python(
            [
                "-c",
                (
                    "import json, torch; "
                    "payload={'torch_version': torch.__version__, "
                    "'cuda_available': bool(torch.cuda.is_available()), "
                    "'cuda_version': torch.version.cuda, "
                    "'device_name': torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}; "
                    "print(json.dumps(payload))"
                ),
            ],
            streaming=False,
        ).strip().splitlines()[-1]
        self.write_json(self.output_root / "preflight.json", json.loads(gpu_info))

    def prepare_dataset_if_missing(self, required_dir: Path, command: list[str]) -> None:
        required_files = [required_dir / "train.bin", required_dir / "val.bin", required_dir / "meta.json"]
        if all(path.exists() for path in required_files):
            self.log(f"Dataset already prepared: {required_dir}")
            return
        self.ensure_dir(required_dir)
        self.run_conda_python(command, streaming=True)

    def invoke_data_prep_phase(self) -> None:
        self.log("=== Phase: data_prep ===")
        tiny_required = [self.tiny_data / "train.bin", self.tiny_data / "val.bin", self.tiny_data / "meta.json"]
        for path in tiny_required:
            if not path.exists():
                raise FileNotFoundError(f"Missing TinyStories prepared file: {path}")

        self.prepare_dataset_if_missing(
            self.wikitext_data,
            [
                "scripts/autodl/prepare_wikitext103_raw.py",
                "--output-dir",
                self.to_config_path(self.wikitext_data),
            ],
        )
        self.prepare_dataset_if_missing(
            self.c4_data,
            [
                "scripts/prepare_hf_text_memmap.py",
                "--dataset-name",
                "allenai/c4",
                "--dataset-config-name",
                "en",
                "--train-split",
                "train",
                "--val-split",
                "validation",
                "--text-column",
                "text",
                "--output-dir",
                self.to_config_path(self.c4_data),
                "--max-train-tokens",
                "100000000",
                "--max-val-tokens",
                "5000000",
            ],
        )

    def invoke_smoke_phase(self) -> None:
        self.log("=== Phase: smoke ===")
        tiny_overrides = self.common_data_overrides(self.tiny_data)
        wiki_overrides = self.common_data_overrides(
            self.wikitext_data,
            dataset_name="Salesforce/wikitext",
            dataset_config_name="wikitext-103-raw-v1",
            text_column="text",
        )
        c4_overrides = self.common_data_overrides(
            self.c4_data,
            dataset_name="allenai/c4",
            dataset_config_name="en",
            text_column="text",
        )

        smoke_specs = [
            {
                "name": "tinystories_hybrid_uniform20",
                "experiment": self.project_root / "configs/experiments/hybrid_uniform20.yaml",
                "hidden": 416,
                "data_overrides": tiny_overrides,
            },
            {
                "name": "wikitext_hybrid_fair400",
                "experiment": self.project_root / "configs/experiments/hybrid_uniform10.yaml",
                "hidden": 400,
                "data_overrides": wiki_overrides,
            },
            {
                "name": "c4_hybrid_fair400",
                "experiment": self.project_root / "configs/experiments/hybrid_uniform10.yaml",
                "hidden": 400,
                "data_overrides": c4_overrides,
            },
        ]
        for spec in smoke_specs:
            base = self.run_root / "smoke" / spec["name"]
            bench = self.benchmark_root / "smoke" / spec["name"]
            result = self.run_rope_chain(
                stage256_dir=base / "stage256",
                stage1024_dir=base / "stage1024",
                stage2048_dir=base / "stage2048",
                benchmark_dir=bench,
                experiment_config=spec["experiment"],
                seed=1337,
                hidden_size=spec["hidden"],
                data_overrides=spec["data_overrides"],
                stage256_steps=5,
                stage1024_steps=10,
                stage2048_steps=15,
                stage256_warmup=1,
                stage1024_warmup=1,
                stage2048_warmup=1,
                stage256_eval_interval=5,
                stage1024_eval_interval=5,
                stage2048_eval_interval=5,
                stage256_log_interval=1,
                stage1024_log_interval=1,
                stage2048_log_interval=1,
                stage256_save_interval=5,
                stage1024_save_interval=10,
                stage2048_save_interval=15,
                run_benchmark=True,
                run_synthetic=False,
            )
            self.deterministic_eval(
                checkpoint=result["checkpoint"],
                output_path=base / "det_eval_ctx2048.json",
                override_block_size=2048,
                override_micro_batch_size=2,
                eval_batches=10,
            )

    def invoke_stage1_phase(self) -> None:
        self.log("=== Phase: stage1 ===")
        groups200 = [
            {"prefix": "mvp_dense_wide400_200", "experiment": self.project_root / "configs/experiments/dense.yaml", "hidden": 400},
            {"prefix": "mvp_gated_wide400_200", "experiment": self.project_root / "configs/experiments/gated.yaml", "hidden": 400},
            {"prefix": "mvp_static_uniform20_wide400_200", "experiment": self.project_root / "configs/experiments/static.yaml", "hidden": 400},
            {"prefix": "mvp_hybrid_uniform20_wide416_200", "experiment": self.project_root / "configs/experiments/hybrid_uniform20.yaml", "hidden": 416},
        ]
        tiny_overrides = self.common_data_overrides(self.tiny_data)
        for group in groups200:
            for seed in THREE_SEEDS:
                run_dir = self.run_root / f"{group['prefix']}{SEED_SUFFIX_3[seed]}"
                self.train_run(
                    experiment_config=group["experiment"],
                    compute_config=self.compute_stage256,
                    output_dir=run_dir,
                    seed=seed,
                    num_layers=8,
                    num_heads=8,
                    hidden_size=group["hidden"],
                    block_size=256,
                    max_steps=200,
                    warmup_steps=100,
                    eval_interval=50,
                    log_interval=50,
                    save_interval=200,
                    micro_batch_size=16,
                    grad_accum=1,
                    extra_overrides=tiny_overrides,
                )
                self.deterministic_eval(
                    checkpoint=self.resolve_checkpoint(run_dir),
                    output_path=run_dir / "det_eval_fixed50.json",
                    override_micro_batch_size=4,
                    eval_batches=50,
                )

        groups400_resume = [
            {"prefix": "mvp_dense_wide400_400", "source_prefix": "mvp_dense_wide400_200", "experiment": self.project_root / "configs/experiments/dense.yaml", "hidden": 400},
            {"prefix": "mvp_gated_wide400_400", "source_prefix": "mvp_gated_wide400_200", "experiment": self.project_root / "configs/experiments/gated.yaml", "hidden": 400},
            {"prefix": "mvp_hybrid_uniform20_wide416_400", "source_prefix": "mvp_hybrid_uniform20_wide416_200", "experiment": self.project_root / "configs/experiments/hybrid_uniform20.yaml", "hidden": 416},
        ]
        for group in groups400_resume:
            for seed in THREE_SEEDS:
                run_dir = self.run_root / f"{group['prefix']}{SEED_SUFFIX_3[seed]}"
                source_dir = self.run_root / f"{group['source_prefix']}{SEED_SUFFIX_3[seed]}"
                self.train_run(
                    experiment_config=group["experiment"],
                    compute_config=self.compute_stage256,
                    output_dir=run_dir,
                    seed=seed,
                    num_layers=8,
                    num_heads=8,
                    hidden_size=group["hidden"],
                    block_size=256,
                    max_steps=400,
                    warmup_steps=100,
                    eval_interval=100,
                    log_interval=100,
                    save_interval=400,
                    micro_batch_size=16,
                    grad_accum=1,
                    resume_from=self.resolve_checkpoint(source_dir),
                    extra_overrides=tiny_overrides,
                )
                self.deterministic_eval(
                    checkpoint=self.resolve_checkpoint(run_dir),
                    output_path=run_dir / "det_eval_fixed50.json",
                    override_micro_batch_size=4,
                    eval_batches=50,
                )

        groups400_scratch = [
            {"prefix": "mvp_dense_wide400_400_seed17", "seed": 17, "experiment": self.project_root / "configs/experiments/dense.yaml", "hidden": 400},
            {"prefix": "mvp_dense_wide400_400_seed123", "seed": 123, "experiment": self.project_root / "configs/experiments/dense.yaml", "hidden": 400},
            {"prefix": "mvp_gated_wide400_400_seed17", "seed": 17, "experiment": self.project_root / "configs/experiments/gated.yaml", "hidden": 400},
            {"prefix": "mvp_gated_wide400_400_seed123_retry", "seed": 123, "experiment": self.project_root / "configs/experiments/gated.yaml", "hidden": 400},
            {"prefix": "mvp_hybrid_uniform20_wide416_400_seed17", "seed": 17, "experiment": self.project_root / "configs/experiments/hybrid_uniform20.yaml", "hidden": 416},
            {"prefix": "mvp_hybrid_uniform20_wide416_400_seed123", "seed": 123, "experiment": self.project_root / "configs/experiments/hybrid_uniform20.yaml", "hidden": 416},
        ]
        for item in groups400_scratch:
            run_dir = self.run_root / item["prefix"]
            self.train_run(
                experiment_config=item["experiment"],
                compute_config=self.compute_stage256,
                output_dir=run_dir,
                seed=item["seed"],
                num_layers=8,
                num_heads=8,
                hidden_size=item["hidden"],
                block_size=256,
                max_steps=400,
                warmup_steps=100,
                eval_interval=100,
                log_interval=100,
                save_interval=400,
                micro_batch_size=16,
                grad_accum=1,
                extra_overrides=tiny_overrides,
            )
            self.deterministic_eval(
                checkpoint=self.resolve_checkpoint(run_dir),
                output_path=run_dir / "det_eval_fixed50.json",
                override_micro_batch_size=4,
                eval_batches=50,
            )

    def invoke_formal_main_phase(self) -> None:
        self.log("=== Phase: formal_main ===")
        tiny_overrides = self.common_data_overrides(self.tiny_data)
        stage2_groups = [
            {"key": "dense", "prefix200": "stage2_dense_rope_wide400_200", "prefix400": "stage2_dense_rope_wide400_400", "experiment": self.project_root / "configs/experiments/dense.yaml", "hidden": 400},
            {"key": "gated", "prefix200": "stage2_gated_rope_wide400_200", "prefix400": "stage2_gated_rope_wide400_400", "experiment": self.project_root / "configs/experiments/gated.yaml", "hidden": 400},
            {"key": "hybrid", "prefix200": "stage2_hybrid_rope_uniform20_wide416_200", "prefix400": "stage2_hybrid_rope_uniform20_wide416_400", "experiment": self.project_root / "configs/experiments/hybrid_uniform20.yaml", "hidden": 416},
        ]
        for group in stage2_groups:
            for seed in THREE_SEEDS:
                run200 = self.run_root / f"{group['prefix200']}{SEED_SUFFIX_3[seed]}"
                self.train_run(
                    experiment_config=group["experiment"],
                    compute_config=self.compute_stage256,
                    output_dir=run200,
                    seed=seed,
                    num_layers=8,
                    num_heads=8,
                    hidden_size=group["hidden"],
                    block_size=256,
                    max_steps=200,
                    warmup_steps=100,
                    eval_interval=50,
                    log_interval=50,
                    save_interval=200,
                    micro_batch_size=16,
                    grad_accum=1,
                    position_encoding="rope",
                    max_position_embeddings=512,
                    extra_overrides=tiny_overrides,
                )
                self.deterministic_eval(checkpoint=self.resolve_checkpoint(run200), output_path=run200 / "det_eval_ctx256.json", override_block_size=256, override_micro_batch_size=4, eval_batches=50)
                self.deterministic_eval(checkpoint=self.resolve_checkpoint(run200), output_path=run200 / "det_eval_ctx512.json", override_block_size=512, override_micro_batch_size=4, eval_batches=50)

                run400 = self.run_root / f"{group['prefix400']}{SEED_SUFFIX_3[seed]}"
                self.train_run(
                    experiment_config=group["experiment"],
                    compute_config=self.compute_stage256,
                    output_dir=run400,
                    seed=seed,
                    num_layers=8,
                    num_heads=8,
                    hidden_size=group["hidden"],
                    block_size=256,
                    max_steps=400,
                    warmup_steps=100,
                    eval_interval=100,
                    log_interval=100,
                    save_interval=400,
                    micro_batch_size=16,
                    grad_accum=1,
                    position_encoding="rope",
                    max_position_embeddings=512,
                    resume_from=self.resolve_checkpoint(run200),
                    extra_overrides=tiny_overrides,
                )
                self.deterministic_eval(checkpoint=self.resolve_checkpoint(run400), output_path=run400 / "det_eval_ctx256.json", override_block_size=256, override_micro_batch_size=4, eval_batches=50)
                self.deterministic_eval(checkpoint=self.resolve_checkpoint(run400), output_path=run400 / "det_eval_ctx512.json", override_block_size=512, override_micro_batch_size=4, eval_batches=50)

                formal_seed_root = self.run_root / f"formal_seed{seed}"
                benchmark_dir = self.benchmark_root / "formal" / f"seed{seed}" / group["key"]
                self.train_run(
                    experiment_config=group["experiment"],
                    compute_config=self.compute_long,
                    output_dir=formal_seed_root / f"{group['key']}_stage1024",
                    seed=seed,
                    num_layers=8,
                    num_heads=8,
                    hidden_size=group["hidden"],
                    block_size=1024,
                    max_steps=700,
                    warmup_steps=30,
                    eval_interval=50,
                    log_interval=25,
                    save_interval=700,
                    micro_batch_size=8,
                    grad_accum=2,
                    position_encoding="rope",
                    max_position_embeddings=2048,
                    resume_from=self.resolve_checkpoint(run400),
                    extra_overrides=tiny_overrides,
                )
                self.train_run(
                    experiment_config=group["experiment"],
                    compute_config=self.compute_long,
                    output_dir=formal_seed_root / f"{group['key']}_stage2048",
                    seed=seed,
                    num_layers=8,
                    num_heads=8,
                    hidden_size=group["hidden"],
                    block_size=2048,
                    max_steps=900,
                    warmup_steps=20,
                    eval_interval=50,
                    log_interval=25,
                    save_interval=900,
                    micro_batch_size=4,
                    grad_accum=2,
                    position_encoding="rope",
                    max_position_embeddings=2048,
                    resume_from=self.resolve_checkpoint(formal_seed_root / f"{group['key']}_stage1024"),
                    extra_overrides=tiny_overrides,
                )
                checkpoint = self.resolve_checkpoint(formal_seed_root / f"{group['key']}_stage2048")
                self.ppl_sweep(checkpoint=checkpoint, output_dir=benchmark_dir, benchmark_config=self.benchmark_config_2048, benchmark_compute=self.benchmark_compute_2048, eval_tag="formal_2048")
                self.synthetic_benchmark(checkpoint=checkpoint, output_dir=benchmark_dir, benchmark_config=self.benchmark_config_2048, benchmark_compute=self.benchmark_compute_2048, eval_tag="formal_2048")

    def invoke_uniform_scan_phase(self) -> None:
        self.log("=== Phase: uniform_scan ===")
        tiny_overrides = self.common_data_overrides(self.tiny_data)
        for seed in THREE_SEEDS:
            item = self.uniform10_candidate_paths(seed)
            self.run_rope_chain(
                stage256_dir=item["base256"],
                stage1024_dir=item["stage1024"],
                stage2048_dir=item["stage2048"],
                benchmark_dir=item["benchmark"],
                experiment_config=self.project_root / "configs/experiments/hybrid_uniform10.yaml",
                seed=seed,
                hidden_size=416,
                data_overrides=tiny_overrides,
            )

        self.run_rope_chain(
            stage256_dir=self.run_root / "scan_hybrid_uniform30_rope_wide416_400",
            stage1024_dir=self.run_root / "scan_hybrid_uniform30_stage1024",
            stage2048_dir=self.run_root / "scan_hybrid_uniform30_stage2048",
            benchmark_dir=self.benchmark_root / "hybrid_uniform30_candidate_seed1337",
            experiment_config=self.project_root / "configs/experiments/hybrid_uniform30.yaml",
            seed=1337,
            hidden_size=416,
            data_overrides=tiny_overrides,
        )

    def invoke_fair400_phase(self) -> None:
        self.log("=== Phase: fair400 ===")
        tiny_overrides = self.common_data_overrides(self.tiny_data)
        for seed in THREE_SEEDS:
            prefix = f"hybrid_uniform10_fair400_seed{seed}"
            self.run_rope_chain(
                stage256_dir=self.run_root / f"{prefix}_rope256_400",
                stage1024_dir=self.run_root / f"{prefix}_stage1024",
                stage2048_dir=self.run_root / f"{prefix}_stage2048",
                benchmark_dir=self.benchmark_root / prefix,
                experiment_config=self.project_root / "configs/experiments/hybrid_uniform10.yaml",
                seed=seed,
                hidden_size=400,
                data_overrides=tiny_overrides,
            )

    def invoke_matched_perf_phase(self) -> None:
        self.log("=== Phase: matched_perf ===")
        tiny_overrides = self.common_data_overrides(self.tiny_data)
        for seed in THREE_SEEDS:
            prefix = f"matched_perf_uniform10_w384_seed{seed}"
            self.run_rope_chain(
                stage256_dir=self.run_root / f"{prefix}_rope256_400",
                stage1024_dir=self.run_root / f"{prefix}_stage1024",
                stage2048_dir=self.run_root / f"{prefix}_stage2048",
                benchmark_dir=self.benchmark_root / prefix,
                experiment_config=self.project_root / "configs/experiments/hybrid_uniform10.yaml",
                seed=seed,
                hidden_size=384,
                data_overrides=tiny_overrides,
            )

        probes = [
            {"tag": "w368", "seed": 1337, "hidden": 368, "heads": 8},
            {"tag": "w200_h4", "seed": 1337, "hidden": 200, "heads": 4},
            {"tag": "w100_h2", "seed": 1337, "hidden": 100, "heads": 2},
        ]
        for probe in probes:
            prefix = f"matched_perf_uniform10_{probe['tag']}_seed{probe['seed']}"
            self.run_rope_chain(
                stage256_dir=self.run_root / f"{prefix}_rope256_400",
                stage1024_dir=self.run_root / f"{prefix}_stage1024",
                stage2048_dir=self.run_root / f"{prefix}_stage2048",
                benchmark_dir=self.benchmark_root / prefix,
                experiment_config=self.project_root / "configs/experiments/hybrid_uniform10.yaml",
                seed=probe["seed"],
                hidden_size=probe["hidden"],
                num_heads=probe["heads"],
                data_overrides=tiny_overrides,
            )

    def invoke_mechanism_phase(self) -> None:
        self.log("=== Phase: mechanism ===")
        manifest = {
            "title": "Formal RoPE-2048 mechanism analysis",
            "seeds": THREE_SEEDS,
            "lengths": [256, 512, 1024, 2048],
            "models": {
                "dense": {
                    "color": COLORS["dense"],
                    "benchmark_paths": {
                        str(seed): str(self.benchmark_root / "formal" / f"seed{seed}" / "dense" / "ppl_sweep_formal_2048.json")
                        for seed in THREE_SEEDS
                    },
                },
                "gated": {
                    "color": COLORS["gated"],
                    "benchmark_paths": {
                        str(seed): str(self.benchmark_root / "formal" / f"seed{seed}" / "gated" / "ppl_sweep_formal_2048.json")
                        for seed in THREE_SEEDS
                    },
                    "checkpoint_paths": {
                        str(seed): str(self.resolve_checkpoint(self.run_root / f"formal_seed{seed}" / "gated_stage2048"))
                        for seed in THREE_SEEDS
                    },
                },
                "hybrid": {
                    "color": COLORS["hybrid"],
                    "benchmark_paths": {
                        str(seed): str(self.benchmark_root / f"hybrid_uniform10_candidate_seed{seed}" / "ppl_sweep_formal_2048.json")
                        for seed in THREE_SEEDS
                    },
                    "checkpoint_paths": {
                        str(seed): str(self.resolve_checkpoint(self.uniform10_candidate_paths(seed)["stage2048"]))
                        for seed in THREE_SEEDS
                    },
                },
            },
        }
        manifest_path = self.manifest_root / "formal_rope2048_patterns.json"
        self.write_json(manifest_path, manifest)
        self.run_conda_python(
            [
                "analysis/analyze_formal_rope2048_patterns_manifest.py",
                "--manifest",
                self.to_config_path(manifest_path),
                "--output-dir",
                self.to_config_path(self.analysis_root / "tinystories_mechanism"),
                "--eval-batches",
                "12",
            ],
            streaming=True,
        )

    def invoke_ffn_ablation_phase(self) -> None:
        self.log("=== Phase: ffn_ablation ===")
        tiny_overrides = self.common_data_overrides(self.tiny_data)
        for seed in THREE_SEEDS:
            prefix = f"hybrid_uniform10_ffnonly400_seed{seed}"
            self.run_rope_chain(
                stage256_dir=self.run_root / f"{prefix}_rope256_400",
                stage1024_dir=self.run_root / f"{prefix}_stage1024",
                stage2048_dir=self.run_root / f"{prefix}_stage2048",
                benchmark_dir=self.benchmark_root / prefix,
                experiment_config=self.project_root / "configs/experiments/hybrid_uniform10_ffnonly.yaml",
                seed=seed,
                hidden_size=400,
                data_overrides=tiny_overrides,
            )

    def invoke_wikitext_phase(self) -> None:
        self.log("=== Phase: wikitext103_raw ===")
        wiki_overrides = self.common_data_overrides(
            self.wikitext_data,
            dataset_name="Salesforce/wikitext",
            dataset_config_name="wikitext-103-raw-v1",
            text_column="text",
        )
        model_specs = [
            {"key": "dense", "experiment": self.project_root / "configs/experiments/dense.yaml", "hidden": 400},
            {"key": "gated", "experiment": self.project_root / "configs/experiments/gated.yaml", "hidden": 400},
            {"key": "hybrid_fair400", "experiment": self.project_root / "configs/experiments/hybrid_uniform10.yaml", "hidden": 400},
            {"key": "hybrid_w416", "experiment": self.project_root / "configs/experiments/hybrid_uniform10.yaml", "hidden": 416},
        ]
        for seed in THREE_SEEDS:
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

    def invoke_c4_confirm_phase(self) -> None:
        self.log("=== Phase: c4_confirm ===")
        c4_overrides = self.common_data_overrides(
            self.c4_data,
            dataset_name="allenai/c4",
            dataset_config_name="en",
            text_column="text",
        )
        model_specs = [
            {"key": "dense", "experiment": self.project_root / "configs/experiments/dense.yaml", "hidden": 400},
            {"key": "gated", "experiment": self.project_root / "configs/experiments/gated.yaml", "hidden": 400},
            {"key": "hybrid_fair400", "experiment": self.project_root / "configs/experiments/hybrid_uniform10.yaml", "hidden": 400},
            {"key": "hybrid_w416", "experiment": self.project_root / "configs/experiments/hybrid_uniform10.yaml", "hidden": 416},
        ]
        for spec in model_specs:
            base = self.run_root / "c4_confirm_seed1337" / spec["key"]
            benchmark_dir = self.benchmark_root / "c4_confirm_seed1337" / spec["key"]
            self.run_rope_chain(
                stage256_dir=base / "stage256",
                stage1024_dir=base / "stage1024",
                stage2048_dir=base / "stage2048",
                benchmark_dir=benchmark_dir,
                experiment_config=spec["experiment"],
                seed=1337,
                hidden_size=spec["hidden"],
                data_overrides=c4_overrides,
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
            )

    def invoke_c4_4096_phase(self) -> None:
        self.log("=== Phase: c4_4096 ===")
        c4_overrides = self.common_data_overrides(
            self.c4_data,
            dataset_name="allenai/c4",
            dataset_config_name="en",
            text_column="text",
        )
        specs = [
            {"key": "dense", "experiment": self.project_root / "configs/experiments/dense.yaml", "hidden": 400},
            {"key": "gated", "experiment": self.project_root / "configs/experiments/gated.yaml", "hidden": 400},
            {"key": "hybrid_fair400", "experiment": self.project_root / "configs/experiments/hybrid_uniform10.yaml", "hidden": 400},
        ]
        for spec in specs:
            self.run_4096_continuation(
                source_stage2048_dir=self.c4_confirm_stage_path(spec["key"], "stage2048"),
                stage4096_dir=self.run_root / "c4_4096_confirm_seed1337" / spec["key"] / "stage4096",
                benchmark_dir=self.benchmark_root / "c4_4096_confirm_seed1337" / spec["key"],
                experiment_config=spec["experiment"],
                seed=1337,
                hidden_size=spec["hidden"],
                data_overrides=c4_overrides,
            )

    def invoke_c4_large_width_phase(self) -> None:
        self.log("=== Phase: c4_large_width ===")
        c4_overrides = self.common_data_overrides(
            self.c4_data,
            dataset_name="allenai/c4",
            dataset_config_name="en",
            text_column="text",
        )
        specs = [
            {"key": "dense_w512", "experiment": self.project_root / "configs/experiments/dense.yaml", "hidden": 512, "extra": []},
            {"key": "gated_w512", "experiment": self.project_root / "configs/experiments/gated.yaml", "hidden": 512, "extra": []},
            {"key": "hybrid_w544_u05", "experiment": self.project_root / "configs/experiments/hybrid_uniform10.yaml", "hidden": 544, "extra": ["sparse.global_sparsity=0.05"]},
            {"key": "hybrid_w544_u10", "experiment": self.project_root / "configs/experiments/hybrid_uniform10.yaml", "hidden": 544, "extra": ["sparse.global_sparsity=0.10"]},
            {"key": "hybrid_w544_u15", "experiment": self.project_root / "configs/experiments/hybrid_uniform10.yaml", "hidden": 544, "extra": ["sparse.global_sparsity=0.15"]},
        ]
        for spec in specs:
            base = self.run_root / "c4_large_width_seed1337" / spec["key"]
            benchmark_dir = self.benchmark_root / "c4_large_width_seed1337" / spec["key"]
            self.run_rope_chain(
                stage256_dir=base / "stage256",
                stage1024_dir=base / "stage1024",
                stage2048_dir=base / "stage2048",
                benchmark_dir=benchmark_dir,
                experiment_config=spec["experiment"],
                seed=1337,
                hidden_size=spec["hidden"],
                data_overrides=c4_overrides,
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
            )

    def run_summary_manifest(self, manifest_name: str, manifest: dict[str, Any], output_dir: Path) -> None:
        manifest_path = self.manifest_root / f"{manifest_name}.json"
        self.write_json(manifest_path, manifest)
        self.run_conda_python(
            [
                "analysis/summarize_long_context_manifest.py",
                "--manifest",
                self.to_config_path(manifest_path),
                "--output-dir",
                self.to_config_path(output_dir),
            ],
            streaming=True,
        )

    def invoke_summaries_phase(self) -> None:
        self.log("=== Phase: summaries ===")
        self.run_conda_python(
            [
                "analysis/summarize_hybrid_results.py",
                "--runs-root",
                self.to_config_path(self.run_root),
                "--output-dir",
                self.to_config_path(self.analysis_root / "tinystories_stage1"),
            ],
            streaming=True,
        )
        self.run_conda_python(
            [
                "analysis/summarize_rope_stage2.py",
                "--runs-root",
                self.to_config_path(self.run_root),
                "--output-dir",
                self.to_config_path(self.analysis_root / "tinystories_rope_stage2"),
            ],
            streaming=True,
        )
        self.run_conda_python(
            [
                "analysis/summarize_long_context_formal_multiseed.py",
                "--benchmark-root",
                self.to_config_path(self.benchmark_root / "formal"),
                "--seeds",
                "1337",
                "2024",
                "3407",
                "--output-dir",
                self.to_config_path(self.analysis_root / "tinystories_formal_main_multiseed"),
            ],
            streaming=True,
        )

        followup_root = self.analysis_root / "tinystories_followups"
        self.run_summary_manifest(
            "uniform10_candidate",
            {
                "summary_name": "uniform10_candidate_summary",
                "title": "Uniform10 operating-point candidate",
                "plot_title": "Uniform10 candidate (RoPE-2048, 3 seeds)",
                "lengths": [256, 512, 1024, 2048],
                "groups": [
                    {
                        "key": "hybrid_uniform10",
                        "label": "Hybrid w416 uniform10",
                        "color": COLORS["hybrid_uniform10"],
                        "paths": [str(self.benchmark_root / f"hybrid_uniform10_candidate_seed{seed}" / "ppl_sweep_formal_2048.json") for seed in THREE_SEEDS],
                    }
                ],
            },
            followup_root / "uniform10_candidate",
        )
        self.run_summary_manifest(
            "uniform30_candidate",
            {
                "summary_name": "uniform30_candidate_summary",
                "title": "Uniform30 operating-point candidate",
                "plot_title": "Uniform30 candidate (RoPE-2048, 1 seed)",
                "lengths": [256, 512, 1024, 2048],
                "groups": [
                    {
                        "key": "hybrid_uniform30",
                        "label": "Hybrid w416 uniform30",
                        "color": COLORS["hybrid_uniform30"],
                        "paths": [str(self.benchmark_root / "hybrid_uniform30_candidate_seed1337" / "ppl_sweep_formal_2048.json")],
                    }
                ],
            },
            followup_root / "uniform30_candidate",
        )
        self.run_summary_manifest(
            "fair400",
            {
                "summary_name": "fair400_summary",
                "title": "Uniform10 fairness control",
                "plot_title": "Uniform10 fairness control (RoPE-2048, 3 seeds)",
                "lengths": [256, 512, 1024, 2048],
                "groups": [
                    {"key": "dense", "label": "Dense w400", "color": COLORS["dense"], "paths": [str(self.benchmark_root / "formal" / f"seed{seed}" / "dense" / "ppl_sweep_formal_2048.json") for seed in THREE_SEEDS]},
                    {"key": "gated", "label": "Gated-only w400", "color": COLORS["gated"], "paths": [str(self.benchmark_root / "formal" / f"seed{seed}" / "gated" / "ppl_sweep_formal_2048.json") for seed in THREE_SEEDS]},
                    {"key": "hybrid_fair400", "label": "Hybrid fair400", "color": COLORS["hybrid_fair400"], "paths": [str(self.benchmark_root / f"hybrid_uniform10_fair400_seed{seed}" / "ppl_sweep_formal_2048.json") for seed in THREE_SEEDS]},
                    {"key": "hybrid_w416", "label": "Hybrid w416 uniform10", "color": COLORS["hybrid_w416"], "paths": [str(self.benchmark_root / f"hybrid_uniform10_candidate_seed{seed}" / "ppl_sweep_formal_2048.json") for seed in THREE_SEEDS]},
                ],
                "pairwise": [["hybrid_fair400", "dense"], ["hybrid_fair400", "gated"], ["hybrid_fair400", "hybrid_w416"]],
            },
            followup_root / "fair400",
        )
        self.run_summary_manifest(
            "matched_perf",
            {
                "summary_name": "matched_perf_summary",
                "title": "Matched-performance width sweep",
                "plot_title": "Matched-performance width sweep",
                "lengths": [256, 512, 1024, 2048],
                "groups": [
                    {"key": "dense", "label": "Dense w400", "color": COLORS["dense"], "paths": [str(self.benchmark_root / "formal" / f"seed{seed}" / "dense" / "ppl_sweep_formal_2048.json") for seed in THREE_SEEDS]},
                    {"key": "gated", "label": "Gated-only w400", "color": COLORS["gated"], "paths": [str(self.benchmark_root / "formal" / f"seed{seed}" / "gated" / "ppl_sweep_formal_2048.json") for seed in THREE_SEEDS]},
                    {"key": "hybrid_fair400", "label": "Hybrid fair400", "color": COLORS["hybrid_fair400"], "paths": [str(self.benchmark_root / f"hybrid_uniform10_fair400_seed{seed}" / "ppl_sweep_formal_2048.json") for seed in THREE_SEEDS]},
                    {"key": "w384", "label": "Hybrid w384", "color": COLORS["w384"], "paths": [str(self.benchmark_root / f"matched_perf_uniform10_w384_seed{seed}" / "ppl_sweep_formal_2048.json") for seed in THREE_SEEDS]},
                    {"key": "w368", "label": "Hybrid w368", "color": COLORS["w368"], "paths": [str(self.benchmark_root / "matched_perf_uniform10_w368_seed1337" / "ppl_sweep_formal_2048.json")]},
                    {"key": "w200_h4", "label": "Hybrid w200 h4", "color": COLORS["w200_h4"], "paths": [str(self.benchmark_root / "matched_perf_uniform10_w200_h4_seed1337" / "ppl_sweep_formal_2048.json")]},
                    {"key": "w100_h2", "label": "Hybrid w100 h2", "color": COLORS["w100_h2"], "paths": [str(self.benchmark_root / "matched_perf_uniform10_w100_h2_seed1337" / "ppl_sweep_formal_2048.json")]},
                ],
            },
            followup_root / "matched_perf",
        )
        self.run_summary_manifest(
            "ffn_ablation",
            {
                "summary_name": "ffn_ablation_summary",
                "title": "FFN-only ablation",
                "plot_title": "FFN-only vs FFN+W_O",
                "lengths": [256, 512, 1024, 2048],
                "groups": [
                    {"key": "gated", "label": "Gated-only w400", "color": COLORS["gated"], "paths": [str(self.benchmark_root / "formal" / f"seed{seed}" / "gated" / "ppl_sweep_formal_2048.json") for seed in THREE_SEEDS]},
                    {"key": "hybrid_fair400", "label": "Hybrid fair400", "color": COLORS["hybrid_fair400"], "paths": [str(self.benchmark_root / f"hybrid_uniform10_fair400_seed{seed}" / "ppl_sweep_formal_2048.json") for seed in THREE_SEEDS]},
                    {"key": "ffnonly400", "label": "Hybrid FFN-only", "color": COLORS["ffnonly400"], "paths": [str(self.benchmark_root / f"hybrid_uniform10_ffnonly400_seed{seed}" / "ppl_sweep_formal_2048.json") for seed in THREE_SEEDS]},
                ],
                "pairwise": [["hybrid_fair400", "ffnonly400"], ["ffnonly400", "gated"], ["hybrid_fair400", "gated"]],
            },
            followup_root / "ffn_ablation",
        )
        self.run_summary_manifest(
            "wikitext103_raw_3seed",
            {
                "summary_name": "wikitext103_raw_3seed_summary",
                "title": "WikiText-103 raw 3-seed confirmatory run",
                "plot_title": "WikiText-103 raw 3-seed confirmatory run",
                "lengths": [256, 512, 1024, 2048],
                "groups": [
                    {"key": "dense", "label": "Dense w400", "color": COLORS["dense"], "paths": [str(self.benchmark_root / "wikitext103_raw" / f"seed{seed}" / "dense" / "ppl_sweep_formal_2048.json") for seed in THREE_SEEDS]},
                    {"key": "gated", "label": "Gated-only w400", "color": COLORS["gated"], "paths": [str(self.benchmark_root / "wikitext103_raw" / f"seed{seed}" / "gated" / "ppl_sweep_formal_2048.json") for seed in THREE_SEEDS]},
                    {"key": "hybrid_fair400", "label": "Hybrid fair400", "color": COLORS["hybrid_fair400"], "paths": [str(self.benchmark_root / "wikitext103_raw" / f"seed{seed}" / "hybrid_fair400" / "ppl_sweep_formal_2048.json") for seed in THREE_SEEDS]},
                    {"key": "hybrid_w416", "label": "Hybrid w416", "color": COLORS["hybrid_w416"], "paths": [str(self.benchmark_root / "wikitext103_raw" / f"seed{seed}" / "hybrid_w416" / "ppl_sweep_formal_2048.json") for seed in THREE_SEEDS]},
                ],
                "pairwise": [["hybrid_fair400", "dense"], ["hybrid_fair400", "gated"], ["hybrid_w416", "dense"], ["hybrid_w416", "gated"], ["hybrid_w416", "hybrid_fair400"]],
            },
            self.analysis_root / "wikitext103_raw_3seed",
        )
        self.run_summary_manifest(
            "c4_confirm",
            {
                "summary_name": "c4_confirm_summary",
                "title": "C4 confirmatory run",
                "plot_title": "C4 subset confirmatory run",
                "lengths": [256, 512, 1024, 2048],
                "groups": [
                    {"key": "dense", "label": "Dense", "color": COLORS["dense"], "paths": [str(self.benchmark_root / "c4_confirm_seed1337" / "dense" / "ppl_sweep_formal_2048.json")]},
                    {"key": "gated", "label": "Gated-only", "color": COLORS["gated"], "paths": [str(self.benchmark_root / "c4_confirm_seed1337" / "gated" / "ppl_sweep_formal_2048.json")]},
                    {"key": "hybrid_fair400", "label": "Hybrid fair400", "color": COLORS["hybrid_fair400"], "paths": [str(self.benchmark_root / "c4_confirm_seed1337" / "hybrid_fair400" / "ppl_sweep_formal_2048.json")]},
                    {"key": "hybrid_w416", "label": "Hybrid w416", "color": COLORS["hybrid_w416"], "paths": [str(self.benchmark_root / "c4_confirm_seed1337" / "hybrid_w416" / "ppl_sweep_formal_2048.json")]},
                ],
                "pairwise": [["hybrid_fair400", "dense"], ["hybrid_fair400", "gated"], ["hybrid_w416", "dense"], ["hybrid_w416", "gated"]],
            },
            self.analysis_root / "c4_confirm",
        )
        self.run_summary_manifest(
            "c4_4096",
            {
                "summary_name": "c4_4096_summary",
                "title": "C4 4096 continuation",
                "plot_title": "C4 4096 continuation",
                "lengths": [512, 1024, 2048, 4096],
                "groups": [
                    {"key": "dense", "label": "Dense", "color": COLORS["dense"], "paths": [str(self.benchmark_root / "c4_4096_confirm_seed1337" / "dense" / "ppl_sweep_formal_4096.json")]},
                    {"key": "gated", "label": "Gated-only", "color": COLORS["gated"], "paths": [str(self.benchmark_root / "c4_4096_confirm_seed1337" / "gated" / "ppl_sweep_formal_4096.json")]},
                    {"key": "hybrid_fair400", "label": "Hybrid fair400", "color": COLORS["hybrid_fair400"], "paths": [str(self.benchmark_root / "c4_4096_confirm_seed1337" / "hybrid_fair400" / "ppl_sweep_formal_4096.json")]},
                ],
                "pairwise": [["hybrid_fair400", "dense"], ["hybrid_fair400", "gated"], ["gated", "dense"]],
            },
            self.analysis_root / "c4_4096",
        )
        self.run_summary_manifest(
            "c4_large_width",
            {
                "summary_name": "c4_large_width_summary",
                "title": "C4 larger-width operating-point sweep",
                "plot_title": "C4 larger-width operating-point sweep",
                "lengths": [256, 512, 1024, 2048],
                "groups": [
                    {"key": "dense_w512", "label": "Dense w512", "color": COLORS["dense_w512"], "paths": [str(self.benchmark_root / "c4_large_width_seed1337" / "dense_w512" / "ppl_sweep_formal_2048.json")]},
                    {"key": "gated_w512", "label": "Gated w512", "color": COLORS["gated_w512"], "paths": [str(self.benchmark_root / "c4_large_width_seed1337" / "gated_w512" / "ppl_sweep_formal_2048.json")]},
                    {"key": "hybrid_w544_u05", "label": "Hybrid w544 u05", "color": COLORS["hybrid_w544_u05"], "paths": [str(self.benchmark_root / "c4_large_width_seed1337" / "hybrid_w544_u05" / "ppl_sweep_formal_2048.json")]},
                    {"key": "hybrid_w544_u10", "label": "Hybrid w544 u10", "color": COLORS["hybrid_w544_u10"], "paths": [str(self.benchmark_root / "c4_large_width_seed1337" / "hybrid_w544_u10" / "ppl_sweep_formal_2048.json")]},
                    {"key": "hybrid_w544_u15", "label": "Hybrid w544 u15", "color": COLORS["hybrid_w544_u15"], "paths": [str(self.benchmark_root / "c4_large_width_seed1337" / "hybrid_w544_u15" / "ppl_sweep_formal_2048.json")]},
                ],
                "pairwise": [["hybrid_w544_u05", "gated_w512"], ["hybrid_w544_u10", "gated_w512"], ["hybrid_w544_u15", "gated_w512"]],
            },
            self.analysis_root / "c4_large_width",
        )

    def invoke_tail_summaries_phase(self) -> None:
        self.log("=== Phase: tail_summaries ===")
        self.run_summary_manifest(
            "c4_4096",
            {
                "summary_name": "c4_4096_summary",
                "title": "C4 4096 continuation",
                "plot_title": "C4 4096 continuation",
                "lengths": [512, 1024, 2048, 4096],
                "groups": [
                    {"key": "dense", "label": "Dense", "color": COLORS["dense"], "paths": [str(self.benchmark_root / "c4_4096_confirm_seed1337" / "dense" / "ppl_sweep_formal_4096.json")]},
                    {"key": "gated", "label": "Gated-only", "color": COLORS["gated"], "paths": [str(self.benchmark_root / "c4_4096_confirm_seed1337" / "gated" / "ppl_sweep_formal_4096.json")]},
                    {"key": "hybrid_fair400", "label": "Hybrid fair400", "color": COLORS["hybrid_fair400"], "paths": [str(self.benchmark_root / "c4_4096_confirm_seed1337" / "hybrid_fair400" / "ppl_sweep_formal_4096.json")]},
                ],
                "pairwise": [["hybrid_fair400", "dense"], ["hybrid_fair400", "gated"], ["gated", "dense"]],
            },
            self.analysis_root / "c4_4096",
        )
        self.run_summary_manifest(
            "c4_large_width",
            {
                "summary_name": "c4_large_width_summary",
                "title": "C4 larger-width operating-point sweep",
                "plot_title": "C4 larger-width operating-point sweep",
                "lengths": [256, 512, 1024, 2048],
                "groups": [
                    {"key": "dense_w512", "label": "Dense w512", "color": COLORS["dense_w512"], "paths": [str(self.benchmark_root / "c4_large_width_seed1337" / "dense_w512" / "ppl_sweep_formal_2048.json")]},
                    {"key": "gated_w512", "label": "Gated w512", "color": COLORS["gated_w512"], "paths": [str(self.benchmark_root / "c4_large_width_seed1337" / "gated_w512" / "ppl_sweep_formal_2048.json")]},
                    {"key": "hybrid_w544_u05", "label": "Hybrid w544 u05", "color": COLORS["hybrid_w544_u05"], "paths": [str(self.benchmark_root / "c4_large_width_seed1337" / "hybrid_w544_u05" / "ppl_sweep_formal_2048.json")]},
                    {"key": "hybrid_w544_u10", "label": "Hybrid w544 u10", "color": COLORS["hybrid_w544_u10"], "paths": [str(self.benchmark_root / "c4_large_width_seed1337" / "hybrid_w544_u10" / "ppl_sweep_formal_2048.json")]},
                    {"key": "hybrid_w544_u15", "label": "Hybrid w544 u15", "color": COLORS["hybrid_w544_u15"], "paths": [str(self.benchmark_root / "c4_large_width_seed1337" / "hybrid_w544_u15" / "ppl_sweep_formal_2048.json")]},
                ],
                "pairwise": [["hybrid_w544_u05", "gated_w512"], ["hybrid_w544_u10", "gated_w512"], ["hybrid_w544_u15", "gated_w512"]],
            },
            self.analysis_root / "c4_large_width",
        )

    def invoke_docx_index_phase(self) -> None:
        self.log("=== Phase: docx_index ===")
        entries = [
            {"type": "section", "key": "TinyStories Stage 1", "primary_artifact": str(self.analysis_root / "tinystories_stage1" / "hybrid_experiment_summary.json")},
            {"type": "section", "key": "TinyStories Formal RoPE-2048 Main", "primary_artifact": str(self.analysis_root / "tinystories_formal_main_multiseed" / "formal_2048_multiseed_summary.json")},
            {
                "type": "section",
                "key": "TinyStories Uniform10/Fair400/Matched/Ablation",
                "primary_artifacts": [
                    str(self.analysis_root / "tinystories_followups" / "uniform10_candidate" / "uniform10_candidate_summary.json"),
                    str(self.analysis_root / "tinystories_followups" / "fair400" / "fair400_summary.json"),
                    str(self.analysis_root / "tinystories_followups" / "matched_perf" / "matched_perf_summary.json"),
                    str(self.analysis_root / "tinystories_followups" / "ffn_ablation" / "ffn_ablation_summary.json"),
                ],
            },
            {"type": "section", "key": "TinyStories Mechanism Analysis", "primary_artifact": str(self.analysis_root / "tinystories_mechanism" / "formal_rope2048_pattern_summary.json")},
            {"type": "table", "key": "Table 11-1", "caption": "WikiText-103 raw 3-seed confirmatory run", "primary_artifact": str(self.analysis_root / "wikitext103_raw_3seed" / "wikitext103_raw_3seed_summary.json")},
            {"type": "table", "key": "Table 11-2", "caption": "C4 subset confirmatory run", "primary_artifact": str(self.analysis_root / "c4_confirm" / "c4_confirm_summary.json")},
            {"type": "table", "key": "Table 12-1", "caption": "Larger-model operating-point sweep on C4", "primary_artifact": str(self.analysis_root / "c4_large_width" / "c4_large_width_summary.json")},
            {"type": "table", "key": "Table 13-1", "caption": "4096 continuation on C4", "primary_artifact": str(self.analysis_root / "c4_4096" / "c4_4096_summary.json")},
        ]
        index_payload = {"docx_path": str(self.docx_path), "output_root": str(self.output_root), "entries": entries}
        index_dir = self.analysis_root / "docx_alignment"
        self.write_json(index_dir / "docx_result_index.json", index_payload)
        lines = ["# DOCX Alignment Index", "", f"- DOCX: {self.docx_path}", f"- Output root: {self.output_root}", ""]
        for entry in entries:
            lines.append(f"## {entry['key']}")
            if entry["type"] == "table":
                lines.append(f"- Caption: {entry['caption']}")
                lines.append(f"- Artifact: {entry['primary_artifact']}")
            else:
                artifact = entry.get("primary_artifact")
                if artifact:
                    lines.append(f"- Artifact: {artifact}")
                for item in entry.get("primary_artifacts", []):
                    lines.append(f"- Artifact: {item}")
            lines.append("")
        (index_dir / "docx_result_index.md").write_text("\n".join(lines), encoding="utf-8")

    def run(self) -> None:
        self.write_runtime_manifest()
        phase_order = [
            "preflight",
            "data_prep",
            "smoke",
            "stage1",
            "formal_main",
            "uniform_scan",
            "fair400",
            "matched_perf",
            "mechanism",
            "ffn_ablation",
            "wikitext",
            "c4_confirm",
            "c4_4096",
            "c4_large_width",
            "tail_summaries",
            "summaries",
            "docx_index",
        ]
        selected_phases = phase_order if "all" in self.args.phases else self.args.phases
        for phase in selected_phases:
            if phase == "preflight":
                self.invoke_preflight_phase()
            elif phase == "data_prep":
                self.invoke_data_prep_phase()
            elif phase == "smoke":
                self.invoke_smoke_phase()
            elif phase == "stage1":
                self.invoke_stage1_phase()
            elif phase == "formal_main":
                self.invoke_formal_main_phase()
            elif phase == "uniform_scan":
                self.invoke_uniform_scan_phase()
            elif phase == "fair400":
                self.invoke_fair400_phase()
            elif phase == "matched_perf":
                self.invoke_matched_perf_phase()
            elif phase == "mechanism":
                self.invoke_mechanism_phase()
            elif phase == "ffn_ablation":
                self.invoke_ffn_ablation_phase()
            elif phase == "wikitext":
                self.invoke_wikitext_phase()
            elif phase == "c4_confirm":
                self.invoke_c4_confirm_phase()
            elif phase == "c4_4096":
                self.invoke_c4_4096_phase()
            elif phase == "c4_large_width":
                self.invoke_c4_large_width_phase()
            elif phase == "tail_summaries":
                self.invoke_tail_summaries_phase()
            elif phase == "summaries":
                self.invoke_summaries_phase()
            elif phase == "docx_index":
                self.invoke_docx_index_phase()
            else:
                raise ValueError(f"Unsupported phase: {phase}")


def main() -> None:
    args = parse_args()
    runner = FullChain331Local5090(args)
    runner.run()


if __name__ == "__main__":
    main()
