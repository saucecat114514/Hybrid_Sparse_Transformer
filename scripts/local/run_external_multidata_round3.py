from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path


PROJECT_ROOT = Path("C:/Users/19723/OneDrive/study/Paper/Network_Sparsity")
SCRIPTS_ROOT = PROJECT_ROOT / "scripts" / "local"
DEFAULT_PYTHON = Path("D:/tools/conda-envs/pytorch-cu128/python.exe")
DEFAULT_RESULTS_ROOT = PROJECT_ROOT / "results" / "paper_ready_5090_20260416_seed6_multidata"
DEFAULT_TAG = "20260416"


DATASETS = {
    "tinystories": {
        "data_dir": "E:/Network_Sparsity/data/tinystories",
        "dataset_label": "TinyStories memmap (GPT-2 ids)",
    },
    "wikitext103": {
        "data_dir": "E:/Network_Sparsity/data/wikitext103_raw",
        "dataset_label": "WikiText-103 raw memmap (GPT-2 ids)",
    },
}


BASELINES = [
    {
        "key": "mamba",
        "script": "run_c4_external_mamba_matched_budget_5090.py",
        "output_pattern": "E:/Network_Sparsity/external_retrain_mamba_{dataset}_{tag}",
        "extra_args": [],
    },
    {
        "key": "retnet",
        "script": "run_c4_external_retnet_matched_budget_5090.py",
        "output_pattern": "E:/Network_Sparsity/external_retrain_retnet_{dataset}_{tag}",
        "extra_args": [],
    },
    {
        "key": "transformer_ls",
        "script": "run_c4_external_transformer_ls_matched_budget_5090.py",
        "output_pattern": "E:/Network_Sparsity/external_retrain_transformer_ls_{dataset}_{tag}",
        "extra_args": [],
    },
    {
        "key": "mega",
        "script": "run_c4_external_mega_matched_budget_5090.py",
        "output_pattern": "E:/Network_Sparsity/external_retrain_mega_{dataset}_{tag}",
        "extra_args": [],
    },
    {
        "key": "transformer_xl",
        "script": "run_c4_external_transformer_xl_matched_budget_5090.py",
        "output_pattern": "E:/Network_Sparsity/external_retrain_transformer_xl_{dataset}_{tag}",
        "extra_args": [],
    },
    {
        "key": "hyena",
        "script": "run_c4_external_hyena_matched_budget_5090.py",
        "output_pattern": "E:/Network_Sparsity/external_retrain_hyena_{dataset}_{tag}",
        "extra_args": [],
    },
    {
        "key": "xlstm",
        "script": "run_c4_external_xlstm_matched_budget_5090.py",
        "output_pattern": "E:/Network_Sparsity/external_retrain_xlstm_{dataset}_{tag}",
        "extra_args": [],
    },
    {
        "key": "rwkv7",
        "script": "run_c4_external_rwkv7_matched_budget_5090.py",
        "output_pattern": "E:/Network_Sparsity/external_retrain_rwkv7_{dataset}_{tag}",
        "extra_args": ["--n-layer", "9", "--n-embd", "384"],
    },
    {
        "key": "longconv",
        "script": "run_c4_external_longconv_matched_budget_5090.py",
        "output_pattern": "E:/Network_Sparsity/external_retrain_longconv_{dataset}_{tag}",
        "extra_args": ["--d-model", "456", "--d-inner", "1824"],
    },
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the 9 external baselines on TinyStories and WikiText-103.")
    parser.add_argument("--python-exe", default=str(DEFAULT_PYTHON))
    parser.add_argument("--project-root", default=str(PROJECT_ROOT))
    parser.add_argument("--results-root", default=str(DEFAULT_RESULTS_ROOT))
    parser.add_argument("--tag", default=DEFAULT_TAG)
    parser.add_argument("--datasets", nargs="+", choices=sorted(DATASETS.keys()), default=list(DATASETS.keys()))
    parser.add_argument("--baselines", nargs="+", choices=[item["key"] for item in BASELINES], default=[item["key"] for item in BASELINES])
    parser.add_argument("--force-train", action="store_true")
    parser.add_argument("--force-eval", action="store_true")
    parser.add_argument("--skip-summary", action="store_true")
    return parser.parse_args()


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def load_status_rows(path: Path) -> list[dict[str, object]]:
    if not path.exists():
        return []
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return []
    runs = payload.get("runs")
    return list(runs) if isinstance(runs, list) else []


def acquire_lock(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        fd = os.open(str(path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError as exc:
        raise SystemExit(f"Runner lock already exists: {path}") from exc
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        handle.write(json.dumps({"pid": os.getpid(), "created_at": time.time()}, indent=2))


def release_lock(path: Path) -> None:
    if path.exists():
        path.unlink()


def prune_redundant_latest_checkpoints(output_root: Path) -> list[str]:
    removed: list[str] = []
    for latest_path in output_root.rglob("latest.pt"):
        best_path = latest_path.with_name("best.pt")
        if best_path.exists():
            latest_path.unlink()
            removed.append(str(latest_path.resolve()))
    return removed


def main() -> None:
    args = parse_args()
    project_root = Path(args.project_root)
    results_root = Path(args.results_root)
    results_root.mkdir(parents=True, exist_ok=True)
    lock_path = results_root / "external_multidata_runner.lock"
    acquire_lock(lock_path)
    logs_root = results_root / "logs"
    logs_root.mkdir(parents=True, exist_ok=True)

    try:
        baseline_map = {item["key"]: item for item in BASELINES}
        selected = [baseline_map[key] for key in args.baselines]
        status_path = results_root / "external_multidata_runner_status.json"
        existing_rows = load_status_rows(status_path)
        status_rows: list[dict[str, object]] = []
        status_index: dict[tuple[str, str], dict[str, object]] = {}
        for row in existing_rows:
            key = (str(row.get("dataset")), str(row.get("baseline")))
            status_index[key] = row
            status_rows.append(row)

        write_json(
            results_root / "external_multidata_runner_manifest.json",
            {
                "python_exe": str(Path(args.python_exe).resolve()),
                "project_root": str(project_root.resolve()),
                "results_root": str(results_root.resolve()),
                "tag": args.tag,
                "datasets": args.datasets,
                "baselines": args.baselines,
            },
        )

        for dataset_key in args.datasets:
            dataset_spec = DATASETS[dataset_key]
            for baseline in selected:
                output_root = baseline["output_pattern"].format(dataset=dataset_key, tag=args.tag)
                cmd = [
                    args.python_exe,
                    str(SCRIPTS_ROOT / baseline["script"]),
                    "--output-root",
                    output_root,
                    "--data-dir",
                    dataset_spec["data_dir"],
                    "--curriculum-profile",
                    "short2048",
                    "--dataset-label",
                    dataset_spec["dataset_label"],
                    *baseline["extra_args"],
                ]
                if baseline["key"] == "rwkv7":
                    cmd.extend(["--binidx-dir", f"E:/Network_Sparsity/data/{dataset_key}_rwkv_binidx"])
                if args.force_train:
                    cmd.append("--force-train")
                if args.force_eval:
                    cmd.append("--force-eval")

                log_prefix = f"{dataset_key}_{baseline['key']}"
                stdout_path = logs_root / f"{log_prefix}_stdout.log"
                stderr_path = logs_root / f"{log_prefix}_stderr.log"
                started_at = time.time()
                with open(stdout_path, "w", encoding="utf-8") as stdout_handle, open(stderr_path, "w", encoding="utf-8") as stderr_handle:
                    completed = subprocess.run(cmd, cwd=project_root, stdout=stdout_handle, stderr=stderr_handle, text=True)
                pruned_latest: list[str] = []
                if completed.returncode == 0:
                    pruned_latest = prune_redundant_latest_checkpoints(Path(output_root))
                updated_row = {
                    "dataset": dataset_key,
                    "baseline": baseline["key"],
                    "script": baseline["script"],
                    "output_root": output_root,
                    "command": cmd,
                    "returncode": int(completed.returncode),
                    "elapsed_sec": round(time.time() - started_at, 2),
                    "stdout_log": str(stdout_path.resolve()),
                    "stderr_log": str(stderr_path.resolve()),
                    "pruned_latest_checkpoints": pruned_latest,
                }
                row_key = (dataset_key, baseline["key"])
                if row_key in status_index:
                    existing_row = status_index[row_key]
                    existing_row.clear()
                    existing_row.update(updated_row)
                else:
                    status_rows.append(updated_row)
                    status_index[row_key] = updated_row
                write_json(status_path, {"runs": status_rows})

        failures = [row for row in status_rows if row["returncode"] != 0]
        if not args.skip_summary:
            summary_cmd = [
                args.python_exe,
                str(SCRIPTS_ROOT / "summarize_external_multidata_round3.py"),
                "--results-root",
                str(results_root),
            ]
            subprocess.run(summary_cmd, cwd=project_root, check=not failures)

        if failures:
            raise SystemExit(f"{len(failures)} external multidata runs failed; see external_multidata_runner_status.json")
    finally:
        release_lock(lock_path)


if __name__ == "__main__":
    main()
