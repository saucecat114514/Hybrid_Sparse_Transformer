from __future__ import annotations

import contextlib
import json
from pathlib import Path
from typing import Any, Dict, Iterator, Optional, Tuple

import torch
import yaml

from hybrid_sparse_transformer.config import config_from_dict
from hybrid_sparse_transformer.models import GPTLM
from hybrid_sparse_transformer.utils import load_checkpoint


def _read_yaml(path: str | Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


def merge_dicts(base: Dict[str, Any], update: Dict[str, Any]) -> Dict[str, Any]:
    merged = dict(base)
    for key, value in update.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = merge_dicts(merged[key], value)
        else:
            merged[key] = value
    return merged


def load_benchmark_config(config_path: str | Path, compute_config_path: Optional[str | Path] = None) -> Dict[str, Any]:
    config = _read_yaml(config_path)
    if compute_config_path is not None:
        config = merge_dicts(config, _read_yaml(compute_config_path))
    return config


def load_model_checkpoint(
    checkpoint_path: str | Path,
    override_block_size: Optional[int] = None,
) -> Tuple[GPTLM, Any, torch.device]:
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    config = config_from_dict(checkpoint["config"])
    max_context = config.model.max_position_embeddings or config.model.block_size
    if override_block_size is not None:
        if override_block_size > max_context:
            raise ValueError(f"Requested block size {override_block_size} exceeds model context limit {max_context}.")
        config.model.block_size = override_block_size

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = GPTLM(config).to(device)
    load_checkpoint(
        checkpoint_path,
        model=model,
        optimizer=None,
        scaler=None,
        map_location=device,
        restore_rng_state=False,
    )
    model.eval()
    return model, config, device


def get_dtype(dtype_name: str) -> Optional[torch.dtype]:
    mapping = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": None,
    }
    if dtype_name not in mapping:
        raise ValueError(f"Unsupported dtype: {dtype_name}")
    return mapping[dtype_name]


def autocast_context(device: torch.device, dtype_name: str) -> Iterator[None]:
    dtype = get_dtype(dtype_name)
    if device.type != "cuda" or dtype is None:
        return contextlib.nullcontext()
    return torch.autocast(device_type="cuda", dtype=dtype)


def batch_size_for_length(mapping: Dict[str, Any], length: int, default: int = 1) -> int:
    if not mapping:
        return default
    key = str(length)
    if key in mapping:
        return int(mapping[key])
    numeric_keys = sorted(int(item) for item in mapping.keys())
    for candidate in numeric_keys:
        if length <= candidate:
            return int(mapping[str(candidate)])
    return int(mapping[str(numeric_keys[-1])])


def append_jsonl(path: str | Path, row: Dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_seen_example_ids(path: str | Path) -> set[str]:
    path = Path(path)
    if not path.exists():
        return set()
    seen = set()
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if "example_id" in row:
                seen.add(str(row["example_id"]))
    return seen
