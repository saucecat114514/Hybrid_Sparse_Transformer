from __future__ import annotations

import json
import os
import random
import time
import uuid
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import torch


def _safe_unlink(path: Path, retries: int = 12, delay_sec: float = 0.5) -> None:
    for attempt in range(retries):
        try:
            path.unlink()
            return
        except FileNotFoundError:
            return
        except PermissionError:
            if attempt == retries - 1:
                raise
            time.sleep(delay_sec)


def _safe_replace(src: Path, dst: Path, retries: int = 12, delay_sec: float = 0.5) -> None:
    for attempt in range(retries):
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if attempt == retries - 1:
                raise
            time.sleep(delay_sec)


def _unwrap_model(model: torch.nn.Module) -> torch.nn.Module:
    return getattr(model, "_orig_mod", model)


def _remap_state_dict_for_model(
    state_dict: Dict[str, Any],
    model: torch.nn.Module,
) -> Dict[str, Any]:
    model_keys = set(model.state_dict().keys())
    state_keys = set(state_dict.keys())
    if state_keys == model_keys or state_keys.issubset(model_keys):
        return state_dict

    compiled_prefix = "_orig_mod."
    if any(key.startswith(compiled_prefix) for key in state_keys) and not any(
        key.startswith(compiled_prefix) for key in model_keys
    ):
        remapped = {
            (key[len(compiled_prefix) :] if key.startswith(compiled_prefix) else key): value
            for key, value in state_dict.items()
        }
        remapped_keys = set(remapped.keys())
        if remapped_keys == model_keys or remapped_keys.issubset(model_keys):
            return remapped

    if not any(key.startswith(compiled_prefix) for key in state_keys) and any(
        key.startswith(compiled_prefix) for key in model_keys
    ):
        remapped = {f"{compiled_prefix}{key}": value for key, value in state_dict.items()}
        remapped_keys = set(remapped.keys())
        if remapped_keys == model_keys or remapped_keys.issubset(model_keys):
            return remapped

    return state_dict


def _capture_rng_state() -> Dict[str, Any]:
    state = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["torch_cuda"] = torch.cuda.get_rng_state_all()
    return state


def _restore_rng_state(state: Dict[str, Any]) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch_state = state["torch"]
    if not torch.is_tensor(torch_state):
        torch_state = torch.tensor(torch_state, dtype=torch.uint8)
    torch.set_rng_state(torch_state.cpu())
    if torch.cuda.is_available() and "torch_cuda" in state:
        cuda_states = []
        for cuda_state in state["torch_cuda"]:
            if not torch.is_tensor(cuda_state):
                cuda_state = torch.tensor(cuda_state, dtype=torch.uint8)
            cuda_states.append(cuda_state.cpu())
        torch.cuda.set_rng_state_all(cuda_states)


def save_checkpoint(
    path: str | Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: Optional[torch.cuda.amp.GradScaler],
    config: Dict[str, Any],
    step: int,
    best_val_loss: Optional[float],
    extra_state: Optional[Dict[str, Any]] = None,
) -> None:
    base_model = _unwrap_model(model)
    checkpoint = {
        "model": base_model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "config": config,
        "step": step,
        "best_val_loss": best_val_loss,
        "rng_state": _capture_rng_state(),
        "extra_state": extra_state or {},
    }
    if scaler is not None:
        checkpoint["scaler"] = scaler.state_dict()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f"{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        try:
            torch.save(checkpoint, tmp_path)
        except RuntimeError:
            # Fallback for sporadic Windows zip-container write failures.
            legacy_tmp_path = path.with_name(f"{path.name}.{uuid.uuid4().hex}.legacy.tmp")
            if tmp_path.exists():
                try:
                    _safe_unlink(tmp_path)
                except PermissionError:
                    # Best-effort cleanup only; a locked temp file should not abort fallback save.
                    pass
            torch.save(checkpoint, legacy_tmp_path, _use_new_zipfile_serialization=False)
            _safe_replace(legacy_tmp_path, path)
        else:
            _safe_replace(tmp_path, path)
    finally:
        if tmp_path.exists():
            try:
                _safe_unlink(tmp_path)
            except PermissionError:
                pass


def load_checkpoint(
    path: str | Path,
    model: torch.nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scaler: Optional[torch.cuda.amp.GradScaler] = None,
    map_location: str | torch.device = "cpu",
    restore_rng_state: bool = True,
) -> Dict[str, Any]:
    checkpoint = torch.load(path, map_location=map_location, weights_only=False)
    model_state = _remap_state_dict_for_model(checkpoint["model"], model)
    model.load_state_dict(model_state)
    if optimizer is not None and "optimizer" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer"])
    if scaler is not None and checkpoint.get("scaler") is not None:
        scaler.load_state_dict(checkpoint["scaler"])
    if restore_rng_state and "rng_state" in checkpoint:
        _restore_rng_state(checkpoint["rng_state"])
    return checkpoint


def save_mask_metadata(path: str | Path, metadata: Dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2)
