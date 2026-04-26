from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml


@dataclass
class ModelConfig:
    vocab_size: int = 50304
    block_size: int = 512
    max_position_embeddings: Optional[int] = None
    n_layer: int = 8
    n_head: int = 6
    n_embd: int = 384
    mlp_ratio: float = 4.0
    dropout: float = 0.1
    bias: bool = True
    tie_embeddings: bool = False
    init_std: float = 0.02
    position_encoding: str = "learned"
    rope_base: float = 10000.0


@dataclass
class GateConfig:
    enabled: bool = False
    bias_init: float = 2.0
    eps: float = 1.0e-6


@dataclass
class SparseConfig:
    enabled: bool = False
    global_sparsity: float = 0.0
    method: str = "erk"
    targets: List[str] = field(default_factory=lambda: ["mlp", "attn_output"])
    min_density: float = 0.1
    erk_power_scale: float = 1.0
    exact: bool = True
    seed: int = 1337
    target_overrides: Dict[str, float] = field(default_factory=dict)


@dataclass
class DataConfig:
    dataset_name: str = "roneneldan/TinyStories"
    dataset_config_name: Optional[str] = None
    text_column: str = "text"
    cache_dir: str = "data/tinystories"
    tokenizer_name: str = "gpt2"
    num_proc: int = 1
    overwrite_cache: bool = False
    add_eot_token: bool = True
    val_split_pct: float = 0.01


@dataclass
class TrainConfig:
    seed: int = 1337
    output_dir: str = "runs/default"
    max_steps: int = 2000
    warmup_steps: int = 100
    eval_interval: int = 200
    eval_batches: int = 20
    log_interval: int = 10
    save_interval: int = 500
    learning_rate: float = 3.0e-4
    min_lr: float = 3.0e-5
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip: float = 1.0
    micro_batch_size: int = 8
    gradient_accumulation_steps: int = 8
    num_workers: int = 0
    pin_memory: bool = True
    dtype: str = "float16"
    compile: bool = False
    gradient_checkpointing: bool = False
    gradient_checkpointing_use_reentrant: bool = False
    resume_from: Optional[str] = None
    device: str = "auto"


@dataclass
class LoggingConfig:
    jsonl_name: str = "metrics.jsonl"
    csv_name: str = "metrics.csv"
    checkpoint_name: str = "latest.pt"
    mask_metadata_name: str = "mask_metadata.json"


@dataclass
class ExperimentConfig:
    model: ModelConfig = field(default_factory=ModelConfig)
    gate: GateConfig = field(default_factory=GateConfig)
    sparse: SparseConfig = field(default_factory=SparseConfig)
    data: DataConfig = field(default_factory=DataConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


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


def _parse_override_value(raw: str) -> Any:
    parsed = yaml.safe_load(raw)
    return parsed


def apply_overrides(config: Dict[str, Any], overrides: List[str]) -> Dict[str, Any]:
    updated = dict(config)
    for item in overrides:
        if "=" not in item:
            raise ValueError(f"Override must be KEY=VALUE, got: {item}")
        key, raw_value = item.split("=", 1)
        value = _parse_override_value(raw_value)
        cursor = updated
        parts = key.split(".")
        for part in parts[:-1]:
            cursor = cursor.setdefault(part, {})
        cursor[parts[-1]] = value
    return updated


def _instantiate(dataclass_type, values: Dict[str, Any]):
    return dataclass_type(**values)


def config_from_dict(config_dict: Dict[str, Any]) -> ExperimentConfig:
    return ExperimentConfig(
        model=_instantiate(ModelConfig, config_dict.get("model", {})),
        gate=_instantiate(GateConfig, config_dict.get("gate", {})),
        sparse=_instantiate(SparseConfig, config_dict.get("sparse", {})),
        data=_instantiate(DataConfig, config_dict.get("data", {})),
        train=_instantiate(TrainConfig, config_dict.get("train", {})),
        logging=_instantiate(LoggingConfig, config_dict.get("logging", {})),
    )


def load_experiment_config(
    base_path: str | Path,
    compute_path: Optional[str | Path] = None,
    experiment_path: Optional[str | Path] = None,
    overrides: Optional[List[str]] = None,
) -> ExperimentConfig:
    config_dict = _read_yaml(base_path)
    if compute_path is not None:
        config_dict = merge_dicts(config_dict, _read_yaml(compute_path))
    if experiment_path is not None:
        config_dict = merge_dicts(config_dict, _read_yaml(experiment_path))
    if overrides:
        config_dict = apply_overrides(config_dict, overrides)
    return config_from_dict(config_dict)
