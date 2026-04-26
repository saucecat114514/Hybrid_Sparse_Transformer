from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Iterable, Tuple

import numpy as np
import tiktoken
import torch
from datasets import DatasetDict, load_dataset

from hybrid_sparse_transformer.config import DataConfig


def _get_encoding(tokenizer_name: str):
    try:
        return tiktoken.get_encoding(tokenizer_name)
    except ValueError:
        return tiktoken.encoding_for_model(tokenizer_name)


def prepare_tinystories(data_config: DataConfig) -> Dict[str, object]:
    cache_dir = Path(data_config.cache_dir).expanduser()
    cache_dir.mkdir(parents=True, exist_ok=True)
    meta_path = cache_dir / "meta.json"
    train_path = cache_dir / "train.bin"
    val_path = cache_dir / "val.bin"

    if meta_path.exists() and train_path.exists() and val_path.exists() and not data_config.overwrite_cache:
        with open(meta_path, "r", encoding="utf-8") as handle:
            return json.load(handle)

    dataset = load_dataset(
        data_config.dataset_name,
        name=data_config.dataset_config_name,
        cache_dir=str(cache_dir / "hf_cache"),
    )
    if not isinstance(dataset, DatasetDict):
        raise ValueError("Expected a DatasetDict from load_dataset")
    if "validation" not in dataset:
        split_dataset = dataset["train"].train_test_split(test_size=data_config.val_split_pct, seed=1337)
        dataset = DatasetDict(train=split_dataset["train"], validation=split_dataset["test"])

    encoding = _get_encoding(data_config.tokenizer_name)
    eot_token = encoding.eot_token
    token_dtype = np.uint16 if encoding.n_vocab <= np.iinfo(np.uint16).max else np.uint32

    def encode_texts(texts: Iterable[str]) -> np.ndarray:
        encoded_chunks = []
        for text in texts:
            token_ids = encoding.encode_ordinary(text)
            if data_config.add_eot_token:
                token_ids.append(eot_token)
            encoded_chunks.append(np.asarray(token_ids, dtype=token_dtype))
        if not encoded_chunks:
            return np.asarray([], dtype=token_dtype)
        return np.concatenate(encoded_chunks)

    for split_name, path in [("train", train_path), ("validation", val_path)]:
        split = dataset[split_name]
        texts = split[data_config.text_column]
        tokens = encode_texts(texts)
        mmap = np.memmap(path, dtype=token_dtype, mode="w+", shape=(tokens.shape[0],))
        mmap[:] = tokens[:]
        mmap.flush()

    meta = {
        "dataset_name": data_config.dataset_name,
        "dataset_config_name": data_config.dataset_config_name,
        "tokenizer_name": data_config.tokenizer_name,
        "vocab_size": int(encoding.n_vocab),
        "dtype": str(np.dtype(token_dtype)),
        "train_tokens": int(np.memmap(train_path, dtype=token_dtype, mode="r").shape[0]),
        "val_tokens": int(np.memmap(val_path, dtype=token_dtype, mode="r").shape[0]),
    }
    with open(meta_path, "w", encoding="utf-8") as handle:
        json.dump(meta, handle, indent=2)
    return meta


class TinyStoriesDataModule:
    def __init__(self, data_config: DataConfig, block_size: int) -> None:
        self.data_config = data_config
        self.block_size = block_size
        self.meta = prepare_tinystories(data_config)

        cache_dir = Path(data_config.cache_dir).expanduser()
        dtype = np.dtype(self.meta["dtype"])
        self.train_tokens = np.memmap(cache_dir / "train.bin", dtype=dtype, mode="r")
        self.val_tokens = np.memmap(cache_dir / "val.bin", dtype=dtype, mode="r")

    def sample_batch(
        self,
        split: str,
        batch_size: int,
        device: torch.device,
        pin_memory: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        data = self.train_tokens if split == "train" else self.val_tokens
        max_offset = len(data) - self.block_size - 1
        if max_offset <= 0:
            raise ValueError("Dataset is shorter than block size")
        offsets = np.random.randint(0, max_offset, size=batch_size)
        return self.batch_from_offsets(data, offsets, device=device, pin_memory=pin_memory)

    def fixed_batch(
        self,
        split: str,
        batch_size: int,
        batch_index: int,
        device: torch.device,
        pin_memory: bool = False,
        stride: int | None = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        data = self.train_tokens if split == "train" else self.val_tokens
        max_offset = len(data) - self.block_size - 1
        if max_offset <= 0:
            raise ValueError("Dataset is shorter than block size")

        step = stride if stride is not None else self.block_size
        start = (batch_index * batch_size * step) % max_offset
        offsets = start + np.arange(batch_size) * step
        offsets = np.clip(offsets, 0, max_offset - 1)
        return self.batch_from_offsets(data, offsets, device=device, pin_memory=pin_memory)

    def batch_from_offsets(
        self,
        data: np.memmap,
        offsets: np.ndarray,
        device: torch.device,
        pin_memory: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        x = np.stack([data[i : i + self.block_size] for i in offsets])
        y = np.stack([data[i + 1 : i + 1 + self.block_size] for i in offsets])

        x_tensor = torch.from_numpy(x.astype(np.int64))
        y_tensor = torch.from_numpy(y.astype(np.int64))
        if pin_memory and device.type == "cuda":
            x_tensor = x_tensor.pin_memory()
            y_tensor = y_tensor.pin_memory()
        return x_tensor.to(device, non_blocking=True), y_tensor.to(device, non_blocking=True)
