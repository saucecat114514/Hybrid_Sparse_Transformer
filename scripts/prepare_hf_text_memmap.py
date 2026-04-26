from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable, Optional

import numpy as np
import tiktoken
from datasets import load_dataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare a streaming HF text dataset into train.bin/val.bin memmaps.")
    parser.add_argument("--dataset-name", required=True)
    parser.add_argument("--dataset-config-name", default=None)
    parser.add_argument("--train-split", default="train")
    parser.add_argument("--val-split", default="validation")
    parser.add_argument("--text-column", default="text")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--tokenizer-name", default="gpt2")
    parser.add_argument("--max-train-tokens", type=int, default=100_000_000)
    parser.add_argument("--max-val-tokens", type=int, default=5_000_000)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--add-eot-token", action="store_true", default=True)
    return parser.parse_args()


def get_encoding(name: str):
    try:
        return tiktoken.get_encoding(name)
    except ValueError:
        return tiktoken.encoding_for_model(name)


def iter_texts(dataset_name: str, dataset_config_name: Optional[str], split: str, text_column: str) -> Iterable[str]:
    kwargs = {"split": split, "streaming": True}
    if dataset_config_name:
        dataset = load_dataset(dataset_name, dataset_config_name, **kwargs)
    else:
        dataset = load_dataset(dataset_name, **kwargs)
    for row in dataset:
        text = row.get(text_column)
        if text:
            yield str(text)


def encode_stream(
    texts: Iterable[str],
    encoding,
    max_tokens: int,
    add_eot_token: bool = True,
) -> np.ndarray:
    eot_token = encoding.eot_token
    token_dtype = np.uint16 if encoding.n_vocab <= np.iinfo(np.uint16).max else np.uint32
    chunks: list[np.ndarray] = []
    total = 0
    for text in texts:
        token_ids = encoding.encode_ordinary(text)
        if add_eot_token:
            token_ids.append(eot_token)
        if not token_ids:
            continue
        if total + len(token_ids) > max_tokens:
            token_ids = token_ids[: max_tokens - total]
        if token_ids:
            chunk = np.asarray(token_ids, dtype=token_dtype)
            chunks.append(chunk)
            total += int(chunk.shape[0])
        if total >= max_tokens:
            break
    if not chunks:
        return np.asarray([], dtype=token_dtype)
    return np.concatenate(chunks)


def write_memmap(path: Path, array: np.ndarray) -> None:
    mmap = np.memmap(path, dtype=array.dtype, mode="w+", shape=(array.shape[0],))
    mmap[:] = array[:]
    mmap.flush()


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir).expanduser()
    output_dir.mkdir(parents=True, exist_ok=True)
    meta_path = output_dir / "meta.json"
    train_path = output_dir / "train.bin"
    val_path = output_dir / "val.bin"

    if (
        not args.overwrite
        and meta_path.exists()
        and train_path.exists()
        and val_path.exists()
    ):
        print(json.dumps({"status": "cached", "output_dir": str(output_dir)}, indent=2))
        return

    encoding = get_encoding(args.tokenizer_name)
    train_tokens = encode_stream(
        iter_texts(args.dataset_name, args.dataset_config_name, args.train_split, args.text_column),
        encoding=encoding,
        max_tokens=args.max_train_tokens,
        add_eot_token=args.add_eot_token,
    )
    val_tokens = encode_stream(
        iter_texts(args.dataset_name, args.dataset_config_name, args.val_split, args.text_column),
        encoding=encoding,
        max_tokens=args.max_val_tokens,
        add_eot_token=args.add_eot_token,
    )
    if train_tokens.size == 0 or val_tokens.size == 0:
        raise RuntimeError("Prepared dataset is empty.")

    write_memmap(train_path, train_tokens)
    write_memmap(val_path, val_tokens)
    meta = {
        "dataset_name": args.dataset_name,
        "dataset_config_name": args.dataset_config_name,
        "tokenizer_name": args.tokenizer_name,
        "vocab_size": int(encoding.n_vocab),
        "dtype": str(train_tokens.dtype),
        "train_tokens": int(train_tokens.shape[0]),
        "val_tokens": int(val_tokens.shape[0]),
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps({"status": "prepared", "output_dir": str(output_dir), **meta}, indent=2))


if __name__ == "__main__":
    main()
