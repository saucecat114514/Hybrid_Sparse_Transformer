from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Iterable, Sequence
from urllib.request import urlopen

import numpy as np
import pyarrow.parquet as pq
import tiktoken


DEFAULT_URLS = {
    "train": [
        "https://huggingface.co/datasets/Salesforce/wikitext/resolve/main/wikitext-103-raw-v1/train-00000-of-00002.parquet",
        "https://huggingface.co/datasets/Salesforce/wikitext/resolve/main/wikitext-103-raw-v1/train-00001-of-00002.parquet",
    ],
    "validation": [
        "https://huggingface.co/datasets/Salesforce/wikitext/resolve/main/wikitext-103-raw-v1/validation-00000-of-00001.parquet",
    ],
    "test": [
        "https://huggingface.co/datasets/Salesforce/wikitext/resolve/main/wikitext-103-raw-v1/test-00000-of-00001.parquet",
    ],
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare WikiText-103 raw as memmap token files.")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--tokenizer", default="gpt2")
    parser.add_argument("--max-train-tokens", type=int, default=0)
    parser.add_argument("--max-val-tokens", type=int, default=0)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--download-retries", type=int, default=4)
    parser.add_argument("--download-timeout", type=int, default=120)
    return parser.parse_args()


def get_encoding(name: str):
    try:
        return tiktoken.get_encoding(name)
    except ValueError:
        return tiktoken.encoding_for_model(name)


def download_file(url: str, dest: Path, retries: int, timeout: int) -> None:
    if dest.exists() and dest.stat().st_size > 0:
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    last_error: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            with urlopen(url, timeout=timeout) as response:
                data = response.read()
            dest.write_bytes(data)
            return
        except Exception as exc:  # pragma: no cover - network failure path
            last_error = exc
            if attempt == retries:
                break
            time.sleep(min(5 * attempt, 20))
    raise RuntimeError(f"Failed to download {url}") from last_error


def parquet_texts(path: Path, text_column: str = "text") -> Iterable[str]:
    parquet = pq.ParquetFile(path)
    for batch in parquet.iter_batches(columns=[text_column]):
        column = batch.column(0)
        for value in column.to_pylist():
            if value:
                yield str(value)


def encode_texts(
    paths: Sequence[Path],
    encoding,
    add_eot_token: bool = True,
    max_tokens: int = 0,
) -> np.ndarray:
    eot_token = encoding.eot_token
    token_dtype = np.uint16 if encoding.n_vocab <= np.iinfo(np.uint16).max else np.uint32
    chunks: list[np.ndarray] = []
    total = 0
    for path in paths:
        for text in parquet_texts(path):
            token_ids = encoding.encode_ordinary(text)
            if add_eot_token:
                token_ids.append(eot_token)
            if not token_ids:
                continue
            if max_tokens > 0 and total + len(token_ids) > max_tokens:
                token_ids = token_ids[: max_tokens - total]
            if token_ids:
                array = np.asarray(token_ids, dtype=token_dtype)
                chunks.append(array)
                total += int(array.shape[0])
            if max_tokens > 0 and total >= max_tokens:
                break
        if max_tokens > 0 and total >= max_tokens:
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
    parquet_dir = output_dir / "parquet"
    output_dir.mkdir(parents=True, exist_ok=True)
    meta_path = output_dir / "meta.json"
    train_path = output_dir / "train.bin"
    val_path = output_dir / "val.bin"

    if not args.overwrite and meta_path.exists() and train_path.exists() and val_path.exists():
        print(json.dumps({"status": "cached", "output_dir": str(output_dir)}, indent=2))
        return

    downloaded: dict[str, list[Path]] = {"train": [], "validation": [], "test": []}
    for split, urls in DEFAULT_URLS.items():
        for index, url in enumerate(urls):
            dest = parquet_dir / f"{split}_{index}.parquet"
            download_file(url, dest, retries=args.download_retries, timeout=args.download_timeout)
            downloaded[split].append(dest)

    encoding = get_encoding(args.tokenizer)
    train_tokens = encode_texts(
        downloaded["train"],
        encoding=encoding,
        max_tokens=args.max_train_tokens,
    )
    val_tokens = encode_texts(
        downloaded["validation"],
        encoding=encoding,
        max_tokens=args.max_val_tokens,
    )
    if train_tokens.size == 0 or val_tokens.size == 0:
        raise RuntimeError("Prepared dataset is empty.")

    write_memmap(train_path, train_tokens)
    write_memmap(val_path, val_tokens)

    meta = {
        "dataset_name": "Salesforce/wikitext",
        "dataset_config_name": "wikitext-103-raw-v1",
        "tokenizer_name": args.tokenizer,
        "vocab_size": int(encoding.n_vocab),
        "dtype": str(train_tokens.dtype),
        "train_tokens": int(train_tokens.shape[0]),
        "val_tokens": int(val_tokens.shape[0]),
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps({"status": "prepared", "output_dir": str(output_dir), **meta}, indent=2))


if __name__ == "__main__":
    main()
