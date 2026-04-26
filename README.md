# Hybrid Sparse-Gated Transformer

This repository contains the training and evaluation code for the Hybrid Sparse-Gated Transformer experiments.

The repository intentionally excludes generated figures, paper drafts, checkpoints, cached datasets, and experiment result folders. Local experiment outputs should be written outside the repository or into ignored paths such as `results/`, `output/`, `runs/`, or `saved_results/`.

## Main Components

- `train.py`: main training entry point for the internal Hybrid/Dense/Gated/Static Transformer variants.
- `hybrid_sparse_transformer/`: model, sparse-mask, checkpoint, metric, and data-loading utilities.
- `configs/`: YAML experiment, compute, and benchmark configurations.
- `benchmarks/long_context/`: perplexity sweep and synthetic long-context evaluation code.
- `scripts/prepare_hf_text_memmap.py`: helper for building GPT-2-tokenized memmap datasets.
- `scripts/autodl/`: shell launchers for remote GPU runs.
- `scripts/local/run_*`: local RTX 5090 training launchers for internal and representative comparison experiments.
- `tests/`: lightweight unit tests for gates, sparse layers, hybrid blocks, and benchmarks.

## Minimal Setup

```bash
pip install -r requirements.txt
```

For representative comparison architectures, install the corresponding official dependencies required by each launcher. Those dependencies are intentionally not vendored into this repository.

## Example Internal Training

```bash
python train.py --config configs/base.yaml --experiment configs/experiments/hybrid_uniform10.yaml
```

## Data

Dataset caches and token memmaps are not tracked. Use `scripts/prepare_hf_text_memmap.py` or the project-specific launch scripts to build local data files.

## Reproducibility Note

The local launchers preserve the experiment recipes used during the paper workflow, including context curriculum, seed handling, and matched-budget settings where applicable. Absolute local paths in launch scripts are defaults for the original workstation and can be overridden through command-line arguments or environment variables.
