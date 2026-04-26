#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 2 ]]; then
  echo "Usage: bash scripts/autodl/run_long_context_suite.sh <checkpoint> <output_dir> [benchmark_config] [compute_config]"
  exit 1
fi

CHECKPOINT="$1"
OUTPUT_DIR="$2"
BENCHMARK_CONFIG="${3:-configs/benchmarks/long_context_formal.yaml}"
COMPUTE_CONFIG="${4:-configs/benchmarks/autodl_80g.yaml}"

mkdir -p "${OUTPUT_DIR}"

python benchmarks/long_context/run_ppl_sweep.py \
  --checkpoint "${CHECKPOINT}" \
  --benchmark-config "${BENCHMARK_CONFIG}" \
  --compute-config "${COMPUTE_CONFIG}" \
  --output-dir "${OUTPUT_DIR}" \
  --eval-tag "autodl_formal"

python benchmarks/long_context/run_synthetic_benchmark.py \
  --checkpoint "${CHECKPOINT}" \
  --benchmark-config "${BENCHMARK_CONFIG}" \
  --compute-config "${COMPUTE_CONFIG}" \
  --output-dir "${OUTPUT_DIR}" \
  --eval-tag "autodl_formal"
