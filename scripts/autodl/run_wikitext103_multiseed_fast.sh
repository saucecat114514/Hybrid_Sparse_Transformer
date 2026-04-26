#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="${REPO_ROOT:-/root/autodl-tmp/Hybrid_Sparse_Trans}"
DATA_ROOT="${DATA_ROOT:-/root/autodl-tmp/hf_cache/wikitext103_raw}"
RUN_PREFIX="${RUN_PREFIX:-/root/autodl-tmp/hybrid_sparse_runs/wikitext103_fast}"
BENCH_PREFIX="${BENCH_PREFIX:-/root/autodl-tmp/hybrid_sparse_runs/wikitext103_fast_benchmarks}"
PYTHON_BIN="${PYTHON_BIN:-/root/miniconda3/bin/python}"
SEEDS=("${@:-1337 2024 3407}")

cd "$REPO_ROOT"
source /etc/network_turbo || true

for seed in "${SEEDS[@]}"; do
  echo "=== [$(date '+%F %T')] seed=${seed}: Dense/Gated/Hybrid fair400 ==="
  SEED="$seed" \
  PYTHON_BIN="$PYTHON_BIN" \
  DATA_ROOT="$DATA_ROOT" \
  RUN_ROOT="${RUN_PREFIX}_confirm_seed${seed}" \
  BENCH_ROOT="${BENCH_PREFIX}_confirm_seed${seed}" \
  bash scripts/autodl/run_wikitext103_confirm.sh

  echo "=== [$(date '+%F %T')] seed=${seed}: Hybrid w416 ==="
  SEED="$seed" \
  PYTHON_BIN="$PYTHON_BIN" \
  DATA_ROOT="$DATA_ROOT" \
  RUN_ROOT="${RUN_PREFIX}_hybrid416_seed${seed}" \
  BENCH_ROOT="${BENCH_PREFIX}_hybrid416_seed${seed}" \
  bash scripts/autodl/run_wikitext103_hybrid416.sh
done

"$PYTHON_BIN" analysis/summarize_wikitext103_multiseed_fast.py \
  --benchmark-prefix "$BENCH_PREFIX" \
  --seeds "${SEEDS[@]}" \
  --output-dir "${RUN_PREFIX}_summary"
