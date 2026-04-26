#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="${REPO_ROOT:-/root/autodl-tmp/Hybrid_Sparse_Trans}"
DATA_ROOT="${DATA_ROOT:-/root/autodl-tmp/hf_cache/wikitext103_raw}"
RUN_ROOT="${RUN_ROOT:-/root/autodl-tmp/hybrid_sparse_runs/wikitext103_hybrid400_seed1337}"
BENCH_ROOT="${BENCH_ROOT:-/root/autodl-tmp/hybrid_sparse_runs/wikitext103_hybrid400_seed1337_benchmarks}"
SEED="${SEED:-1337}"
PYTHON_BIN="${PYTHON_BIN:-/root/miniconda3/bin/python}"

cd "$REPO_ROOT"
source /etc/network_turbo || true

"$PYTHON_BIN" scripts/autodl/prepare_wikitext103_raw.py \
  --output-dir "$DATA_ROOT"

COMMON_DATA_OVERRIDES=(
  --override "data.dataset_name='Salesforce/wikitext'"
  --override "data.dataset_config_name='wikitext-103-raw-v1'"
  --override "data.text_column='text'"
  --override "data.cache_dir='$DATA_ROOT'"
)

run_stage() {
  local output_dir="$1"
  local resume_from="$2"
  local block_size="$3"
  local max_positions="$4"
  local max_steps="$5"
  local warmup_steps="$6"
  local micro_batch="$7"
  local grad_accum="$8"
  local cmd=(
    "$PYTHON_BIN" train.py
    --config configs/base.yaml
    --compute-config configs/compute/autodl_5090_longctx.yaml
    --experiment-config configs/experiments/hybrid_uniform10.yaml
    --override "train.seed=$SEED"
    --override "model.position_encoding='rope'"
    --override "model.max_position_embeddings=$max_positions"
    --override "model.n_layer=8"
    --override "model.n_head=8"
    --override "model.n_embd=400"
    --override "model.block_size=$block_size"
    --override "train.output_dir='$output_dir'"
    --override "train.max_steps=$max_steps"
    --override "train.warmup_steps=$warmup_steps"
    --override "train.eval_interval=100"
    --override "train.eval_batches=10"
    --override "train.log_interval=50"
    --override "train.save_interval=$max_steps"
    --override "train.micro_batch_size=$micro_batch"
    --override "train.gradient_accumulation_steps=$grad_accum"
  )
  if [[ -n "$resume_from" ]]; then
    cmd+=(--override "train.resume_from='$resume_from'")
  fi
  cmd+=("${COMMON_DATA_OVERRIDES[@]}")
  "${cmd[@]}"
}

mkdir -p "$RUN_ROOT/stage256" "$RUN_ROOT/stage1024" "$RUN_ROOT/stage2048" "$BENCH_ROOT"

if [[ ! -f "$RUN_ROOT/stage256/latest.pt" ]]; then
  run_stage "$RUN_ROOT/stage256" "" 256 512 400 100 32 1
fi
if [[ ! -f "$RUN_ROOT/stage1024/latest.pt" ]]; then
  run_stage "$RUN_ROOT/stage1024" "$RUN_ROOT/stage256/latest.pt" 1024 2048 700 30 8 2
fi
if [[ ! -f "$RUN_ROOT/stage2048/latest.pt" ]]; then
  run_stage "$RUN_ROOT/stage2048" "$RUN_ROOT/stage1024/latest.pt" 2048 2048 900 20 8 1
fi

CHECKPOINT="$RUN_ROOT/stage2048/best.pt"
if [[ ! -f "$CHECKPOINT" ]]; then
  CHECKPOINT="$RUN_ROOT/stage2048/latest.pt"
fi

"$PYTHON_BIN" benchmarks/long_context/run_ppl_sweep.py \
  --checkpoint "$CHECKPOINT" \
  --benchmark-config configs/benchmarks/long_context_formal.yaml \
  --compute-config configs/benchmarks/autodl_5090_formal.yaml \
  --output-dir "$BENCH_ROOT" \
  --eval-tag formal_2048
