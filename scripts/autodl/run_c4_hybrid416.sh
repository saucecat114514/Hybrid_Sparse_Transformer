#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="${REPO_ROOT:-/root/autodl-tmp/Hybrid_Sparse_Trans}"
DATA_ROOT="${DATA_ROOT:-/root/autodl-tmp/hf_cache/c4_en_100m}"
RUN_ROOT="${RUN_ROOT:-/root/autodl-tmp/hybrid_sparse_runs/c4_hybrid416_seed1337}"
BENCH_ROOT="${BENCH_ROOT:-/root/autodl-tmp/hybrid_sparse_runs/c4_hybrid416_seed1337_benchmarks}"
SEED="${SEED:-1337}"
PYTHON_BIN="${PYTHON_BIN:-/root/miniconda3/bin/python}"

cd "$REPO_ROOT"
source /etc/network_turbo || true

for required in "$DATA_ROOT/train.bin" "$DATA_ROOT/val.bin" "$DATA_ROOT/meta.json"; do
  if [[ ! -f "$required" ]]; then
    echo "Missing prepared dataset file: $required" >&2
    exit 1
  fi
done

COMMON_DATA_OVERRIDES=(
  --override "data.dataset_name='allenai/c4'"
  --override "data.dataset_config_name='en'"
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
    --override "model.n_embd=416"
    --override "model.block_size=$block_size"
    --override "train.output_dir='$output_dir'"
    --override "train.max_steps=$max_steps"
    --override "train.warmup_steps=$warmup_steps"
    --override "train.eval_interval=200"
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
  run_stage "$RUN_ROOT/stage256" "" 256 512 1200 200 32 1
fi
if [[ ! -f "$RUN_ROOT/stage1024/latest.pt" ]]; then
  run_stage "$RUN_ROOT/stage1024" "$RUN_ROOT/stage256/latest.pt" 1024 2048 1800 50 8 2
fi
if [[ ! -f "$RUN_ROOT/stage2048/latest.pt" ]]; then
  run_stage "$RUN_ROOT/stage2048" "$RUN_ROOT/stage1024/latest.pt" 2048 2048 2200 30 8 1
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
