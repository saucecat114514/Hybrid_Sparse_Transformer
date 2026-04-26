#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="${REPO_ROOT:-/root/autodl-tmp/Hybrid_Sparse_Trans}"
DATA_ROOT="${DATA_ROOT:-/root/autodl-tmp/hf_cache/c4_en_100m}"
RUN_ROOT="${RUN_ROOT:-/root/autodl-tmp/hybrid_sparse_runs/c4_large_width_sweep_seed1337}"
BENCH_ROOT="${BENCH_ROOT:-/root/autodl-tmp/hybrid_sparse_runs/c4_large_width_sweep_seed1337_benchmarks}"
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
  local experiment_config="$1"
  local output_dir="$2"
  local resume_from="$3"
  local hidden_size="$4"
  local block_size="$5"
  local max_positions="$6"
  local max_steps="$7"
  local warmup_steps="$8"
  local micro_batch="$9"
  local grad_accum="${10}"
  local sparsity_override="${11:-}"
  local cmd=(
    "$PYTHON_BIN" train.py
    --config configs/base.yaml
    --compute-config configs/compute/autodl_5090_longctx.yaml
    --experiment-config "$experiment_config"
    --override "train.seed=$SEED"
    --override "model.position_encoding='rope'"
    --override "model.max_position_embeddings=$max_positions"
    --override "model.n_layer=8"
    --override "model.n_head=8"
    --override "model.n_embd=$hidden_size"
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
  if [[ -n "$sparsity_override" ]]; then
    cmd+=(--override "sparse.global_sparsity=$sparsity_override")
  fi
  cmd+=("${COMMON_DATA_OVERRIDES[@]}")
  "${cmd[@]}"
}

run_benchmark() {
  local checkpoint="$1"
  local output_dir="$2"
  "$PYTHON_BIN" benchmarks/long_context/run_ppl_sweep.py \
    --checkpoint "$checkpoint" \
    --benchmark-config configs/benchmarks/long_context_formal.yaml \
    --compute-config configs/benchmarks/autodl_5090_formal.yaml \
    --output-dir "$output_dir" \
    --eval-tag formal_2048
}

train_group() {
  local group_name="$1"
  local experiment_config="$2"
  local hidden_size="$3"
  local sparsity_override="$4"

  local stage256="${RUN_ROOT}/${group_name}_stage256"
  local stage1024="${RUN_ROOT}/${group_name}_stage1024"
  local stage2048="${RUN_ROOT}/${group_name}_stage2048"
  local benchmark_dir="${BENCH_ROOT}/${group_name}"

  mkdir -p "$stage256" "$stage1024" "$stage2048" "$benchmark_dir"

  if [[ ! -f "${stage256}/latest.pt" ]]; then
    run_stage "$experiment_config" "$stage256" "" "$hidden_size" 256 512 1200 200 32 1 "$sparsity_override"
  fi
  if [[ ! -f "${stage1024}/latest.pt" ]]; then
    run_stage "$experiment_config" "$stage1024" "${stage256}/latest.pt" "$hidden_size" 1024 2048 1800 50 8 2 "$sparsity_override"
  fi
  if [[ ! -f "${stage2048}/latest.pt" ]]; then
    run_stage "$experiment_config" "$stage2048" "${stage1024}/latest.pt" "$hidden_size" 2048 2048 2200 30 8 1 "$sparsity_override"
  fi

  local checkpoint_path="${stage2048}/best.pt"
  if [[ ! -f "$checkpoint_path" ]]; then
    checkpoint_path="${stage2048}/latest.pt"
  fi
  run_benchmark "$checkpoint_path" "$benchmark_dir"
}

train_group dense_w512 configs/experiments/dense.yaml 512 ""
train_group gated_w512 configs/experiments/gated.yaml 512 ""
train_group hybrid_w544_u05 configs/experiments/hybrid_uniform10.yaml 544 "0.05"
train_group hybrid_w544_u10 configs/experiments/hybrid_uniform10.yaml 544 "0.10"
train_group hybrid_w544_u15 configs/experiments/hybrid_uniform10.yaml 544 "0.15"
