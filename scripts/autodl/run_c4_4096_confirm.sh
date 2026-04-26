#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="${REPO_ROOT:-/root/autodl-tmp/Hybrid_Sparse_Trans}"
DATA_ROOT="${DATA_ROOT:-/root/autodl-tmp/hf_cache/c4_en_100m}"
SOURCE_RUN_ROOT="${SOURCE_RUN_ROOT:-/root/autodl-tmp/hybrid_sparse_runs/c4_confirm_seed1337}"
RUN_ROOT="${RUN_ROOT:-/root/autodl-tmp/hybrid_sparse_runs/c4_4096_confirm_seed1337}"
BENCH_ROOT="${BENCH_ROOT:-/root/autodl-tmp/hybrid_sparse_runs/c4_4096_confirm_seed1337_benchmarks}"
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

run_stage4096() {
  local experiment_config="$1"
  local source_stage2048_dir="$2"
  local output_dir="$3"
  local hidden_size="$4"

  local resume_from="${source_stage2048_dir}/best.pt"
  if [[ ! -f "$resume_from" ]]; then
    resume_from="${source_stage2048_dir}/latest.pt"
  fi
  if [[ ! -f "$resume_from" ]]; then
    echo "Missing 2048 checkpoint for continuation: $source_stage2048_dir" >&2
    exit 1
  fi

  "$PYTHON_BIN" train.py \
    --config configs/base.yaml \
    --compute-config configs/compute/autodl_5090_longctx.yaml \
    --experiment-config "$experiment_config" \
    --override "train.seed=$SEED" \
    --override "model.position_encoding='rope'" \
    --override "model.max_position_embeddings=4096" \
    --override "model.n_layer=8" \
    --override "model.n_head=8" \
    --override "model.n_embd=$hidden_size" \
    --override "model.block_size=4096" \
    --override "train.output_dir='$output_dir'" \
    --override "train.max_steps=2500" \
    --override "train.warmup_steps=20" \
    --override "train.eval_interval=100" \
    --override "train.eval_batches=10" \
    --override "train.log_interval=25" \
    --override "train.save_interval=2500" \
    --override "train.micro_batch_size=2" \
    --override "train.gradient_accumulation_steps=2" \
    --override "train.resume_from='$resume_from'" \
    "${COMMON_DATA_OVERRIDES[@]}"
}

run_benchmark() {
  local checkpoint="$1"
  local output_dir="$2"
  "$PYTHON_BIN" benchmarks/long_context/run_ppl_sweep.py \
    --checkpoint "$checkpoint" \
    --benchmark-config configs/benchmarks/long_context_formal_4096.yaml \
    --compute-config configs/benchmarks/autodl_5090_formal_4096.yaml \
    --output-dir "$output_dir" \
    --eval-tag formal_4096
}

train_group() {
  local group_name="$1"
  local experiment_config="$2"
  local hidden_size="$3"

  local source_stage2048="${SOURCE_RUN_ROOT}/${group_name}_stage2048"
  local stage4096="${RUN_ROOT}/${group_name}_stage4096"
  local benchmark_dir="${BENCH_ROOT}/${group_name}"

  mkdir -p "$stage4096" "$benchmark_dir"

  if [[ ! -f "${stage4096}/latest.pt" ]]; then
    run_stage4096 "$experiment_config" "$source_stage2048" "$stage4096" "$hidden_size"
  fi

  local checkpoint_path="${stage4096}/best.pt"
  if [[ ! -f "$checkpoint_path" ]]; then
    checkpoint_path="${stage4096}/latest.pt"
  fi
  run_benchmark "$checkpoint_path" "$benchmark_dir"
}

train_group dense configs/experiments/dense.yaml 400
train_group gated configs/experiments/gated.yaml 400
train_group hybrid configs/experiments/hybrid_uniform10.yaml 400
