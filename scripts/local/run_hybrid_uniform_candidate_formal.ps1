param(
    [string]$EnvName = "pytorch2.2.2",
    [string]$ExperimentConfig = "configs/experiments/hybrid_uniform10.yaml",
    [int]$Seed = 1337,
    [int]$HiddenSize = 416,
    [int]$NumLayers = 8,
    [int]$NumHeads = 8,
    [string]$RunPrefix = "D:/Paper_work/hybrid_sparse_transformer/runs/hybrid_uniform10_candidate",
    [string]$BenchmarkRoot = "D:/Paper_work/hybrid_sparse_transformer/benchmarks_hybrid_uniform10_candidate",
    [string]$BaseConfig = "configs/base.yaml",
    [string]$Compute256 = "configs/compute/local_8g_d.yaml",
    [string]$ComputeLong = "configs/compute/local_4060_longctx.yaml",
    [string]$BenchmarkConfig = "configs/benchmarks/long_context_formal.yaml",
    [string]$BenchmarkCompute = "configs/benchmarks/local_4060_formal.yaml"
)

$ErrorActionPreference = "Stop"

function Invoke-CondaPython {
    param([string[]]$Args)
    & conda run -n $EnvName python @Args
    if ($LASTEXITCODE -ne 0) {
        throw "Command failed: python $($Args -join ' ')"
    }
}

$seedSuffix = "_seed$Seed"
$base256 = "$RunPrefix${seedSuffix}_rope256_400"
$stage1024 = "$RunPrefix${seedSuffix}_stage1024"
$stage2048 = "$RunPrefix${seedSuffix}_stage2048"
$benchmarkOut = "$BenchmarkRoot${seedSuffix}"

Invoke-CondaPython -Args @(
    "train.py",
    "--config", $BaseConfig,
    "--compute-config", $Compute256,
    "--experiment-config", $ExperimentConfig,
    "--override", "train.seed=$Seed",
    "--override", "model.position_encoding=rope",
    "--override", "model.max_position_embeddings=512",
    "--override", "model.block_size=256",
    "--override", "model.n_layer=$NumLayers",
    "--override", "model.n_head=$NumHeads",
    "--override", "model.n_embd=$HiddenSize",
    "--override", "train.output_dir='$base256'",
    "--override", "train.max_steps=400",
    "--override", "train.warmup_steps=100",
    "--override", "train.eval_interval=100",
    "--override", "train.eval_batches=10",
    "--override", "train.log_interval=100",
    "--override", "train.save_interval=400",
    "--override", "train.micro_batch_size=4",
    "--override", "train.gradient_accumulation_steps=4"
)

Invoke-CondaPython -Args @(
    "train.py",
    "--config", $BaseConfig,
    "--compute-config", $ComputeLong,
    "--experiment-config", $ExperimentConfig,
    "--override", "train.seed=$Seed",
    "--override", "model.position_encoding=rope",
    "--override", "model.max_position_embeddings=2048",
    "--override", "model.block_size=1024",
    "--override", "model.n_layer=$NumLayers",
    "--override", "model.n_head=$NumHeads",
    "--override", "model.n_embd=$HiddenSize",
    "--override", "train.resume_from='$base256/latest.pt'",
    "--override", "train.output_dir='$stage1024'",
    "--override", "train.max_steps=700",
    "--override", "train.warmup_steps=30",
    "--override", "train.eval_interval=100",
    "--override", "train.eval_batches=10",
    "--override", "train.log_interval=50",
    "--override", "train.save_interval=700",
    "--override", "train.micro_batch_size=1",
    "--override", "train.gradient_accumulation_steps=16"
)

Invoke-CondaPython -Args @(
    "train.py",
    "--config", $BaseConfig,
    "--compute-config", $ComputeLong,
    "--experiment-config", $ExperimentConfig,
    "--override", "train.seed=$Seed",
    "--override", "model.position_encoding=rope",
    "--override", "model.max_position_embeddings=2048",
    "--override", "model.block_size=2048",
    "--override", "model.n_layer=$NumLayers",
    "--override", "model.n_head=$NumHeads",
    "--override", "model.n_embd=$HiddenSize",
    "--override", "train.resume_from='$stage1024/latest.pt'",
    "--override", "train.output_dir='$stage2048'",
    "--override", "train.max_steps=900",
    "--override", "train.warmup_steps=20",
    "--override", "train.eval_interval=100",
    "--override", "train.eval_batches=10",
    "--override", "train.log_interval=50",
    "--override", "train.save_interval=900",
    "--override", "train.micro_batch_size=1",
    "--override", "train.gradient_accumulation_steps=8"
)

Invoke-CondaPython -Args @(
    "benchmarks/long_context/run_ppl_sweep.py",
    "--checkpoint", "$stage2048/best.pt",
    "--benchmark-config", $BenchmarkConfig,
    "--compute-config", $BenchmarkCompute,
    "--output-dir", $benchmarkOut,
    "--eval-tag", "formal_2048"
)
