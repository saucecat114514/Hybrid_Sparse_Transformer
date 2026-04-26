param(
    [string]$EnvName = "pytorch2.2.2",
    [int[]]$Seeds = @(1337),
    [string]$Tag = "w200_h4",
    [int]$HiddenSize = 200,
    [int]$NumHeads = 4,
    [int]$NumLayers = 8,
    [string]$ExperimentConfig = "configs/experiments/hybrid_uniform10.yaml",
    [string]$BaseConfig = "configs/base.yaml",
    [string]$Compute256 = "configs/compute/local_8g_d.yaml",
    [string]$ComputeLong = "configs/compute/local_4060_longctx.yaml",
    [string]$BenchmarkConfig = "configs/benchmarks/long_context_formal.yaml",
    [string]$BenchmarkCompute = "configs/benchmarks/local_4060_formal.yaml",
    [string]$RunPrefix = "D:/Paper_work/hybrid_sparse_transformer/runs/matched_perf_uniform10",
    [string]$BenchmarkRoot = "D:/Paper_work/hybrid_sparse_transformer/benchmarks_matched_perf_uniform10",
    [switch]$BenchmarkOnly
)

$ErrorActionPreference = "Stop"

function Invoke-CondaPython {
    param([string[]]$PythonArgs)
    & conda run -n $EnvName python @PythonArgs
    if ($LASTEXITCODE -ne 0) {
        throw "Command failed: python $($PythonArgs -join ' ')"
    }
}

function Invoke-TrainStage {
    param(
        [string]$ComputeConfig,
        [string]$OutputDir,
        [string]$ResumeFrom,
        [int]$Seed,
        [int]$BlockSize,
        [int]$MaxPositionEmbeddings,
        [int]$MaxSteps,
        [int]$WarmupSteps,
        [int]$MicroBatchSize,
        [int]$GradAccum
    )

    $trainArgs = @(
        "train.py",
        "--config", $BaseConfig,
        "--compute-config", $ComputeConfig,
        "--experiment-config", $ExperimentConfig,
        "--override", "train.seed=$Seed",
        "--override", "model.position_encoding=rope",
        "--override", "model.max_position_embeddings=$MaxPositionEmbeddings",
        "--override", "model.block_size=$BlockSize",
        "--override", "model.n_layer=$NumLayers",
        "--override", "model.n_head=$NumHeads",
        "--override", "model.n_embd=$HiddenSize",
        "--override", "train.output_dir='$OutputDir'",
        "--override", "train.max_steps=$MaxSteps",
        "--override", "train.warmup_steps=$WarmupSteps",
        "--override", "train.eval_interval=100",
        "--override", "train.eval_batches=10",
        "--override", "train.log_interval=50",
        "--override", "train.save_interval=$MaxSteps",
        "--override", "train.micro_batch_size=$MicroBatchSize",
        "--override", "train.gradient_accumulation_steps=$GradAccum"
    )

    if ($ResumeFrom) {
        $trainArgs += @("--override", "train.resume_from='$ResumeFrom'")
    }

    Invoke-CondaPython -PythonArgs $trainArgs
}

foreach ($Seed in $Seeds) {
    $seedSuffix = "_seed$Seed"
    $base256 = "{0}_{1}{2}_rope256_400" -f $RunPrefix, $Tag, $seedSuffix
    $stage1024 = "{0}_{1}{2}_stage1024" -f $RunPrefix, $Tag, $seedSuffix
    $stage2048 = "{0}_{1}{2}_stage2048" -f $RunPrefix, $Tag, $seedSuffix
    $benchmarkOut = "{0}_{1}{2}" -f $BenchmarkRoot, $Tag, $seedSuffix

    if (-not $BenchmarkOnly) {
        Invoke-TrainStage `
            -ComputeConfig $Compute256 `
            -OutputDir $base256 `
            -ResumeFrom "" `
            -Seed $Seed `
            -BlockSize 256 `
            -MaxPositionEmbeddings 512 `
            -MaxSteps 400 `
            -WarmupSteps 100 `
            -MicroBatchSize 4 `
            -GradAccum 4

        Invoke-TrainStage `
            -ComputeConfig $ComputeLong `
            -OutputDir $stage1024 `
            -ResumeFrom "$base256/latest.pt" `
            -Seed $Seed `
            -BlockSize 1024 `
            -MaxPositionEmbeddings 2048 `
            -MaxSteps 700 `
            -WarmupSteps 30 `
            -MicroBatchSize 1 `
            -GradAccum 16

        Invoke-TrainStage `
            -ComputeConfig $ComputeLong `
            -OutputDir $stage2048 `
            -ResumeFrom "$stage1024/latest.pt" `
            -Seed $Seed `
            -BlockSize 2048 `
            -MaxPositionEmbeddings 2048 `
            -MaxSteps 900 `
            -WarmupSteps 20 `
            -MicroBatchSize 1 `
            -GradAccum 8
    }

    Invoke-CondaPython -PythonArgs @(
        "benchmarks/long_context/run_ppl_sweep.py",
        "--checkpoint", "$stage2048/best.pt",
        "--benchmark-config", $BenchmarkConfig,
        "--compute-config", $BenchmarkCompute,
        "--output-dir", $benchmarkOut,
        "--eval-tag", "formal_2048"
    )
}
