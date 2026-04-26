param(
    [string]$EnvName = "pytorch2.2.2",
    [string]$BaseConfig = "configs/base.yaml",
    [string]$ComputeConfig = "configs/compute/local_4060_longctx.yaml",
    [string]$BenchmarkConfig = "configs/benchmarks/long_context_formal.yaml",
    [string]$BenchmarkComputeConfig = "configs/benchmarks/local_4060_formal.yaml",
    [string]$RunRoot = "D:/Paper_work/hybrid_sparse_transformer/runs/rope2048_formal",
    [string]$BenchmarkRoot = "D:/Paper_work/hybrid_sparse_transformer/benchmarks_formal",
    [string]$SourceSuffix = "",
    [string]$OutputSuffix = "",
    [string]$EvalTag = "formal_2048",
    [int]$Stage1024ExtraSteps = 300,
    [int]$Stage2048ExtraSteps = 200,
    [switch]$BenchmarkOnly
)

$ErrorActionPreference = "Stop"

function Invoke-CondaPython {
    param(
        [Parameter(Mandatory = $true)][string[]]$Args
    )
    & conda run -n $EnvName python @Args
    if ($LASTEXITCODE -ne 0) {
        throw "Command failed: python $($Args -join ' ')"
    }
}

function Invoke-TrainStage {
    param(
        [Parameter(Mandatory = $true)][string]$ExperimentConfig,
        [Parameter(Mandatory = $true)][string]$ResumeFrom,
        [Parameter(Mandatory = $true)][string]$OutputDir,
        [Parameter(Mandatory = $true)][int]$NumLayers,
        [Parameter(Mandatory = $true)][int]$NumHeads,
        [Parameter(Mandatory = $true)][int]$HiddenSize,
        [Parameter(Mandatory = $true)][int]$BlockSize,
        [Parameter(Mandatory = $true)][int]$MaxSteps,
        [Parameter(Mandatory = $true)][int]$WarmupSteps,
        [Parameter(Mandatory = $true)][int]$MicroBatchSize,
        [Parameter(Mandatory = $true)][int]$GradAccum
    )

    $overrideArgs = @(
        "--override", "model.position_encoding=rope",
        "--override", "model.max_position_embeddings=2048",
        "--override", "model.n_layer=$NumLayers",
        "--override", "model.n_head=$NumHeads",
        "--override", "model.n_embd=$HiddenSize",
        "--override", "model.block_size=$BlockSize",
        "--override", "train.resume_from='$ResumeFrom'",
        "--override", "train.output_dir='$OutputDir'",
        "--override", "train.max_steps=$MaxSteps",
        "--override", "train.warmup_steps=$WarmupSteps",
        "--override", "train.eval_interval=50",
        "--override", "train.eval_batches=10",
        "--override", "train.log_interval=25",
        "--override", "train.save_interval=$MaxSteps",
        "--override", "train.micro_batch_size=$MicroBatchSize",
        "--override", "train.gradient_accumulation_steps=$GradAccum"
    )

    $trainArgs = @(
        "train.py",
        "--config", $BaseConfig,
        "--compute-config", $ComputeConfig,
        "--experiment-config", $ExperimentConfig
    )
    $trainArgs += $overrideArgs
    Invoke-CondaPython -Args $trainArgs
}

function Invoke-PPLSweep {
    param(
        [Parameter(Mandatory = $true)][string]$Checkpoint,
        [Parameter(Mandatory = $true)][string]$OutputDir,
        [Parameter(Mandatory = $true)][string]$EvalTag
    )

    Invoke-CondaPython -Args @(
        "benchmarks/long_context/run_ppl_sweep.py",
        "--checkpoint", $Checkpoint,
        "--benchmark-config", $BenchmarkConfig,
        "--compute-config", $BenchmarkComputeConfig,
        "--output-dir", $OutputDir,
        "--eval-tag", $EvalTag
    )
}

$groups = @(
    @{
        Name = "dense"
        Experiment = "configs/experiments/dense.yaml"
        Source = "D:/Paper_work/hybrid_sparse_transformer/runs/stage2_dense_rope_wide400_400$SourceSuffix/best.pt"
        Layers = 8
        Heads = 8
        Hidden = 400
        Stage1024 = "$RunRoot$OutputSuffix/dense_stage1024"
        Stage2048 = "$RunRoot$OutputSuffix/dense_stage2048"
        Benchmark = "$BenchmarkRoot$OutputSuffix/dense"
    },
    @{
        Name = "gated"
        Experiment = "configs/experiments/gated.yaml"
        Source = "D:/Paper_work/hybrid_sparse_transformer/runs/stage2_gated_rope_wide400_400$SourceSuffix/best.pt"
        Layers = 8
        Heads = 8
        Hidden = 400
        Stage1024 = "$RunRoot$OutputSuffix/gated_stage1024"
        Stage2048 = "$RunRoot$OutputSuffix/gated_stage2048"
        Benchmark = "$BenchmarkRoot$OutputSuffix/gated"
    },
    @{
        Name = "hybrid"
        Experiment = "configs/experiments/hybrid_uniform20.yaml"
        Source = "D:/Paper_work/hybrid_sparse_transformer/runs/stage2_hybrid_rope_uniform20_wide416_400$SourceSuffix/best.pt"
        Layers = 8
        Heads = 8
        Hidden = 416
        Stage1024 = "$RunRoot$OutputSuffix/hybrid_stage1024"
        Stage2048 = "$RunRoot$OutputSuffix/hybrid_stage2048"
        Benchmark = "$BenchmarkRoot$OutputSuffix/hybrid"
    }
)

foreach ($group in $groups) {
    New-Item -ItemType Directory -Force -Path $group.Stage1024 | Out-Null
    New-Item -ItemType Directory -Force -Path $group.Stage2048 | Out-Null
    New-Item -ItemType Directory -Force -Path $group.Benchmark | Out-Null

    if (-not $BenchmarkOnly) {
        Invoke-TrainStage `
            -ExperimentConfig $group.Experiment `
            -ResumeFrom $group.Source `
            -OutputDir $group.Stage1024 `
            -NumLayers $group.Layers `
            -NumHeads $group.Heads `
            -HiddenSize $group.Hidden `
            -BlockSize 1024 `
            -MaxSteps (400 + $Stage1024ExtraSteps) `
            -WarmupSteps 30 `
            -MicroBatchSize 1 `
            -GradAccum 16

        Invoke-TrainStage `
            -ExperimentConfig $group.Experiment `
            -ResumeFrom "$($group.Stage1024)/latest.pt" `
            -OutputDir $group.Stage2048 `
            -NumLayers $group.Layers `
            -NumHeads $group.Heads `
            -HiddenSize $group.Hidden `
            -BlockSize 2048 `
            -MaxSteps (400 + $Stage1024ExtraSteps + $Stage2048ExtraSteps) `
            -WarmupSteps 20 `
            -MicroBatchSize 1 `
            -GradAccum 8
    }

    Invoke-PPLSweep `
        -Checkpoint "$($group.Stage2048)/best.pt" `
        -OutputDir $group.Benchmark `
        -EvalTag $EvalTag
}

Invoke-CondaPython -Args @(
    "analysis/summarize_long_context_formal.py",
    "--benchmark-root", "$BenchmarkRoot$OutputSuffix",
    "--output-dir", "$RunRoot$OutputSuffix/analysis_$EvalTag"
)
