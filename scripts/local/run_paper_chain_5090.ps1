param(
    [string]$CondaExe = "D:/tools/Anaconda3/Scripts/conda.exe",
    [string]$EnvName = "pytorch-cu128",
    [string]$ProjectRoot = "C:/Users/19723/OneDrive/study/Paper/Network_Sparsity",
    [string]$BaseConfig = "configs/base.yaml",
    [string]$ComputeStage256 = "configs/compute/local_5090_stage256.yaml",
    [string]$ComputeLong = "configs/compute/local_5090_longctx.yaml",
    [string]$BenchmarkConfig = "configs/benchmarks/long_context_formal.yaml",
    [string]$BenchmarkCompute = "configs/benchmarks/local_5090_formal.yaml",
    [string]$DataCacheDir = "E:/Network_Sparsity/data/tinystories",
    [string]$OutputRoot = "E:/Network_Sparsity/paper_rerun_5090_full_20260404",
    [string[]]$Phases = @("all"),
    [switch]$ForceTrain,
    [switch]$ForceEval
)

$ErrorActionPreference = "Stop"

$RunRoot = Join-Path $OutputRoot "runs"
$BenchmarkRoot = Join-Path $OutputRoot "benchmarks"
$AnalysisRoot = Join-Path $OutputRoot "analysis"
$LogsRoot = Join-Path $OutputRoot "logs"

function Convert-ToConfigPath {
    param([Parameter(Mandatory = $true)][string]$Path)
    return ($Path -replace "\\", "/")
}

function Ensure-Directory {
    param([Parameter(Mandatory = $true)][string]$Path)
    New-Item -ItemType Directory -Force -Path $Path | Out-Null
}

function Invoke-CondaPython {
    param(
        [Parameter(Mandatory = $true)][string[]]$Args,
        [switch]$Streaming
    )

    Push-Location $ProjectRoot
    try {
        if ($Streaming) {
            & $CondaExe run --no-capture-output -n $EnvName python @Args
            if ($LASTEXITCODE -ne 0) {
                throw "Command failed: python $($Args -join ' ')"
            }
            return ""
        }

        $output = & $CondaExe run -n $EnvName python @Args 2>&1
        $status = $LASTEXITCODE
        if ($status -ne 0) {
            if ($output) {
                $output | ForEach-Object { Write-Host $_ }
            }
            throw "Command failed: python $($Args -join ' ')"
        }
        return (($output | ForEach-Object { "$_" }) -join "`n")
    }
    finally {
        Pop-Location
    }
}

function Write-RuntimeManifest {
    Ensure-Directory -Path $OutputRoot
    $manifest = @{
        created_at = (Get-Date).ToString("s")
        project_root = $ProjectRoot
        data_cache_dir = $DataCacheDir
        output_root = $OutputRoot
        tuned_runtime = @{
            compile = $false
            dtype = "bfloat16"
            stage256 = @{
                micro_batch_size = 16
                gradient_accumulation_steps = 1
                gradient_checkpointing = $false
            }
            stage1024 = @{
                micro_batch_size = 8
                gradient_accumulation_steps = 2
                gradient_checkpointing = $false
            }
            stage2048 = @{
                micro_batch_size = 4
                gradient_accumulation_steps = 2
                gradient_checkpointing = $false
            }
            benchmark = @{
                ppl_batch_size_by_length = @{
                    "256" = 32
                    "512" = 16
                    "1024" = 8
                    "2048" = 4
                }
                synthetic_batch_size_by_length = @{
                    "256" = 16
                    "512" = 8
                    "1024" = 4
                    "2048" = 2
                }
            }
        }
    }
    $manifest | ConvertTo-Json -Depth 8 | Set-Content -Path (Join-Path $OutputRoot "runtime_manifest.json") -Encoding utf8
}

function Invoke-TrainRun {
    param(
        [Parameter(Mandatory = $true)][string]$ExperimentConfig,
        [Parameter(Mandatory = $true)][string]$ComputeConfig,
        [Parameter(Mandatory = $true)][string]$OutputDir,
        [Parameter(Mandatory = $true)][int]$Seed,
        [Parameter(Mandatory = $true)][int]$NumLayers,
        [Parameter(Mandatory = $true)][int]$NumHeads,
        [Parameter(Mandatory = $true)][int]$HiddenSize,
        [Parameter(Mandatory = $true)][int]$BlockSize,
        [Parameter(Mandatory = $true)][int]$MaxSteps,
        [Parameter(Mandatory = $true)][int]$WarmupSteps,
        [Parameter(Mandatory = $true)][int]$EvalInterval,
        [Parameter(Mandatory = $true)][int]$LogInterval,
        [Parameter(Mandatory = $true)][int]$SaveInterval,
        [Parameter(Mandatory = $true)][int]$MicroBatchSize,
        [Parameter(Mandatory = $true)][int]$GradAccum,
        [string]$PositionEncoding = "learned",
        [int]$MaxPositionEmbeddings = 0,
        [string]$ResumeFrom = "",
        [int]$EvalBatches = 10
    )

    $latestCheckpoint = Join-Path $OutputDir "latest.pt"
    if ((Test-Path $latestCheckpoint) -and -not $ForceTrain) {
        Write-Host "Skipping train run because checkpoint exists: $OutputDir"
        return
    }

    Ensure-Directory -Path $OutputDir
    $overrideArgs = @(
        "--override", "data.cache_dir='$(Convert-ToConfigPath $DataCacheDir)'",
        "--override", "train.output_dir='$(Convert-ToConfigPath $OutputDir)'",
        "--override", "train.seed=$Seed",
        "--override", "sparse.seed=$Seed",
        "--override", "model.n_layer=$NumLayers",
        "--override", "model.n_head=$NumHeads",
        "--override", "model.n_embd=$HiddenSize",
        "--override", "model.block_size=$BlockSize",
        "--override", "train.max_steps=$MaxSteps",
        "--override", "train.warmup_steps=$WarmupSteps",
        "--override", "train.eval_interval=$EvalInterval",
        "--override", "train.eval_batches=$EvalBatches",
        "--override", "train.log_interval=$LogInterval",
        "--override", "train.save_interval=$SaveInterval",
        "--override", "train.micro_batch_size=$MicroBatchSize",
        "--override", "train.gradient_accumulation_steps=$GradAccum",
        "--override", "train.device='cuda'"
    )

    if ($PositionEncoding -eq "rope") {
        $overrideArgs += @("--override", "model.position_encoding='rope'")
        if ($MaxPositionEmbeddings -gt 0) {
            $overrideArgs += @("--override", "model.max_position_embeddings=$MaxPositionEmbeddings")
        }
    }
    elseif ($MaxPositionEmbeddings -gt 0) {
        $overrideArgs += @("--override", "model.max_position_embeddings=$MaxPositionEmbeddings")
    }

    if ($ResumeFrom) {
        $overrideArgs += @("--override", "train.resume_from='$(Convert-ToConfigPath $ResumeFrom)'")
    }

    $pythonArgs = @(
        "train.py",
        "--config", $BaseConfig,
        "--compute-config", $ComputeConfig,
        "--experiment-config", $ExperimentConfig
    )
    $pythonArgs += $overrideArgs

    Write-Host "Starting train run: $OutputDir"
    Invoke-CondaPython -Args $pythonArgs -Streaming | Out-Null
}

function Invoke-DeterministicEval {
    param(
        [Parameter(Mandatory = $true)][string]$Checkpoint,
        [Parameter(Mandatory = $true)][string]$OutputPath,
        [int]$OverrideBlockSize = 0,
        [int]$OverrideMicroBatchSize = 4,
        [int]$EvalBatches = 50
    )

    if ((Test-Path $OutputPath) -and -not $ForceEval) {
        Write-Host "Skipping deterministic eval because output exists: $OutputPath"
        return
    }

    Ensure-Directory -Path (Split-Path -Parent $OutputPath)
    $pythonArgs = @(
        "eval.py",
        "--checkpoint", (Convert-ToConfigPath $Checkpoint),
        "--deterministic",
        "--eval-batches", "$EvalBatches",
        "--override-micro-batch-size", "$OverrideMicroBatchSize"
    )
    if ($OverrideBlockSize -gt 0) {
        $pythonArgs += @("--override-block-size", "$OverrideBlockSize")
    }

    Write-Host "Running deterministic eval: $OutputPath"
    $output = Invoke-CondaPython -Args $pythonArgs
    Set-Content -Path $OutputPath -Value $output -Encoding utf8
}

function Invoke-PPLSweep {
    param(
        [Parameter(Mandatory = $true)][string]$Checkpoint,
        [Parameter(Mandatory = $true)][string]$OutputDir,
        [string]$EvalTag = "formal_2048"
    )

    $targetPath = Join-Path $OutputDir "ppl_sweep_$EvalTag.json"
    if ((Test-Path $targetPath) -and -not $ForceEval) {
        Write-Host "Skipping PPL sweep because output exists: $targetPath"
        return
    }

    Ensure-Directory -Path $OutputDir
    Write-Host "Running PPL sweep: $OutputDir"
    Invoke-CondaPython -Args @(
        "benchmarks/long_context/run_ppl_sweep.py",
        "--checkpoint", (Convert-ToConfigPath $Checkpoint),
        "--benchmark-config", $BenchmarkConfig,
        "--compute-config", $BenchmarkCompute,
        "--output-dir", (Convert-ToConfigPath $OutputDir),
        "--eval-tag", $EvalTag
    ) -Streaming | Out-Null
}

function Invoke-SyntheticBenchmark {
    param(
        [Parameter(Mandatory = $true)][string]$Checkpoint,
        [Parameter(Mandatory = $true)][string]$OutputDir,
        [string]$EvalTag = "formal_2048"
    )

    $targetPath = Join-Path $OutputDir "synthetic_${EvalTag}_summary.json"
    if ((Test-Path $targetPath) -and -not $ForceEval) {
        Write-Host "Skipping synthetic benchmark because output exists: $targetPath"
        return
    }

    Ensure-Directory -Path $OutputDir
    Write-Host "Running synthetic benchmark: $OutputDir"
    Invoke-CondaPython -Args @(
        "benchmarks/long_context/run_synthetic_benchmark.py",
        "--checkpoint", (Convert-ToConfigPath $Checkpoint),
        "--benchmark-config", $BenchmarkConfig,
        "--compute-config", $BenchmarkCompute,
        "--output-dir", (Convert-ToConfigPath $OutputDir),
        "--eval-tag", $EvalTag
    ) -Streaming | Out-Null
}

function Invoke-Stage1LearnedPhase {
    Write-Host "=== Phase: stage1 ==="
    Ensure-Directory -Path $RunRoot

    $seedSuffix3 = @{
        1337 = ""
        2024 = "_seed2024"
        3407 = "_seed3407"
    }
    $groups200 = @(
        @{ Prefix = "mvp_dense_wide400_200"; Experiment = "configs/experiments/dense.yaml"; Hidden = 400 },
        @{ Prefix = "mvp_gated_wide400_200"; Experiment = "configs/experiments/gated.yaml"; Hidden = 400 },
        @{ Prefix = "mvp_static_uniform20_wide400_200"; Experiment = "configs/experiments/static.yaml"; Hidden = 400 },
        @{ Prefix = "mvp_hybrid_uniform20_wide416_200"; Experiment = "configs/experiments/hybrid_uniform20.yaml"; Hidden = 416 }
    )

    foreach ($group in $groups200) {
        foreach ($seed in @(1337, 2024, 3407)) {
            $runDir = Join-Path $RunRoot ($group.Prefix + $seedSuffix3[$seed])
            Invoke-TrainRun `
                -ExperimentConfig $group.Experiment `
                -ComputeConfig $ComputeStage256 `
                -OutputDir $runDir `
                -Seed $seed `
                -NumLayers 8 `
                -NumHeads 8 `
                -HiddenSize $group.Hidden `
                -BlockSize 256 `
                -MaxSteps 200 `
                -WarmupSteps 100 `
                -EvalInterval 50 `
                -LogInterval 50 `
                -SaveInterval 200 `
                -MicroBatchSize 16 `
                -GradAccum 1
            Invoke-DeterministicEval `
                -Checkpoint (Join-Path $runDir "latest.pt") `
                -OutputPath (Join-Path $runDir "det_eval_fixed50.json")
        }
    }

    $groups400Resume = @(
        @{ Prefix = "mvp_dense_wide400_400"; SourcePrefix = "mvp_dense_wide400_200"; Experiment = "configs/experiments/dense.yaml"; Hidden = 400 },
        @{ Prefix = "mvp_gated_wide400_400"; SourcePrefix = "mvp_gated_wide400_200"; Experiment = "configs/experiments/gated.yaml"; Hidden = 400 },
        @{ Prefix = "mvp_hybrid_uniform20_wide416_400"; SourcePrefix = "mvp_hybrid_uniform20_wide416_200"; Experiment = "configs/experiments/hybrid_uniform20.yaml"; Hidden = 416 }
    )

    foreach ($group in $groups400Resume) {
        foreach ($seed in @(1337, 2024, 3407)) {
            $runDir = Join-Path $RunRoot ($group.Prefix + $seedSuffix3[$seed])
            $resumeFrom = Join-Path $RunRoot ($group.SourcePrefix + $seedSuffix3[$seed])
            $resumeCheckpoint = Join-Path $resumeFrom "latest.pt"
            Invoke-TrainRun `
                -ExperimentConfig $group.Experiment `
                -ComputeConfig $ComputeStage256 `
                -OutputDir $runDir `
                -Seed $seed `
                -NumLayers 8 `
                -NumHeads 8 `
                -HiddenSize $group.Hidden `
                -BlockSize 256 `
                -MaxSteps 400 `
                -WarmupSteps 100 `
                -EvalInterval 100 `
                -LogInterval 100 `
                -SaveInterval 400 `
                -MicroBatchSize 16 `
                -GradAccum 1 `
                -ResumeFrom $resumeCheckpoint
            Invoke-DeterministicEval `
                -Checkpoint (Join-Path $runDir "latest.pt") `
                -OutputPath (Join-Path $runDir "det_eval_fixed50.json")
        }
    }

    $groups400Scratch = @(
        @{ Prefix = "mvp_dense_wide400_400_seed17"; Seed = 17; Experiment = "configs/experiments/dense.yaml"; Hidden = 400 },
        @{ Prefix = "mvp_dense_wide400_400_seed123"; Seed = 123; Experiment = "configs/experiments/dense.yaml"; Hidden = 400 },
        @{ Prefix = "mvp_gated_wide400_400_seed17"; Seed = 17; Experiment = "configs/experiments/gated.yaml"; Hidden = 400 },
        @{ Prefix = "mvp_gated_wide400_400_seed123_retry"; Seed = 123; Experiment = "configs/experiments/gated.yaml"; Hidden = 400 },
        @{ Prefix = "mvp_hybrid_uniform20_wide416_400_seed17"; Seed = 17; Experiment = "configs/experiments/hybrid_uniform20.yaml"; Hidden = 416 },
        @{ Prefix = "mvp_hybrid_uniform20_wide416_400_seed123"; Seed = 123; Experiment = "configs/experiments/hybrid_uniform20.yaml"; Hidden = 416 }
    )

    foreach ($run in $groups400Scratch) {
        $runDir = Join-Path $RunRoot $run.Prefix
        Invoke-TrainRun `
            -ExperimentConfig $run.Experiment `
            -ComputeConfig $ComputeStage256 `
            -OutputDir $runDir `
            -Seed $run.Seed `
            -NumLayers 8 `
            -NumHeads 8 `
            -HiddenSize $run.Hidden `
            -BlockSize 256 `
            -MaxSteps 400 `
            -WarmupSteps 100 `
            -EvalInterval 100 `
            -LogInterval 100 `
            -SaveInterval 400 `
            -MicroBatchSize 16 `
            -GradAccum 1
        Invoke-DeterministicEval `
            -Checkpoint (Join-Path $runDir "latest.pt") `
            -OutputPath (Join-Path $runDir "det_eval_fixed50.json")
    }
}

function Invoke-FormalMainPhase {
    Write-Host "=== Phase: formal_main ==="
    Ensure-Directory -Path $RunRoot
    Ensure-Directory -Path $BenchmarkRoot

    $stage2Groups = @(
        @{ Key = "dense"; Prefix200 = "stage2_dense_rope_wide400_200"; Prefix400 = "stage2_dense_rope_wide400_400"; Experiment = "configs/experiments/dense.yaml"; Hidden = 400 },
        @{ Key = "gated"; Prefix200 = "stage2_gated_rope_wide400_200"; Prefix400 = "stage2_gated_rope_wide400_400"; Experiment = "configs/experiments/gated.yaml"; Hidden = 400 },
        @{ Key = "hybrid"; Prefix200 = "stage2_hybrid_rope_uniform20_wide416_200"; Prefix400 = "stage2_hybrid_rope_uniform20_wide416_400"; Experiment = "configs/experiments/hybrid_uniform20.yaml"; Hidden = 416 }
    )
    $seedSuffix3 = @{
        1337 = ""
        2024 = "_seed2024"
        3407 = "_seed3407"
    }

    foreach ($group in $stage2Groups) {
        foreach ($seed in @(1337, 2024, 3407)) {
            $run200 = Join-Path $RunRoot ($group.Prefix200 + $seedSuffix3[$seed])
            Invoke-TrainRun `
                -ExperimentConfig $group.Experiment `
                -ComputeConfig $ComputeStage256 `
                -OutputDir $run200 `
                -Seed $seed `
                -NumLayers 8 `
                -NumHeads 8 `
                -HiddenSize $group.Hidden `
                -BlockSize 256 `
                -MaxSteps 200 `
                -WarmupSteps 100 `
                -EvalInterval 50 `
                -LogInterval 50 `
                -SaveInterval 200 `
                -MicroBatchSize 16 `
                -GradAccum 1 `
                -PositionEncoding "rope" `
                -MaxPositionEmbeddings 512
            Invoke-DeterministicEval `
                -Checkpoint (Join-Path $run200 "latest.pt") `
                -OutputPath (Join-Path $run200 "det_eval_ctx256.json") `
                -OverrideBlockSize 256
            Invoke-DeterministicEval `
                -Checkpoint (Join-Path $run200 "latest.pt") `
                -OutputPath (Join-Path $run200 "det_eval_ctx512.json") `
                -OverrideBlockSize 512

            $run400 = Join-Path $RunRoot ($group.Prefix400 + $seedSuffix3[$seed])
            Invoke-TrainRun `
                -ExperimentConfig $group.Experiment `
                -ComputeConfig $ComputeStage256 `
                -OutputDir $run400 `
                -Seed $seed `
                -NumLayers 8 `
                -NumHeads 8 `
                -HiddenSize $group.Hidden `
                -BlockSize 256 `
                -MaxSteps 400 `
                -WarmupSteps 100 `
                -EvalInterval 100 `
                -LogInterval 100 `
                -SaveInterval 400 `
                -MicroBatchSize 16 `
                -GradAccum 1 `
                -PositionEncoding "rope" `
                -MaxPositionEmbeddings 512 `
                -ResumeFrom (Join-Path $run200 "latest.pt")
            Invoke-DeterministicEval `
                -Checkpoint (Join-Path $run400 "latest.pt") `
                -OutputPath (Join-Path $run400 "det_eval_ctx256.json") `
                -OverrideBlockSize 256
            Invoke-DeterministicEval `
                -Checkpoint (Join-Path $run400 "latest.pt") `
                -OutputPath (Join-Path $run400 "det_eval_ctx512.json") `
                -OverrideBlockSize 512

            $formalSeedRoot = Join-Path $RunRoot ("formal_seed$seed")
            $stage1024 = Join-Path $formalSeedRoot ("{0}_stage1024" -f $group.Key)
            $stage2048 = Join-Path $formalSeedRoot ("{0}_stage2048" -f $group.Key)
            $benchmarkDir = Join-Path (Join-Path $BenchmarkRoot "formal") ("seed$seed")
            $benchmarkDir = Join-Path $benchmarkDir $group.Key

            Invoke-TrainRun `
                -ExperimentConfig $group.Experiment `
                -ComputeConfig $ComputeLong `
                -OutputDir $stage1024 `
                -Seed $seed `
                -NumLayers 8 `
                -NumHeads 8 `
                -HiddenSize $group.Hidden `
                -BlockSize 1024 `
                -MaxSteps 700 `
                -WarmupSteps 30 `
                -EvalInterval 50 `
                -LogInterval 25 `
                -SaveInterval 700 `
                -MicroBatchSize 8 `
                -GradAccum 2 `
                -PositionEncoding "rope" `
                -MaxPositionEmbeddings 2048 `
                -ResumeFrom (Join-Path $run400 "best.pt")

            Invoke-TrainRun `
                -ExperimentConfig $group.Experiment `
                -ComputeConfig $ComputeLong `
                -OutputDir $stage2048 `
                -Seed $seed `
                -NumLayers 8 `
                -NumHeads 8 `
                -HiddenSize $group.Hidden `
                -BlockSize 2048 `
                -MaxSteps 900 `
                -WarmupSteps 20 `
                -EvalInterval 50 `
                -LogInterval 25 `
                -SaveInterval 900 `
                -MicroBatchSize 4 `
                -GradAccum 2 `
                -PositionEncoding "rope" `
                -MaxPositionEmbeddings 2048 `
                -ResumeFrom (Join-Path $stage1024 "latest.pt")

            Invoke-PPLSweep -Checkpoint (Join-Path $stage2048 "best.pt") -OutputDir $benchmarkDir
            Invoke-SyntheticBenchmark -Checkpoint (Join-Path $stage2048 "best.pt") -OutputDir $benchmarkDir
        }
    }
}

function Invoke-UniformScanPhase {
    Write-Host "=== Phase: uniform_scan ==="

    $uniform10Runs = @(
        @{ Seed = 1337; Base256 = "scan_hybrid_uniform10_rope_wide416_400"; Stage1024 = "scan_hybrid_uniform10_stage1024"; Stage2048 = "scan_hybrid_uniform10_stage2048"; Benchmark = "hybrid_uniform10_candidate_seed1337" },
        @{ Seed = 2024; Base256 = "hybrid_uniform10_candidate_seed2024_rope256_400"; Stage1024 = "hybrid_uniform10_candidate_seed2024_stage1024"; Stage2048 = "hybrid_uniform10_candidate_seed2024_stage2048"; Benchmark = "hybrid_uniform10_candidate_seed2024" },
        @{ Seed = 3407; Base256 = "hybrid_uniform10_candidate_seed3407_rope256_400"; Stage1024 = "hybrid_uniform10_candidate_seed3407_stage1024"; Stage2048 = "hybrid_uniform10_candidate_seed3407_stage2048"; Benchmark = "hybrid_uniform10_candidate_seed3407" }
    )

    foreach ($run in $uniform10Runs) {
        $base256 = Join-Path $RunRoot $run.Base256
        $stage1024 = Join-Path $RunRoot $run.Stage1024
        $stage2048 = Join-Path $RunRoot $run.Stage2048
        $benchmarkDir = Join-Path $BenchmarkRoot $run.Benchmark

        Invoke-TrainRun `
            -ExperimentConfig "configs/experiments/hybrid_uniform10.yaml" `
            -ComputeConfig $ComputeStage256 `
            -OutputDir $base256 `
            -Seed $run.Seed `
            -NumLayers 8 `
            -NumHeads 8 `
            -HiddenSize 416 `
            -BlockSize 256 `
            -MaxSteps 400 `
            -WarmupSteps 100 `
            -EvalInterval 100 `
            -LogInterval 100 `
            -SaveInterval 400 `
            -MicroBatchSize 16 `
            -GradAccum 1 `
            -PositionEncoding "rope" `
            -MaxPositionEmbeddings 512

        Invoke-TrainRun `
            -ExperimentConfig "configs/experiments/hybrid_uniform10.yaml" `
            -ComputeConfig $ComputeLong `
            -OutputDir $stage1024 `
            -Seed $run.Seed `
            -NumLayers 8 `
            -NumHeads 8 `
            -HiddenSize 416 `
            -BlockSize 1024 `
            -MaxSteps 700 `
            -WarmupSteps 30 `
            -EvalInterval 100 `
            -LogInterval 50 `
            -SaveInterval 700 `
            -MicroBatchSize 8 `
            -GradAccum 2 `
            -PositionEncoding "rope" `
            -MaxPositionEmbeddings 2048 `
            -ResumeFrom (Join-Path $base256 "latest.pt")

        Invoke-TrainRun `
            -ExperimentConfig "configs/experiments/hybrid_uniform10.yaml" `
            -ComputeConfig $ComputeLong `
            -OutputDir $stage2048 `
            -Seed $run.Seed `
            -NumLayers 8 `
            -NumHeads 8 `
            -HiddenSize 416 `
            -BlockSize 2048 `
            -MaxSteps 900 `
            -WarmupSteps 20 `
            -EvalInterval 100 `
            -LogInterval 50 `
            -SaveInterval 900 `
            -MicroBatchSize 4 `
            -GradAccum 2 `
            -PositionEncoding "rope" `
            -MaxPositionEmbeddings 2048 `
            -ResumeFrom (Join-Path $stage1024 "latest.pt")

        Invoke-PPLSweep -Checkpoint (Join-Path $stage2048 "best.pt") -OutputDir $benchmarkDir
    }

    $uniform30Base = Join-Path $RunRoot "scan_hybrid_uniform30_rope_wide416_400"
    $uniform30Stage1024 = Join-Path $RunRoot "scan_hybrid_uniform30_stage1024"
    $uniform30Stage2048 = Join-Path $RunRoot "scan_hybrid_uniform30_stage2048"
    $uniform30Benchmark = Join-Path $BenchmarkRoot "hybrid_uniform30_candidate_seed1337"

    Invoke-TrainRun `
        -ExperimentConfig "configs/experiments/hybrid_uniform30.yaml" `
        -ComputeConfig $ComputeStage256 `
        -OutputDir $uniform30Base `
        -Seed 1337 `
        -NumLayers 8 `
        -NumHeads 8 `
        -HiddenSize 416 `
        -BlockSize 256 `
        -MaxSteps 400 `
        -WarmupSteps 100 `
        -EvalInterval 100 `
        -LogInterval 100 `
        -SaveInterval 400 `
        -MicroBatchSize 16 `
        -GradAccum 1 `
        -PositionEncoding "rope" `
        -MaxPositionEmbeddings 512

    Invoke-TrainRun `
        -ExperimentConfig "configs/experiments/hybrid_uniform30.yaml" `
        -ComputeConfig $ComputeLong `
        -OutputDir $uniform30Stage1024 `
        -Seed 1337 `
        -NumLayers 8 `
        -NumHeads 8 `
        -HiddenSize 416 `
        -BlockSize 1024 `
        -MaxSteps 700 `
        -WarmupSteps 30 `
        -EvalInterval 100 `
        -LogInterval 50 `
        -SaveInterval 700 `
        -MicroBatchSize 8 `
        -GradAccum 2 `
        -PositionEncoding "rope" `
        -MaxPositionEmbeddings 2048 `
        -ResumeFrom (Join-Path $uniform30Base "latest.pt")

    Invoke-TrainRun `
        -ExperimentConfig "configs/experiments/hybrid_uniform30.yaml" `
        -ComputeConfig $ComputeLong `
        -OutputDir $uniform30Stage2048 `
        -Seed 1337 `
        -NumLayers 8 `
        -NumHeads 8 `
        -HiddenSize 416 `
        -BlockSize 2048 `
        -MaxSteps 900 `
        -WarmupSteps 20 `
        -EvalInterval 100 `
        -LogInterval 50 `
        -SaveInterval 900 `
        -MicroBatchSize 4 `
        -GradAccum 2 `
        -PositionEncoding "rope" `
        -MaxPositionEmbeddings 2048 `
        -ResumeFrom (Join-Path $uniform30Stage1024 "latest.pt")

    Invoke-PPLSweep -Checkpoint (Join-Path $uniform30Stage2048 "best.pt") -OutputDir $uniform30Benchmark
}

function Invoke-Fair400Phase {
    Write-Host "=== Phase: fair400 ==="
    foreach ($seed in @(1337, 2024, 3407)) {
        $prefix = "hybrid_uniform10_fair400_seed$seed"
        $base256 = Join-Path $RunRoot "${prefix}_rope256_400"
        $stage1024 = Join-Path $RunRoot "${prefix}_stage1024"
        $stage2048 = Join-Path $RunRoot "${prefix}_stage2048"
        $benchmarkDir = Join-Path $BenchmarkRoot $prefix

        Invoke-TrainRun `
            -ExperimentConfig "configs/experiments/hybrid_uniform10.yaml" `
            -ComputeConfig $ComputeStage256 `
            -OutputDir $base256 `
            -Seed $seed `
            -NumLayers 8 `
            -NumHeads 8 `
            -HiddenSize 400 `
            -BlockSize 256 `
            -MaxSteps 400 `
            -WarmupSteps 100 `
            -EvalInterval 100 `
            -LogInterval 100 `
            -SaveInterval 400 `
            -MicroBatchSize 16 `
            -GradAccum 1 `
            -PositionEncoding "rope" `
            -MaxPositionEmbeddings 512

        Invoke-TrainRun `
            -ExperimentConfig "configs/experiments/hybrid_uniform10.yaml" `
            -ComputeConfig $ComputeLong `
            -OutputDir $stage1024 `
            -Seed $seed `
            -NumLayers 8 `
            -NumHeads 8 `
            -HiddenSize 400 `
            -BlockSize 1024 `
            -MaxSteps 700 `
            -WarmupSteps 30 `
            -EvalInterval 100 `
            -LogInterval 50 `
            -SaveInterval 700 `
            -MicroBatchSize 8 `
            -GradAccum 2 `
            -PositionEncoding "rope" `
            -MaxPositionEmbeddings 2048 `
            -ResumeFrom (Join-Path $base256 "latest.pt")

        Invoke-TrainRun `
            -ExperimentConfig "configs/experiments/hybrid_uniform10.yaml" `
            -ComputeConfig $ComputeLong `
            -OutputDir $stage2048 `
            -Seed $seed `
            -NumLayers 8 `
            -NumHeads 8 `
            -HiddenSize 400 `
            -BlockSize 2048 `
            -MaxSteps 900 `
            -WarmupSteps 20 `
            -EvalInterval 100 `
            -LogInterval 50 `
            -SaveInterval 900 `
            -MicroBatchSize 4 `
            -GradAccum 2 `
            -PositionEncoding "rope" `
            -MaxPositionEmbeddings 2048 `
            -ResumeFrom (Join-Path $stage1024 "latest.pt")

        Invoke-PPLSweep -Checkpoint (Join-Path $stage2048 "best.pt") -OutputDir $benchmarkDir
    }
}

function Invoke-MatchedPerformancePhase {
    Write-Host "=== Phase: matched_perf ==="

    foreach ($seed in @(1337, 2024, 3407)) {
        $prefix = "matched_perf_uniform10_w384_seed$seed"
        $base256 = Join-Path $RunRoot "${prefix}_rope256_400"
        $stage1024 = Join-Path $RunRoot "${prefix}_stage1024"
        $stage2048 = Join-Path $RunRoot "${prefix}_stage2048"
        $benchmarkDir = Join-Path $BenchmarkRoot "matched_perf_uniform10_w384_seed$seed"

        Invoke-TrainRun `
            -ExperimentConfig "configs/experiments/hybrid_uniform10.yaml" `
            -ComputeConfig $ComputeStage256 `
            -OutputDir $base256 `
            -Seed $seed `
            -NumLayers 8 `
            -NumHeads 8 `
            -HiddenSize 384 `
            -BlockSize 256 `
            -MaxSteps 400 `
            -WarmupSteps 100 `
            -EvalInterval 100 `
            -LogInterval 100 `
            -SaveInterval 400 `
            -MicroBatchSize 16 `
            -GradAccum 1 `
            -PositionEncoding "rope" `
            -MaxPositionEmbeddings 512

        Invoke-TrainRun `
            -ExperimentConfig "configs/experiments/hybrid_uniform10.yaml" `
            -ComputeConfig $ComputeLong `
            -OutputDir $stage1024 `
            -Seed $seed `
            -NumLayers 8 `
            -NumHeads 8 `
            -HiddenSize 384 `
            -BlockSize 1024 `
            -MaxSteps 700 `
            -WarmupSteps 30 `
            -EvalInterval 100 `
            -LogInterval 50 `
            -SaveInterval 700 `
            -MicroBatchSize 8 `
            -GradAccum 2 `
            -PositionEncoding "rope" `
            -MaxPositionEmbeddings 2048 `
            -ResumeFrom (Join-Path $base256 "latest.pt")

        Invoke-TrainRun `
            -ExperimentConfig "configs/experiments/hybrid_uniform10.yaml" `
            -ComputeConfig $ComputeLong `
            -OutputDir $stage2048 `
            -Seed $seed `
            -NumLayers 8 `
            -NumHeads 8 `
            -HiddenSize 384 `
            -BlockSize 2048 `
            -MaxSteps 900 `
            -WarmupSteps 20 `
            -EvalInterval 100 `
            -LogInterval 50 `
            -SaveInterval 900 `
            -MicroBatchSize 4 `
            -GradAccum 2 `
            -PositionEncoding "rope" `
            -MaxPositionEmbeddings 2048 `
            -ResumeFrom (Join-Path $stage1024 "latest.pt")

        Invoke-PPLSweep -Checkpoint (Join-Path $stage2048 "best.pt") -OutputDir $benchmarkDir
    }

    $prefix368 = "matched_perf_uniform10_w368_seed1337"
    $base256_368 = Join-Path $RunRoot "${prefix368}_rope256_400"
    $stage1024_368 = Join-Path $RunRoot "${prefix368}_stage1024"
    $stage2048_368 = Join-Path $RunRoot "${prefix368}_stage2048"
    $benchmark368 = Join-Path $BenchmarkRoot "matched_perf_uniform10_w368_seed1337"

    Invoke-TrainRun `
        -ExperimentConfig "configs/experiments/hybrid_uniform10.yaml" `
        -ComputeConfig $ComputeStage256 `
        -OutputDir $base256_368 `
        -Seed 1337 `
        -NumLayers 8 `
        -NumHeads 8 `
        -HiddenSize 368 `
        -BlockSize 256 `
        -MaxSteps 400 `
        -WarmupSteps 100 `
        -EvalInterval 100 `
        -LogInterval 100 `
        -SaveInterval 400 `
        -MicroBatchSize 16 `
        -GradAccum 1 `
        -PositionEncoding "rope" `
        -MaxPositionEmbeddings 512

    Invoke-TrainRun `
        -ExperimentConfig "configs/experiments/hybrid_uniform10.yaml" `
        -ComputeConfig $ComputeLong `
        -OutputDir $stage1024_368 `
        -Seed 1337 `
        -NumLayers 8 `
        -NumHeads 8 `
        -HiddenSize 368 `
        -BlockSize 1024 `
        -MaxSteps 700 `
        -WarmupSteps 30 `
        -EvalInterval 100 `
        -LogInterval 50 `
        -SaveInterval 700 `
        -MicroBatchSize 8 `
        -GradAccum 2 `
        -PositionEncoding "rope" `
        -MaxPositionEmbeddings 2048 `
        -ResumeFrom (Join-Path $base256_368 "latest.pt")

    Invoke-TrainRun `
        -ExperimentConfig "configs/experiments/hybrid_uniform10.yaml" `
        -ComputeConfig $ComputeLong `
        -OutputDir $stage2048_368 `
        -Seed 1337 `
        -NumLayers 8 `
        -NumHeads 8 `
        -HiddenSize 368 `
        -BlockSize 2048 `
        -MaxSteps 900 `
        -WarmupSteps 20 `
        -EvalInterval 100 `
        -LogInterval 50 `
        -SaveInterval 900 `
        -MicroBatchSize 4 `
        -GradAccum 2 `
        -PositionEncoding "rope" `
        -MaxPositionEmbeddings 2048 `
        -ResumeFrom (Join-Path $stage1024_368 "latest.pt")

    Invoke-PPLSweep -Checkpoint (Join-Path $stage2048_368 "best.pt") -OutputDir $benchmark368
}

function Invoke-FfnAblationPhase {
    Write-Host "=== Phase: ffn_ablation ==="
    foreach ($seed in @(1337, 2024, 3407)) {
        $prefix = "hybrid_uniform10_ffnonly400_seed$seed"
        $base256 = Join-Path $RunRoot "${prefix}_rope256_400"
        $stage1024 = Join-Path $RunRoot "${prefix}_stage1024"
        $stage2048 = Join-Path $RunRoot "${prefix}_stage2048"
        $benchmarkDir = Join-Path $BenchmarkRoot $prefix

        Invoke-TrainRun `
            -ExperimentConfig "configs/experiments/hybrid_uniform10_ffnonly.yaml" `
            -ComputeConfig $ComputeStage256 `
            -OutputDir $base256 `
            -Seed $seed `
            -NumLayers 8 `
            -NumHeads 8 `
            -HiddenSize 400 `
            -BlockSize 256 `
            -MaxSteps 400 `
            -WarmupSteps 100 `
            -EvalInterval 100 `
            -LogInterval 100 `
            -SaveInterval 400 `
            -MicroBatchSize 16 `
            -GradAccum 1 `
            -PositionEncoding "rope" `
            -MaxPositionEmbeddings 512

        Invoke-TrainRun `
            -ExperimentConfig "configs/experiments/hybrid_uniform10_ffnonly.yaml" `
            -ComputeConfig $ComputeLong `
            -OutputDir $stage1024 `
            -Seed $seed `
            -NumLayers 8 `
            -NumHeads 8 `
            -HiddenSize 400 `
            -BlockSize 1024 `
            -MaxSteps 700 `
            -WarmupSteps 30 `
            -EvalInterval 100 `
            -LogInterval 50 `
            -SaveInterval 700 `
            -MicroBatchSize 8 `
            -GradAccum 2 `
            -PositionEncoding "rope" `
            -MaxPositionEmbeddings 2048 `
            -ResumeFrom (Join-Path $base256 "latest.pt")

        Invoke-TrainRun `
            -ExperimentConfig "configs/experiments/hybrid_uniform10_ffnonly.yaml" `
            -ComputeConfig $ComputeLong `
            -OutputDir $stage2048 `
            -Seed $seed `
            -NumLayers 8 `
            -NumHeads 8 `
            -HiddenSize 400 `
            -BlockSize 2048 `
            -MaxSteps 900 `
            -WarmupSteps 20 `
            -EvalInterval 100 `
            -LogInterval 50 `
            -SaveInterval 900 `
            -MicroBatchSize 4 `
            -GradAccum 2 `
            -PositionEncoding "rope" `
            -MaxPositionEmbeddings 2048 `
            -ResumeFrom (Join-Path $stage1024 "latest.pt")

        Invoke-PPLSweep -Checkpoint (Join-Path $stage2048 "best.pt") -OutputDir $benchmarkDir
    }
}

function Invoke-SummariesPhase {
    Write-Host "=== Phase: summaries ==="
    Ensure-Directory -Path $AnalysisRoot

    Invoke-CondaPython -Args @(
        "analysis/summarize_hybrid_results.py",
        "--runs-root", (Convert-ToConfigPath $RunRoot),
        "--output-dir", (Convert-ToConfigPath (Join-Path $AnalysisRoot "stage1"))
    ) -Streaming | Out-Null

    Invoke-CondaPython -Args @(
        "analysis/summarize_rope_stage2.py",
        "--runs-root", (Convert-ToConfigPath $RunRoot),
        "--output-dir", (Convert-ToConfigPath (Join-Path $AnalysisRoot "stage2_uniform20"))
    ) -Streaming | Out-Null

    Invoke-CondaPython -Args @(
        "analysis/summarize_long_context_formal_multiseed.py",
        "--benchmark-root", (Convert-ToConfigPath (Join-Path $BenchmarkRoot "formal")),
        "--seeds", "1337", "2024", "3407",
        "--output-dir", (Convert-ToConfigPath (Join-Path $AnalysisRoot "formal_main_multiseed"))
    ) -Streaming | Out-Null

    $followupPaths = @{
        uniform10_candidate = @(
            (Join-Path $BenchmarkRoot "hybrid_uniform10_candidate_seed1337"),
            (Join-Path $BenchmarkRoot "hybrid_uniform10_candidate_seed2024"),
            (Join-Path $BenchmarkRoot "hybrid_uniform10_candidate_seed3407")
        )
        uniform30_candidate = @(
            (Join-Path $BenchmarkRoot "hybrid_uniform30_candidate_seed1337")
        )
        fair400 = @(
            (Join-Path $BenchmarkRoot "hybrid_uniform10_fair400_seed1337"),
            (Join-Path $BenchmarkRoot "hybrid_uniform10_fair400_seed2024"),
            (Join-Path $BenchmarkRoot "hybrid_uniform10_fair400_seed3407")
        )
        matched_perf_w384 = @(
            (Join-Path $BenchmarkRoot "matched_perf_uniform10_w384_seed1337"),
            (Join-Path $BenchmarkRoot "matched_perf_uniform10_w384_seed2024"),
            (Join-Path $BenchmarkRoot "matched_perf_uniform10_w384_seed3407")
        )
        matched_perf_w368 = @(
            (Join-Path $BenchmarkRoot "matched_perf_uniform10_w368_seed1337")
        )
        ffnonly = @(
            (Join-Path $BenchmarkRoot "hybrid_uniform10_ffnonly400_seed1337"),
            (Join-Path $BenchmarkRoot "hybrid_uniform10_ffnonly400_seed2024"),
            (Join-Path $BenchmarkRoot "hybrid_uniform10_ffnonly400_seed3407")
        )
    }
    $followupPaths | ConvertTo-Json -Depth 6 | Set-Content -Path (Join-Path $AnalysisRoot "followup_benchmark_paths.json") -Encoding utf8
}

Write-RuntimeManifest
Ensure-Directory -Path $LogsRoot

$phaseOrder = @("stage1", "formal_main", "uniform_scan", "fair400", "matched_perf", "ffn_ablation", "summaries")
$selectedPhases = if ($Phases -contains "all") { $phaseOrder } else { $Phases }

foreach ($phase in $selectedPhases) {
    switch ($phase) {
        "stage1" { Invoke-Stage1LearnedPhase }
        "formal_main" { Invoke-FormalMainPhase }
        "uniform_scan" { Invoke-UniformScanPhase }
        "fair400" { Invoke-Fair400Phase }
        "matched_perf" { Invoke-MatchedPerformancePhase }
        "ffn_ablation" { Invoke-FfnAblationPhase }
        "summaries" { Invoke-SummariesPhase }
        default { throw "Unsupported phase: $phase" }
    }
}
