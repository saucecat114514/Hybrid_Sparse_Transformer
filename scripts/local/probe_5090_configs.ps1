param(
    [string]$CondaExe = "D:/tools/Anaconda3/Scripts/conda.exe",
    [string]$EnvName = "pytorch-cu128",
    [string]$ProjectRoot = "C:/Users/19723/OneDrive/study/Paper/Network_Sparsity",
    [string]$BaseConfig = "configs/base.yaml",
    [string]$ExperimentConfig = "configs/experiments/hybrid_uniform10.yaml",
    [string]$DataCacheDir = "E:/Network_Sparsity/data/tinystories",
    [string]$ProbeRoot = "E:/Network_Sparsity/probes/5090_config_scan"
)

$ErrorActionPreference = "Stop"

function Invoke-Probe {
    param(
        [Parameter(Mandatory = $true)][string]$Name,
        [Parameter(Mandatory = $true)][int]$BlockSize,
        [Parameter(Mandatory = $true)][int]$MicroBatchSize,
        [Parameter(Mandatory = $true)][int]$GradAccum,
        [Parameter(Mandatory = $true)][string]$DType,
        [Parameter(Mandatory = $true)][bool]$Compile,
        [Parameter(Mandatory = $true)][bool]$GradientCheckpointing
    )

    $runDir = Join-Path $ProbeRoot $Name
    New-Item -ItemType Directory -Force -Path $runDir | Out-Null

    $overrideArgs = @(
        "--override", "data.cache_dir='$DataCacheDir'",
        "--override", "train.output_dir='$runDir'",
        "--override", "model.position_encoding=rope",
        "--override", "model.max_position_embeddings=2048",
        "--override", "model.block_size=$BlockSize",
        "--override", "model.n_layer=8",
        "--override", "model.n_head=8",
        "--override", "model.n_embd=416",
        "--override", "train.max_steps=4",
        "--override", "train.warmup_steps=1",
        "--override", "train.eval_interval=4",
        "--override", "train.eval_batches=1",
        "--override", "train.log_interval=1",
        "--override", "train.save_interval=4",
        "--override", "train.micro_batch_size=$MicroBatchSize",
        "--override", "train.gradient_accumulation_steps=$GradAccum",
        "--override", "train.dtype='$DType'",
        "--override", "train.compile=$($Compile.ToString().ToLower())",
        "--override", "train.gradient_checkpointing=$($GradientCheckpointing.ToString().ToLower())",
        "--override", "train.gradient_checkpointing_use_reentrant=false",
        "--override", "train.num_workers=0",
        "--override", "train.pin_memory=true",
        "--override", "train.device='cuda'"
    )

    $pythonArgs = @(
        "train.py",
        "--config", $BaseConfig,
        "--compute-config", "configs/compute/local_24g.yaml",
        "--experiment-config", $ExperimentConfig
    )
    $pythonArgs += $overrideArgs

    Write-Host ">>> Probe $Name"
    & $CondaExe run -n $EnvName python @pythonArgs
    if ($LASTEXITCODE -ne 0) {
        throw "Probe failed: $Name"
    }
}

New-Item -ItemType Directory -Force -Path $ProbeRoot | Out-Null

$probes = @(
    @{ Name = "ctx256_mb16_ga1_bf16"; BlockSize = 256; MicroBatchSize = 16; GradAccum = 1; DType = "bfloat16"; Compile = $false; GradientCheckpointing = $false },
    @{ Name = "ctx256_mb32_ga1_bf16"; BlockSize = 256; MicroBatchSize = 32; GradAccum = 1; DType = "bfloat16"; Compile = $false; GradientCheckpointing = $false },
    @{ Name = "ctx256_mb32_ga1_bf16_compile"; BlockSize = 256; MicroBatchSize = 32; GradAccum = 1; DType = "bfloat16"; Compile = $true; GradientCheckpointing = $false },
    @{ Name = "ctx1024_mb2_ga8_bf16"; BlockSize = 1024; MicroBatchSize = 2; GradAccum = 8; DType = "bfloat16"; Compile = $false; GradientCheckpointing = $false },
    @{ Name = "ctx1024_mb4_ga4_bf16"; BlockSize = 1024; MicroBatchSize = 4; GradAccum = 4; DType = "bfloat16"; Compile = $false; GradientCheckpointing = $false },
    @{ Name = "ctx1024_mb4_ga4_bf16_compile"; BlockSize = 1024; MicroBatchSize = 4; GradAccum = 4; DType = "bfloat16"; Compile = $true; GradientCheckpointing = $false },
    @{ Name = "ctx1024_mb8_ga2_bf16_ckpt"; BlockSize = 1024; MicroBatchSize = 8; GradAccum = 2; DType = "bfloat16"; Compile = $false; GradientCheckpointing = $true },
    @{ Name = "ctx2048_mb1_ga8_bf16"; BlockSize = 2048; MicroBatchSize = 1; GradAccum = 8; DType = "bfloat16"; Compile = $false; GradientCheckpointing = $false },
    @{ Name = "ctx2048_mb2_ga4_bf16"; BlockSize = 2048; MicroBatchSize = 2; GradAccum = 4; DType = "bfloat16"; Compile = $false; GradientCheckpointing = $false },
    @{ Name = "ctx2048_mb2_ga4_bf16_compile"; BlockSize = 2048; MicroBatchSize = 2; GradAccum = 4; DType = "bfloat16"; Compile = $true; GradientCheckpointing = $false },
    @{ Name = "ctx2048_mb4_ga2_bf16_ckpt"; BlockSize = 2048; MicroBatchSize = 4; GradAccum = 2; DType = "bfloat16"; Compile = $false; GradientCheckpointing = $true }
)

foreach ($probe in $probes) {
    try {
        Invoke-Probe @probe
    }
    catch {
        $statusPath = Join-Path $ProbeRoot ($probe.Name + "_FAILED.txt")
        $_ | Out-String | Set-Content -Path $statusPath
    }
}

& $CondaExe run -n $EnvName python -c @"
import csv
import json
from pathlib import Path

probe_root = Path(r"$ProbeRoot")
rows = []
for run_dir in sorted(probe_root.iterdir()):
    if not run_dir.is_dir():
        continue
    metrics_path = run_dir / "metrics.csv"
    failed = probe_root / f"{run_dir.name}_FAILED.txt"
    if failed.exists():
        rows.append({
            "name": run_dir.name,
            "status": "failed",
            "avg_tokens_per_sec_after_step1": "",
            "max_peak_vram_mb": "",
            "last_train_loss": "",
        })
        continue
    if not metrics_path.exists():
        continue
    with metrics_path.open("r", encoding="utf-8", newline="") as handle:
        reader = list(csv.DictReader(handle))
    tail = reader[1:] if len(reader) > 1 else reader
    tok = [float(r["tokens_per_sec"]) for r in tail if r.get("tokens_per_sec")]
    vram = [float(r["peak_vram_mb"]) for r in reader if r.get("peak_vram_mb")]
    last = reader[-1]
    rows.append({
        "name": run_dir.name,
        "status": "ok",
        "avg_tokens_per_sec_after_step1": sum(tok) / len(tok) if tok else "",
        "max_peak_vram_mb": max(vram) if vram else "",
        "last_train_loss": float(last["train_loss"]) if last.get("train_loss") else "",
    })

summary_csv = probe_root / "probe_summary.csv"
with summary_csv.open("w", encoding="utf-8", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=[
        "name",
        "status",
        "avg_tokens_per_sec_after_step1",
        "max_peak_vram_mb",
        "last_train_loss",
    ])
    writer.writeheader()
    for row in rows:
        writer.writerow(row)

summary_json = probe_root / "probe_summary.json"
with summary_json.open("w", encoding="utf-8") as handle:
    json.dump(rows, handle, indent=2)

print(summary_csv)
"@
