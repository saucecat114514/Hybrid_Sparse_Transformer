$ErrorActionPreference = "Stop"

$projectRoot = "C:\Users\19723\OneDrive\study\Paper\Network_Sparsity"
$condaExe = "D:\tools\Anaconda3\Scripts\conda.exe"
$outputRoot = "E:\Network_Sparsity\full_chain_331_local5090_20260404"
$archiveRoot = "C:\Users\19723\OneDrive\study\Paper\Network_Sparsity\saved_results\full_chain_331_local5090_20260405"
$resumeRoot = Join-Path $archiveRoot "resume_checkpoints"
$docxPath = "C:\Users\19723\OneDrive\study\Paper\Network_Sparsity\Full_Chain_4-5.docx"
$runner = Join-Path $projectRoot "scripts\local\run_full_chain_331_local5090.py"
$docWriter = Join-Path $projectRoot "scripts\local\write_full_chain_4_5_docx.py"

function Invoke-RobocopyMirror {
    param(
        [string]$Source,
        [string]$Destination
    )
    if (-not (Test-Path $Source)) {
        return
    }
    New-Item -ItemType Directory -Path $Destination -Force | Out-Null
    & robocopy $Source $Destination /MIR /R:2 /W:2 /NFL /NDL /NJH /NJS /NP | Out-Null
    $code = $LASTEXITCODE
    if ($code -gt 7) {
        throw "robocopy failed for $Source -> $Destination with exit code $code"
    }
}

function Invoke-CommandChecked {
    param(
        [string[]]$Command
    )
    $exe = $Command[0]
    $args = @()
    if ($Command.Length -gt 1) {
        $args = $Command[1..($Command.Length - 1)]
    }
    & $exe @args
    if ($LASTEXITCODE -ne 0) {
        throw "Command failed with exit code ${LASTEXITCODE}: $($Command -join ' ')"
    }
}

Write-Output "=== Tail resume pipeline started ==="
Write-Output "Project root: $projectRoot"
Write-Output "Output root: $outputRoot"
Write-Output "Archive root: $archiveRoot"

New-Item -ItemType Directory -Path (Join-Path $outputRoot "logs") -Force | Out-Null

Invoke-CommandChecked -Command @(
    $condaExe,
    "run",
    "--no-capture-output",
    "-n",
    "pytorch-cu128",
    "python",
    $runner,
    "--output-root",
    $outputRoot,
    "--resume-checkpoint-root",
    $resumeRoot,
    "--docx-path",
    $docxPath,
    "--phases",
    "c4_4096",
    "c4_large_width",
    "tail_summaries",
    "docx_index"
)

Write-Output "=== Syncing key results to OneDrive ==="
Invoke-RobocopyMirror -Source (Join-Path $outputRoot "benchmarks\c4_4096_confirm_seed1337") -Destination (Join-Path $archiveRoot "benchmarks\c4_4096_confirm_seed1337")
Invoke-RobocopyMirror -Source (Join-Path $outputRoot "benchmarks\c4_large_width_seed1337") -Destination (Join-Path $archiveRoot "benchmarks\c4_large_width_seed1337")
Invoke-RobocopyMirror -Source (Join-Path $outputRoot "analysis\c4_4096") -Destination (Join-Path $archiveRoot "analysis\c4_4096")
Invoke-RobocopyMirror -Source (Join-Path $outputRoot "analysis\c4_large_width") -Destination (Join-Path $archiveRoot "analysis\c4_large_width")
Invoke-RobocopyMirror -Source (Join-Path $outputRoot "analysis\docx_alignment") -Destination (Join-Path $archiveRoot "analysis\docx_alignment")

Write-Output "=== Regenerating Full_Chain_4-5.docx ==="
Invoke-CommandChecked -Command @(
    "D:\tools\conda-envs\pytorch-cu128\python.exe",
    $docWriter,
    "--analysis-root",
    (Join-Path $archiveRoot "analysis"),
    "--output-root",
    $archiveRoot,
    "--output-docx",
    $docxPath
)

Write-Output "=== Cleaning archived checkpoints and temp runs ==="
if (Test-Path $resumeRoot) {
    Remove-Item -LiteralPath $resumeRoot -Recurse -Force
}

$tempRuns = @(
    (Join-Path $outputRoot "runs\c4_4096_confirm_seed1337"),
    (Join-Path $outputRoot "runs\c4_large_width_seed1337")
)
foreach ($path in $tempRuns) {
    if (Test-Path $path) {
        Remove-Item -LiteralPath $path -Recurse -Force
    }
}

Write-Output "=== Tail resume pipeline completed successfully ==="
