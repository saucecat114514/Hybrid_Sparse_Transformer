param(
    [string]$CondaExe = "D:/tools/Anaconda3/Scripts/conda.exe",
    [string]$EnvName = "pytorch-cu128",
    [string]$ProjectRoot = "C:/Users/19723/OneDrive/study/Paper/Network_Sparsity",
    [string]$OutputRoot = "E:/Network_Sparsity/full_chain_331_local5090_20260404",
    [string]$ResultsRoot = "C:/Users/19723/OneDrive/study/Paper/Network_Sparsity/results/paper_ready_5090_20260415",
    [string]$TinyData = "E:/Network_Sparsity/data/tinystories",
    [string]$WikitextData = "E:/Network_Sparsity/data/wikitext103_raw",
    [string[]]$Phases = @("all"),
    [switch]$ForceTrain,
    [switch]$ForceEval
)

$ErrorActionPreference = "Stop"

Write-Host "=== Supplemental Seeds Runner (17, 123, 42) ===" -ForegroundColor Cyan
Write-Host "OutputRoot : $OutputRoot"
Write-Host "Phases     : $($Phases -join ', ')"
Write-Host "ForceTrain : $ForceTrain"
Write-Host "ForceEval  : $ForceEval"
Write-Host ""

$ScriptPath = Join-Path $ProjectRoot "scripts/local/run_supplemental_seeds_5090.py"

$Args = @(
    $ScriptPath,
    "--conda-exe", $CondaExe,
    "--env-name", $EnvName,
    "--project-root", $ProjectRoot,
    "--output-root", $OutputRoot,
    "--results-root", $ResultsRoot,
    "--tiny-data", $TinyData,
    "--wikitext-data", $WikitextData,
    "--phases"
) + $Phases

if ($ForceTrain) { $Args += "--force-train" }
if ($ForceEval)  { $Args += "--force-eval" }

Push-Location $ProjectRoot
try {
    & $CondaExe run --no-capture-output -n $EnvName python @Args
    if ($LASTEXITCODE -ne 0) {
        throw "run_supplemental_seeds_5090.py exited with code $LASTEXITCODE"
    }
} finally {
    Pop-Location
}

Write-Host ""
Write-Host "=== Done ===" -ForegroundColor Green
