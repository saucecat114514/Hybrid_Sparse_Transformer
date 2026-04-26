param(
    [string]$PythonExe = "python",
    [switch]$ForceTrain,
    [switch]$ForceEval
)

$ErrorActionPreference = "Stop"

$projectRoot = "C:\Users\19723\OneDrive\study\Paper\Network_Sparsity"
$screenScript = Join-Path $projectRoot "scripts\local\run_high_sparsity_tinystories_screen_5090.py"
$c4Script = Join-Path $projectRoot "scripts\local\run_high_sparsity_c4_confirmatory_5090.py"
$summaryScript = Join-Path $projectRoot "scripts\local\summarize_high_sparsity_exploration.py"

$commonArgs = @()
if ($ForceTrain) { $commonArgs += "--force-train" }
if ($ForceEval) { $commonArgs += "--force-eval" }

& $PythonExe $screenScript @commonArgs
if ($LASTEXITCODE -ne 0) {
    throw "TinyStories screening failed."
}

& $PythonExe $c4Script @commonArgs
if ($LASTEXITCODE -ne 0) {
    throw "C4 confirmatory sweep failed."
}

& $PythonExe $summaryScript
if ($LASTEXITCODE -ne 0) {
    throw "High-sparsity summary failed."
}
