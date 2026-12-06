# Step 2 follow-up: learned baselines under tests A, B, C and their combinations.
# All runs use DEVELOPMENT data (scenario seed 20261128) and --fault-at-start, so no
# arm can pre-empt a gray failure with a proactive route; every arm must react.
#
#   R      reactive regime only (corrected Step 2)
#   A      framework: only CoHeal arms have Recovery Seeds (MATRA/QMIX as published)
#   B      the gray-failure family is hidden from training and validation (unseen at test)
#   C2/C4  an unanswered command from a non-operational agent holds its locks 2 s / 4 s
#   BC     unseen gray failures + costly detection (tests the dependency idea without Seeds)
#   ABC    everything together (the full-framework comparison)
#
# Usage (from E:\Downloads\CoHeal_Starter\CoHeal):
#   powershell -ExecutionPolicy Bypass -File experiments\run_step2_abc.ps1
# Roughly 15-20 minutes per run with 3 seeds on a laptop CPU; existing output folders are skipped.

$ErrorActionPreference = "Stop"
$python = "..\.venv\Scripts\python.exe"
$seeds = @("7", "19", "31")
$runs = [ordered]@{
    "learned-R"   = @("--fault-at-start")
    "learned-A"   = @("--fault-at-start", "--framework")
    "learned-B"   = @("--fault-at-start", "--train-exclude", "gray_cooperation")
    "learned-C2"  = @("--fault-at-start", "--stale-claim-timeout", "2")
    "learned-C4"  = @("--fault-at-start", "--stale-claim-timeout", "4")
    "learned-BC"  = @("--fault-at-start", "--train-exclude", "gray_cooperation", "--stale-claim-timeout", "2")
    "learned-ABC" = @("--fault-at-start", "--framework", "--train-exclude", "gray_cooperation", "--stale-claim-timeout", "2")
}
foreach ($name in $runs.Keys) {
    $output = "artifacts\$name"
    if (Test-Path $output) { Write-Host "skip $name (exists)"; continue }
    Write-Host "=== $name ==="
    & $python -m coheal learned-baselines --output $output --seeds @seeds @($runs[$name])
    if ($LASTEXITCODE -ne 0) { throw "$name failed" }
}
Write-Host "All runs finished. Send artifacts\learned-*\report.md (or the printed summaries)."
