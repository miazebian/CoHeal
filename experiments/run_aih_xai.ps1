# AI-health and explainability experiments (artifacts\step3b-stabilisation\PLAN-AIH-XAI.md), run ONCE.
# Frozen COHEAL_QMIX checkpoints (c1-R, d-R), reserved scenario seed 20261215. No training.
# Expected wall time: about 15-30 min.
$ErrorActionPreference = "Stop"
$python = "..\.venv\Scripts\python.exe"
$env:PYTHONIOENCODING = "utf-8"
$clock = [Diagnostics.Stopwatch]::StartNew()
& $python -m coheal ai-health
if ($LASTEXITCODE -ne 0) { throw "AI-health experiment failed" }
Write-Host ("AI-health done, elapsed {0:N0} s" -f $clock.Elapsed.TotalSeconds)
& $python -m coheal explainability
if ($LASTEXITCODE -ne 0) { throw "Explainability experiment failed" }
Write-Host ("Done in {0:N0} s: artifacts\step3b-stabilisation\ai-health\report.md and explainability\report.md (send both)" -f $clock.Elapsed.TotalSeconds)
