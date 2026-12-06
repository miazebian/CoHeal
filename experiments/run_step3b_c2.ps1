# Step 3b C2 (RUN FIRST): rule-based architecture test on the generated 12/24/48-UAV systems.
# Development data (Day-1 gate systems). Resumable: per-system results in
# artifacts\step3b-stabilisation\c2\systems are reused if the run is interrupted.
# Usage (from E:\Downloads\CoHeal_Starter\CoHeal):
#   powershell -ExecutionPolicy Bypass -File experiments\run_step3b_c2.ps1
$ErrorActionPreference = "Stop"
$python = "..\.venv\Scripts\python.exe"
$clock = [Diagnostics.Stopwatch]::StartNew()
& $python -m coheal architecture-c2 --output artifacts\step3b-stabilisation\c2
if ($LASTEXITCODE -ne 0) { throw "C2 failed" }
& $python -m coheal step3b-timing --stage c2 --seconds $clock.Elapsed.TotalSeconds
Write-Host "C2 finished: artifacts\step3b-stabilisation\c2\report.md"
