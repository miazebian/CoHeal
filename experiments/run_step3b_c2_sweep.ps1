# Step 3b C2 sensitivity sweep (run AFTER Stage 1, so Stage-1 timing stays clean).
# Rule-based, development data. Grid: Seed detection delay {0.5,1,2,3} s x activation scale
# {0.5,1,2,4}; arms COHEAL_SEED, GDRR_RULE_ON_R1, GDRR_RULE_REPLICATED; 60 systems x 15 faults.
# Roughly 1.5 h (about 6 min per cell). Resumable: finished cells in
# artifacts\step3b-stabilisation\c2-sweep\cells are reused.
# Usage (from E:\Downloads\CoHeal_Starter\CoHeal):
#   powershell -ExecutionPolicy Bypass -File experiments\run_step3b_c2_sweep.ps1
$ErrorActionPreference = "Stop"
$python = "..\.venv\Scripts\python.exe"
& $python -m coheal c2-sweep --output artifacts\step3b-stabilisation\c2-sweep
if ($LASTEXITCODE -ne 0) { throw "C2 sweep failed" }
Write-Host "C2 sweep finished: artifacts\step3b-stabilisation\c2-sweep\report.md"
