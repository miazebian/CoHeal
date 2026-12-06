# Step 3b Stage 1: every learned arm x its 4 configs (reference + 3) x 5 seeds, setting R.
# Configs are then chosen from VALIDATION curves only (last-5 worst-family loss).
# Resumable: each (arm, config, seed) unit is skipped if its result exists; per-unit logs in
# artifacts\step3b-stabilisation\base-R\logs.
$ErrorActionPreference = "Stop"
$python = "..\.venv\Scripts\python.exe"
$seeds = @("7", "19", "31", "43", "59")
$units = [ordered]@{
    "QMIX" = @("Q0", "Q1", "Q2", "Q3"); "MATRA_ADAPTED" = @("Q0", "Q1", "Q2", "Q3"); "COHEAL_QMIX" = @("Q0", "Q1", "Q2", "Q3")
    "GDRR_IMMORTAL" = @("P0", "P1", "P2", "P3"); "GDRR_ON_R1" = @("P0", "P1", "P2", "P3")
}
$first = $true
foreach ($seed in $seeds) {            # seed-major order: partial results stay balanced across arms
    $clock = [Diagnostics.Stopwatch]::StartNew()
    foreach ($arm in $units.Keys) {
        & $python -m coheal step3b-train --suite base --setting R --arms $arm --configs @($units[$arm]) --seeds $seed
        if ($LASTEXITCODE -ne 0) { throw "Stage 1 $arm seed $seed failed" }
    }
    if ($first) {   # wall time of the first seed (all arms x 4 configs) -> projected total
        Write-Host "PROJECTION:" (& $python -m coheal step3b-timing --stage stage1_first_seed --seconds $clock.Elapsed.TotalSeconds)
        $first = $false
    }
}
& $python -m coheal step3b-stage1
if ($LASTEXITCODE -ne 0) { throw "Stage 1 choice failed" }
Write-Host "Stage 1 finished: artifacts\step3b-stabilisation\stage1_report.md (send it before Stage 2)"
