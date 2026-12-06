# Step 3b C1: Result 1 on 5-UAV scenario VARIANTS (suite seed 20261129), all arms retrained,
# Seeds for every arm (matched hardware), 8 seeds. GDRR_PROTECTED_TL is kept only if the
# pre-declared preflight finds it differs from GDRR_IMMORTAL. Resumable per unit.
$ErrorActionPreference = "Stop"
$python = "..\.venv\Scripts\python.exe"
$seeds = @("7", "19", "31", "43", "59", "71", "83", "97")
$pre = & $python -m coheal step3b-preflight | ConvertFrom-Json
if ($LASTEXITCODE -ne 0) { throw "preflight failed" }
$arms = @("QMIX", "MATRA_ADAPTED", "COHEAL_QMIX", "GDRR_IMMORTAL", "GDRR_ON_R1", "GDRR_REPLICATED")
if (-not $pre.identical) { $arms += "GDRR_PROTECTED_TL" }
Write-Host "preflight: $($pre.decision); arms: $($arms -join ', ')"
$first = $true
foreach ($seed in $seeds) {
    $clock = [Diagnostics.Stopwatch]::StartNew()
    & $python -m coheal step3b-train --suite c1 --setting R --arms @arms --seeds $seed
    if ($LASTEXITCODE -ne 0) { throw "C1 seed $seed failed" }
    if ($first) { Write-Host "PROJECTION:" (& $python -m coheal step3b-timing --stage c1_first_seed --seconds $clock.Elapsed.TotalSeconds); $first = $false }
}
& $python -m coheal step3b-summary --suite c1 --setting R --seeds @seeds --name "c1-R"
& $python -m coheal step3b-summary --suite c1 --setting R --seeds 71 83 97 --name "c1-R-fresh3"
Write-Host "C1 finished: artifacts\step3b-stabilisation\reports\c1-*.md"
