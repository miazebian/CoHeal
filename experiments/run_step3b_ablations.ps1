# Step 3b ablations of COHEAL_QMIX (PLAN.md, "Deviation 4"), development data only.
# Four arms, each removing one component (config inherited from COHEAL_QMIX, never re-tuned):
#   COHEAL_NO_DEP_MASK, COHEAL_NO_DEP_OBS, COHEAL_NO_DEP (both), COHEAL_NO_SEED.
# Suites: base (setting R) and c1 (setting R), the same 8 seeds as Stage 2 R and C1.
# Units go into the existing base-R / c1-R folders (same cases, same rules.json); the existing
# reports are not changed (they list only the Stage-1 arms). Resumable per unit.
# Expected wall time: about 3 h (64 units; ~180 s per base unit, ~120 s per c1 unit). Run the full test suite first (expected 231).
$ErrorActionPreference = "Stop"
$python = "..\.venv\Scripts\python.exe"
$seeds = @("7", "19", "31", "43", "59", "71", "83", "97")
$arms = @("COHEAL_NO_DEP_MASK", "COHEAL_NO_DEP_OBS", "COHEAL_NO_DEP", "COHEAL_NO_SEED")
$clock = [Diagnostics.Stopwatch]::StartNew()
foreach ($suite in @("c1", "base")) {
    foreach ($seed in $seeds) {
        & $python -m coheal step3b-train --suite $suite --setting R --arms @arms --seeds $seed
        if ($LASTEXITCODE -ne 0) { throw "ablation $suite seed $seed failed" }
        Write-Host ("{0} seed {1} done, elapsed {2:N0} s" -f $suite, $seed, $clock.Elapsed.TotalSeconds)
    }
    & $python -m coheal step3b-summary --suite $suite --setting R --seeds @seeds --name "ablation-$suite-R" --ablations
    if ($LASTEXITCODE -ne 0) { throw "ablation summary $suite failed" }
}
Write-Host "Done: artifacts\step3b-stabilisation\reports\ablation-*.md (send them)"
