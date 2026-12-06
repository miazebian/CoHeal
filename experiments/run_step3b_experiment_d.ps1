# Step 3b Experiment D (artifacts\step3b-stabilisation\PLAN-D-agent-dependencies.md): does knowing the
# recovery agent's OWN prerequisites improve learned recovery? Suite d (scenario seed 20261202), development data.
# Arms: COHEAL_QMIX, COHEAL_NO_DEP (single-factor), MATRA_ADAPTED, QMIX, GDRR_IMMORTAL; frozen Stage-1 configs.
# Settings: R (failed commands rejected at once) and C2 (failed commands hold their locks for 2 s).
# 8 seeds. Resumable per unit. Expected wall time: about 2.5-3.5 h (80 units).
# Run the full test suite first (expected 238).
$ErrorActionPreference = "Stop"
$python = "..\.venv\Scripts\python.exe"
$seeds = @("7", "19", "31", "43", "59", "71", "83", "97")
$arms = @("COHEAL_QMIX", "COHEAL_NO_DEP", "MATRA_ADAPTED", "QMIX", "GDRR_IMMORTAL")
$clock = [Diagnostics.Stopwatch]::StartNew()
foreach ($setting in @("C2", "R")) {
    foreach ($seed in $seeds) {
        & $python -m coheal step3b-train --suite d --setting $setting --arms @arms --seeds $seed
        if ($LASTEXITCODE -ne 0) { throw "Experiment D $setting seed $seed failed" }
        Write-Host ("{0} seed {1} done, elapsed {2:N0} s" -f $setting, $seed, $clock.Elapsed.TotalSeconds)
    }
    & $python -m coheal step3b-summary --suite d --setting $setting --seeds @seeds --name "d-$setting"
    if ($LASTEXITCODE -ne 0) { throw "Experiment D summary $setting failed" }
}
Write-Host "Done: artifacts\step3b-stabilisation\reports\d-C2.md and d-R.md (send both)"
