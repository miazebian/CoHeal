# Step 3b Stage 2: chosen configs. R with 8 seeds (5 re-used from Stage 1 + 3 fresh);
# A, B, C2 with $abSeeds (6 by default; set to 8 if time allows). C4/BC/ABC are dropped.
# Resumable per (arm, config, seed). Reports in artifacts\step3b-stabilisation\reports.
$ErrorActionPreference = "Stop"
$python = "..\.venv\Scripts\python.exe"
$arms = @("QMIX", "MATRA_ADAPTED", "COHEAL_QMIX", "GDRR_IMMORTAL", "GDRR_ON_R1")
$proj = & $python -m coheal step3b-timing | ConvertFrom-Json
Write-Host "PROJECTION: $($proj.projected_total_hours) h; $($proj.note)"
$rSeeds = if ($proj.stage2_r_seeds -eq 6) { @("7", "19", "31", "43", "59", "71") } else { @("7", "19", "31", "43", "59", "71", "83", "97") }
$note = if ($proj.stage2_r_seeds -eq 6) { $proj.note } else { "" }
$abSeeds = @("7", "19", "31", "43", "59", "71")
$plan = [ordered]@{ "R" = $rSeeds; "A" = $abSeeds; "B" = $abSeeds; "C2" = $abSeeds }
$timed = $false
foreach ($setting in $plan.Keys) {
    foreach ($seed in $plan[$setting]) {
        $clock = [Diagnostics.Stopwatch]::StartNew()
        $existing = Test-Path "artifacts\step3b-stabilisation\base-$setting\runs\GDRR_ON_R1-*-seed$seed.json"
        & $python -m coheal step3b-train --suite base --setting $setting --arms @arms --seeds $seed
        if ($LASTEXITCODE -ne 0) { throw "Stage 2 $setting seed $seed failed" }
        if (-not $timed -and -not $existing) {   # first seed actually trained in Stage 2
            Write-Host "PROJECTION:" (& $python -m coheal step3b-timing --stage stage2_first_seed --seconds $clock.Elapsed.TotalSeconds)
            $timed = $true
        }
    }
    & $python -m coheal step3b-summary --suite base --setting $setting --seeds @($plan[$setting]) --name "base-$setting" --note "C4, BC and ABC dropped for time (3-seed Step 2/3 results remain on file). $note"
    if ($LASTEXITCODE -ne 0) { throw "summary $setting failed" }
}
$fresh = if ($proj.stage2_r_seeds -eq 6) { @("71") } else { @("71", "83", "97") }
& $python -m coheal step3b-summary --suite base --setting R --seeds @fresh --name "base-R-fresh" --note "Only seeds not used for the Stage-1 config choice. $note"
Write-Host "Stage 2 finished: artifacts\step3b-stabilisation\reports\base-*.md"
