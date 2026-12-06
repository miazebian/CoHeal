# Step 4 (artifacts\step3b-stabilisation\FREEZE.md): evaluate every frozen checkpoint ONCE on the held-out suites,
# then the held-out rule-based C2 on fresh generated systems. No training, no selection, no re-tuning.
# Requires freeze_step4.json (experiments\make_step4_freeze.py) to exist first. Resumable per unit.
# Expected wall time: about 1-1.5 h (330 frozen units x 96 cases, plus C2).
$ErrorActionPreference = "Stop"
$python = "..\.venv\Scripts\python.exe"
if (-not (Test-Path "artifacts\step3b-stabilisation\freeze_step4.json")) { throw "Write the freeze first" }
$clock = [Diagnostics.Stopwatch]::StartNew()
$main = @("QMIX", "MATRA_ADAPTED", "COHEAL_QMIX", "GDRR_IMMORTAL", "GDRR_ON_R1")
$abl = @("COHEAL_NO_DEP_MASK", "COHEAL_NO_DEP_OBS", "COHEAL_NO_DEP", "COHEAL_NO_SEED")
$d = @("COHEAL_QMIX", "COHEAL_NO_DEP", "MATRA_ADAPTED", "QMIX", "GDRR_IMMORTAL")
$eight = @("7", "19", "31", "43", "59", "71", "83", "97")
$six = @("7", "19", "31", "43", "59", "71")
$jobs = @(
    @("base_h", "R", ($main + $abl), $eight),
    @("base_h", "A", $main, $six), @("base_h", "B", $main, $six), @("base_h", "C2", $main, $six),
    @("c1_h", "R", ($main + @("GDRR_REPLICATED", "GDRR_PROTECTED_TL") + $abl), $eight),
    @("d_h", "C2", $d, $eight), @("d_h", "R", $d, $eight))
foreach ($job in $jobs) {
    $suite, $setting, $arms, $seeds = $job
    & $python -m coheal step3b-heldout --suite $suite --setting $setting --arms @arms --seeds @seeds
    if ($LASTEXITCODE -ne 0) { throw "held-out $suite $setting failed" }
    Write-Host ("{0}-{1} evaluated, elapsed {2:N0} s" -f $suite, $setting, $clock.Elapsed.TotalSeconds)
}
# Reports (same summary code as development; labelled HELD-OUT)
foreach ($setting in @("R", "A", "B", "C2")) {
    $s = if ($setting -eq "R") { $eight } else { $six }
    & $python -m coheal step3b-summary --suite base_h --setting $setting --seeds @s --name "H-base-$setting"
    if ($LASTEXITCODE -ne 0) { throw "summary base_h $setting failed" }
}
& $python -m coheal step3b-summary --suite base_h --setting R --seeds @eight --ablations --name "H-ablation-base-R"
& $python -m coheal step3b-summary --suite c1_h --setting R --seeds @eight --name "H-c1-R"
& $python -m coheal step3b-summary --suite c1_h --setting R --seeds @eight --ablations --name "H-ablation-c1-R"
& $python -m coheal step3b-summary --suite d_h --setting C2 --seeds @eight --name "H-d-C2"
& $python -m coheal step3b-summary --suite d_h --setting R --seeds @eight --name "H-d-R"
if ($LASTEXITCODE -ne 0) { throw "held-out summaries failed" }
& $python -m coheal architecture-c2 --heldout --output artifacts\step3b-stabilisation\c2-heldout
if ($LASTEXITCODE -ne 0) { throw "held-out C2 failed" }
Write-Host ("Done in {0:N0} s: artifacts\step3b-stabilisation\reports\H-*.md and c2-heldout\report.md (send them)" -f $clock.Elapsed.TotalSeconds)
