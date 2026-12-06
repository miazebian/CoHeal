# Step 3b deviation (PLAN.md, "Deviations"): rerun ONLY config P3 for GDRR_IMMORTAL and GDRR_ON_R1,
# Stage-1 seeds 7, 19, 31, 43, 59, after the PPO leftover-minibatch fix. Same episodes, same suite,
# same seeds; the Stage-1 selection rule is then reapplied UNCHANGED (step3b-stage1).
# The pre-fix P3 results are MOVED (not deleted) to base-R\superseded-P3-leftover-batch\, together
# with the pre-fix stage1_choice.json / stage1_report.md. Resumable: rerun the script if interrupted.
# Run the full test suite first (expected 225).
$ErrorActionPreference = "Stop"
$python = "..\.venv\Scripts\python.exe"
$root = "artifacts\step3b-stabilisation"
$base = "$root\base-R"
$archive = "$base\superseded-P3-leftover-batch"
$arms = @("GDRR_IMMORTAL", "GDRR_ON_R1")
$seeds = @("7", "19", "31", "43", "59")

if (-not (Test-Path "$base\runs")) { throw "No Stage 1 results at $base" }
foreach ($sub in @("runs", "logs", "checkpoints")) { New-Item -ItemType Directory -Force "$archive\$sub" | Out-Null }
if (-not (Test-Path "$archive\stage1_choice.json")) {
    Copy-Item "$root\stage1_choice.json" "$archive\stage1_choice.json"
    Copy-Item "$root\stage1_report.md" "$archive\stage1_report.md"
}
foreach ($arm in $arms) {
    foreach ($seed in $seeds) {
        $stem = "$arm-P3-seed$seed"
        if (Test-Path "$archive\runs\$stem.json") { continue }      # already archived; any run file now is a fixed rerun
        if (-not (Test-Path "$base\runs\$stem.json")) { throw "Missing original P3 unit $stem" }
        Move-Item "$base\runs\$stem.json" "$archive\runs\$stem.json"
        if (Test-Path "$base\logs\$stem.log") { Move-Item "$base\logs\$stem.log" "$archive\logs\$stem.log" }
        if (Test-Path "$base\checkpoints\$stem.pt") { Move-Item "$base\checkpoints\$stem.pt" "$archive\checkpoints\$stem.pt" }
    }
}
$clock = [Diagnostics.Stopwatch]::StartNew()
foreach ($arm in $arms) {
    & $python -m coheal step3b-train --suite base --setting R --arms $arm --configs P3 --seeds @($seeds)
    if ($LASTEXITCODE -ne 0) { throw "P3 rerun $arm failed" }
}
Write-Host ("P3 rerun wall time: {0:N0} s (not added to timing.json)" -f $clock.Elapsed.TotalSeconds)
& $python -m coheal step3b-stage1
if ($LASTEXITCODE -ne 0) { throw "Stage 1 choice failed" }
Write-Host "Done: $root\stage1_report.md (send it); pre-fix version in $archive"
