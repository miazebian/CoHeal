# Step 3b disclosed sensitivity (PLAN.md, "Deviation 3"): GDRR P2 with 2x episodes (2400 instead of 1200),
# GDRR_IMMORTAL and GDRR_ON_R1, the same Stage-1 seeds 7, 19, 31, 43, 59, the same base suite and setting R.
# Writes ONLY to artifacts\step3b-stabilisation\sensitivity-gdrr-p2-2x\ ; Stage-1/2 results are not touched.
# Does not change the chosen config (GDRR stays on P0). Resumable: rerun the script if interrupted.
# Expected wall time: about 25-30 min (about 160 s per unit, 10 units).
# Run the full test suite first (expected 229).
$ErrorActionPreference = "Stop"
$python = "..\.venv\Scripts\python.exe"
$root = "artifacts\step3b-stabilisation\sensitivity-gdrr-p2-2x"
$arms = @("GDRR_IMMORTAL", "GDRR_ON_R1")
$seeds = @("7", "19", "31", "43", "59")

$clock = [Diagnostics.Stopwatch]::StartNew()
foreach ($arm in $arms) {
    & $python -m coheal step3b-train --root $root --suite base --setting R --arms $arm --configs P2 --episodes 2400 --seeds @($seeds)
    if ($LASTEXITCODE -ne 0) { throw "P2 x2 $arm failed" }
}
Write-Host ("P2 x2 wall time: {0:N0} s (not added to timing.json)" -f $clock.Elapsed.TotalSeconds)
& $python -m coheal step3b-sensitivity --sensitivity-root $root
if ($LASTEXITCODE -ne 0) { throw "Sensitivity report failed" }
Write-Host "Done: $root\report.md (send it)"
