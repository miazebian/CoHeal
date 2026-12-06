# Step 3b Deviation 5: rerun the C2 sensitivity sweep with the decision retry.
# The first-run cells are MOVED (not deleted) to c2-sweep\superseded-no-retry\ together with its report.
# Then the full sweep is rerun (all 16 cells, about 2-3 h) and every new cell is compared with its
# first-run version (cases that changed, per arm). Resumable: rerun the script if interrupted.
# Run the full test suite first (expected 234).
$ErrorActionPreference = "Stop"
$python = "..\.venv\Scripts\python.exe"
$sweep = "artifacts\step3b-stabilisation\c2-sweep"
$archive = "$sweep\superseded-no-retry"
if (-not (Test-Path "$archive\cells")) {
    New-Item -ItemType Directory -Force "$archive" | Out-Null
    Move-Item "$sweep\cells" "$archive\cells"
    foreach ($f in @("report.md", "report.json")) { if (Test-Path "$sweep\$f") { Move-Item "$sweep\$f" "$archive\$f" } }
}
& $python -m coheal c2-sweep --output $sweep
if ($LASTEXITCODE -ne 0) { throw "C2 sweep rerun failed" }
& $python -m coheal c2-sweep-compare --output $sweep --previous "$archive\cells"
if ($LASTEXITCODE -ne 0) { throw "comparison failed" }
Write-Host "Done: $sweep\report.md and $sweep\comparison.md (send both)"
