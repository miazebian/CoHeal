# Step 3: GDRR-inspired central controller, trained and evaluated on the SAME cases as
# each finished Step 2 run (the manifest hash is checked; the run stops if cases differ).
# Two pre-declared controller placements, 3 training seeds each (taken from the reference):
#   GDRR_IMMORTAL  the paper's assumption: the controller never fails
#   GDRR_ON_R1     the controller runs inside the R1 recovery process and fails with it
#
# Usage (from E:\Downloads\CoHeal_Starter\CoHeal):
#   powershell -ExecutionPolicy Bypass -File experiments\run_step3_gdrr.ps1
# Roughly 12-15 minutes per reference on a laptop CPU; existing output folders are skipped.

$ErrorActionPreference = "Stop"
$python = "..\.venv\Scripts\python.exe"
$references = @("R", "A", "B", "C2", "C4", "BC", "ABC")
foreach ($name in $references) {
    $reference = "artifacts\learned-$name"
    $output = "artifacts\gdrr-$name"
    if (-not (Test-Path $reference)) { Write-Host "skip $name (no $reference)"; continue }
    if (Test-Path $output) { Write-Host "skip $name (exists)"; continue }
    Write-Host "=== gdrr-$name ==="
    & $python -m coheal gdrr-baseline --reference $reference --output $output
    if ($LASTEXITCODE -ne 0) { throw "gdrr-$name failed" }
}
Write-Host "All runs finished. Send artifacts\gdrr-*\report.md (or the printed summaries)."
