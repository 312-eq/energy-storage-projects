# Windows helper: same as `make test` / `make demo` but without make.
# Usage:
#   .\run.ps1 -Test    run the numpy physics self-check (project 01)
#   .\run.ps1 -Demo    run the 02 pipeline self-check, then the synthetic PV demo
# Keep this file ASCII-only: Windows PowerShell 5.1 reads .ps1 as ANSI when there is no BOM.
param(
    [switch]$Test,
    [switch]$Demo
)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $MyInvocation.MyCommand.Path

if (-not ($Test -or $Demo)) {
    Write-Host 'Usage: .\run.ps1 -Test | -Demo'
    exit 1
}

if ($Test) {
    Write-Host '== 01 physics self-check (numpy only) ==' -ForegroundColor Cyan
    python "$root\01-na-ion-md\tests\test_physics.py"
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

if ($Demo) {
    Write-Host '== 02 pipeline self-check ==' -ForegroundColor Cyan
    python "$root\02-pv-forecast\tests\test_pipeline.py"
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

    Write-Host '== 02 synthetic PV + storage demo ==' -ForegroundColor Cyan
    Push-Location "$root\02-pv-forecast"
    try {
        python src/demo_synthetic.py --out results
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    }
    finally {
        Pop-Location
    }
}
