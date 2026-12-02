$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
$Py = Join-Path $Root ".venv\Scripts\python.exe"
if (-not (Test-Path $Py)) { $Py = "python" }

Push-Location $Root
try {
    & $Py (Join-Path $Root "scripts\reproduce_all.py") @args
} finally {
    Pop-Location
}
