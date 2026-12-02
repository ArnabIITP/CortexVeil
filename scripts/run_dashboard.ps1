$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
$Py = Join-Path $Root ".venv\Scripts\python.exe"
if (-not (Test-Path $Py)) { $Py = "python" }

Push-Location $Root
try {
    & $Py -m streamlit run (Join-Path $Root "app.py") --server.port 8501 --server.address 127.0.0.1 --server.headless true --browser.gatherUsageStats false
} finally {
    Pop-Location
}
