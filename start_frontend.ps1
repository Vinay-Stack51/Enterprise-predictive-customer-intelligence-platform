# Starts the Enterprise Plotly + Streamlit frontend on http://localhost:8501
$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $RepoRoot

if (-not $env:API_BASE_URL) {
    $env:API_BASE_URL = "http://localhost:8000/api/v1"
}

Write-Host "[INFO] Starting Enterprise CX Intelligence Dashboard (API: $env:API_BASE_URL)..." -ForegroundColor Cyan
streamlit run streamlit_app/app.py --server.port 8501
