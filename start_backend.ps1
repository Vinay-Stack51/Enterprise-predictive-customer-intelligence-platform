# Starts the FastAPI backend on http://localhost:8000
# Usage:
#   .\start_backend.ps1                  (uses .env / PostgreSQL)
#   .\start_backend.ps1 -UseSqliteDemo   (uses local SQLite fallback without PostgreSQL)

param(
    [switch]$UseSqliteDemo
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location "$RepoRoot\backend"

if ($UseSqliteDemo) {
    $env:USE_SQLITE_FALLBACK = "true"
    $env:DATABASE_URL = ""
    Write-Host "[INFO] Starting backend with SQLite fallback (data\cx_platform.db)..." -ForegroundColor Cyan
} else {
    Write-Host "[INFO] Starting backend with configured PostgreSQL settings (.env)..." -ForegroundColor Cyan
}

uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
