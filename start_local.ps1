# Launch local Zero-Docker Demo (FastAPI :8000 + Streamlit 4-in-1 Console :8501)
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $Root

$Py = Join-Path $Root ".venv\Scripts\python.exe"
if (-not (Test-Path $Py)) {
    Write-Host "Creating Python 3.11 virtual environment via uv..." -ForegroundColor Cyan
    uv venv .venv --python 3.11
    uv pip install --python $Py -e ".[dev]"
}

# Generate ephemeral CSPRNG secrets for local demo if not supplied in environment (RBAC is ON by default)
function New-RandomSecret {
    return (& $Py -c "import secrets; print(secrets.token_urlsafe(32))").Trim()
}
if (-not $env:RBAC_API_SECRET) { $env:RBAC_API_SECRET = New-RandomSecret }
if (-not $env:SETTLEMENT_SIGNING_SECRET) { $env:SETTLEMENT_SIGNING_SECRET = New-RandomSecret }
if (-not $env:MCP_INTERNAL_TOKEN) { $env:MCP_INTERNAL_TOKEN = New-RandomSecret }
if (-not $env:PAYMENT_WEBHOOK_SECRET) { $env:PAYMENT_WEBHOOK_SECRET = New-RandomSecret }
if (-not $env:RBAC_ENFORCED) { $env:RBAC_ENFORCED = "true" }
if (-not $env:CONSOLE_ROLE) { $env:CONSOLE_ROLE = "SYSTEM" }

Write-Host "Seeding local demo database & synthetic images..." -ForegroundColor Cyan
& $Py -m data_seed.seed_business_db

Write-Host "Starting FastAPI gateway on http://127.0.0.1:8000 (RBAC enforced)..." -ForegroundColor Green
$ApiProc = Start-Process -FilePath $Py -ArgumentList "-m", "uvicorn", "api.main:app", "--host", "127.0.0.1", "--port", "8000" -PassThru

Start-Sleep -Seconds 2
Write-Host "Starting Streamlit 4-in-1 Console on http://localhost:8501 ..." -ForegroundColor Green
try {
    & $Py -m streamlit run web_console/app.py --server.port 8501
} finally {
    if ($ApiProc -and -not $ApiProc.HasExited) {
        Stop-Process -Id $ApiProc.Id -Force
    }
}
