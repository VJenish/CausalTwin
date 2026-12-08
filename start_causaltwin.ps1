Write-Host "Starting CausalTwin AIOps Backend (port 8000) and Frontend (port 5173)..." -ForegroundColor Cyan

$backendDir = Join-Path $PSScriptRoot "backend"
$frontendDir = Join-Path $PSScriptRoot "frontend"

$backendCmd = "Set-Location '$backendDir'; python -m uvicorn app.main:app --host 127.0.0.1 --port 8000"
$frontendCmd = "Set-Location '$frontendDir'; npm run dev"

Start-Process powershell -ArgumentList "-NoExit", "-Command", $backendCmd
Start-Sleep -Seconds 2
Start-Process powershell -ArgumentList "-NoExit", "-Command", $frontendCmd

Write-Host "CausalTwin is launching! Open http://localhost:5173 in your browser." -ForegroundColor Green
