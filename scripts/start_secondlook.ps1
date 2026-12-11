<#
.SYNOPSIS
Starts SecondLook on this computer: one local server at http://127.0.0.1:8765/ that serves the
page and the API from the same origin.

.DESCRIPTION
Builds the frontend first when frontend\dist is missing (or with -Rebuild), then runs the local
backend (python -m secondlook.app) from the project's .venv with src on PYTHONPATH. The models
load from the local cache in the background; Analyze stays unavailable until they are ready.
Nothing is downloaded or installed: if frontend\node_modules is missing, the script stops and
says how to install the locked frontend packages. Press Ctrl+C to stop the server.

If script execution is disabled on this computer, run it for this process only with:
  powershell -ExecutionPolicy Bypass -File .\scripts\start_secondlook.ps1

.PARAMETER Port
TCP port on 127.0.0.1 (default 8765).

.PARAMETER Rebuild
Rebuild the frontend even if a build already exists.

.PARAMETER ApiOnly
Do not build the frontend; serve only the API (the page at / then says it is not built).
#>
[CmdletBinding()]
param(
    [ValidateRange(1, 65535)]
    [int]$Port = 8765,
    [switch]$Rebuild,
    [switch]$ApiOnly
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
$Python = Join-Path $Root ".venv\Scripts\python.exe"
$Frontend = Join-Path $Root "frontend"
$Index = Join-Path $Frontend "dist\index.html"

function Stop-WithMessage([string]$Message) {
    Write-Host ""
    Write-Host "SecondLook did not start: $Message" -ForegroundColor Red
    exit 1
}

if (-not (Test-Path $Python)) {
    Stop-WithMessage "the project environment is missing ($Python). Create .venv and install requirements-app.txt first."
}

$busy = Get-NetTCPConnection -State Listen -LocalPort $Port -ErrorAction SilentlyContinue
if ($busy) {
    Stop-WithMessage "port $Port is already in use (process $($busy[0].OwningProcess)). Stop it, or pass -Port <number>."
}

if (-not $ApiOnly -and ($Rebuild -or -not (Test-Path $Index))) {
    $npm = Get-Command npm -ErrorAction SilentlyContinue
    if (-not $npm) {
        Stop-WithMessage "the frontend is not built and npm was not found. Install Node.js, or use -ApiOnly."
    }
    if (-not (Test-Path (Join-Path $Frontend "node_modules"))) {
        Stop-WithMessage "frontend packages are not installed. Run 'npm ci' in the frontend folder once, then start again."
    }
    Write-Host "Building the frontend..."
    Push-Location $Frontend
    try {
        # npm.cmd, not npm: npm 10's npm.ps1 rebuilds its arguments from the calling statement and,
        # inside this try block, turns "npm run build" into "npm pm run build".
        & npm.cmd run build
        $built = $LASTEXITCODE
    }
    finally {
        Pop-Location
    }
    if ($built -ne 0 -or -not (Test-Path $Index)) {
        Stop-WithMessage "the frontend build failed (see the output above)."
    }
}

$sourcePath = Join-Path $Root "src"
if ($env:PYTHONPATH) {
    $env:PYTHONPATH = "$sourcePath;$env:PYTHONPATH"
}
else {
    $env:PYTHONPATH = $sourcePath
}

Write-Host ""
Write-Host "SecondLook - local uncertainty signal, not a truth detector."
if ($ApiOnly -or -not (Test-Path $Index)) {
    Write-Host "API only: http://127.0.0.1:$Port/v1/ready"
}
else {
    Write-Host "Open http://127.0.0.1:$Port/ in your browser. The models take about a minute to load."
}
Write-Host "Press Ctrl+C to stop."
Write-Host ""

Push-Location $Root
try {
    & $Python -m secondlook.app --host 127.0.0.1 --port $Port
    $code = $LASTEXITCODE
}
finally {
    Pop-Location
}
exit $code
