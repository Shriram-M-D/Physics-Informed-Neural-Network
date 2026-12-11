# ============================================================
# Run everything — Physics-Informed Groundwater project (Windows, PowerShell)
#
#   .\run_all.ps1
#   (or double-click run_all.bat)
#
# Steps:
#   0. Find a Python and install missing Python packages (requirements.txt)
#   1. Install Node packages if needed, then build the dashboard frontend
#   2. Start the FastAPI backend on 127.0.0.1:8010
#   3. Check every API endpoint
#   4. Run the pytest validation suite
#   5. Rebuild the static analysis report
#
# Optional environment variables:
#   $env:PYTHON = "C:\path\to\python.exe"   use this interpreter
#   $env:PORT   = "8010"                    API port
#   $env:SKIP_TESTS = "1"                   skip step 4
# ============================================================
Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$ROOT = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $ROOT

$Port = if ($env:PORT) { $env:PORT } else { "8010" }
$portNum = 0
if (-not [int]::TryParse($Port, [ref]$portNum) -or $portNum -lt 1 -or $portNum -gt 65535) { $Port = "8010" }
$Base = "http://127.0.0.1:$Port"
$Log = Join-Path $env:TEMP "gw_uvicorn_$Port.log"
$ErrLog = Join-Path $env:TEMP "gw_uvicorn_$Port.err.log"

Write-Host "================ RUNNING ALL STEPS ================"
Write-Host "ROOT: $ROOT"

# ---------- 0. Python + dependencies ----------
Write-Host "`n[0/5] Checking Python and dependencies..."

function Test-Deps {
    param([string]$Py)
    & $Py -c "import fastapi, uvicorn, pandas, numpy, scipy, pyarrow, torch, xarray, matplotlib, sklearn, yaml, dotenv, netCDF4, pytest" 2>$null
    return ($LASTEXITCODE -eq 0)
}

$candidates = @()
if ($env:PYTHON) { $candidates += $env:PYTHON }
$candidates += (Join-Path $ROOT ".venv\Scripts\python.exe")
$candidates += "python"

$PY = $null
foreach ($c in $candidates) {
    if (-not $c) { continue }
    $cmd = Get-Command $c -ErrorAction SilentlyContinue
    if (-not $cmd -and -not (Test-Path $c)) { continue }
    $PY = $c
    if (Test-Deps $PY) { break }
}

if (-not $PY) {
    Write-Host "  ERROR: no Python found. Install Python 3.11+ from python.org and tick 'Add python.exe to PATH'."
    exit 1
}

if (-not (Test-Deps $PY)) {
    Write-Host "  Missing Python packages. Creating .venv and installing requirements.txt (this can take several minutes) ..."
    $venvPy = Join-Path $ROOT ".venv\Scripts\python.exe"
    if (-not (Test-Path $venvPy)) {
        & $PY -m venv (Join-Path $ROOT ".venv")
    }
    $PY = $venvPy
    & $PY -m pip install --upgrade pip
    & $PY -m pip install -r (Join-Path $ROOT "requirements.txt")
}

if (-not (Test-Deps $PY)) {
    Write-Host "  ERROR: dependency install did not complete."
    Write-Host "  Run this by hand and read the error:"
    Write-Host "    `"$PY`" -m pip install -r requirements.txt"
    exit 1
}
$pyVersion = & $PY --version 2>&1
Write-Host "  python: $PY ($pyVersion)"

# ---------- 1. Frontend ----------
Write-Host "`n[1/5] Building dashboard frontend..."
if (-not (Get-Command node -ErrorAction SilentlyContinue)) {
    Write-Host "  ERROR: node not found. Install Node.js 18+ from nodejs.org."
    exit 1
}
if (-not (Get-Command npm -ErrorAction SilentlyContinue)) {
    Write-Host "  ERROR: npm not found. Install Node.js 18+ from nodejs.org."
    exit 1
}
Push-Location (Join-Path $ROOT "dashboard\frontend")
try {
    if (-not (Test-Path "node_modules")) {
        Write-Host "  node_modules missing - running npm install..."
        npm install
        if ($LASTEXITCODE -ne 0) { throw "npm install failed" }
    }
    npm run build
    if ($LASTEXITCODE -ne 0) { throw "npm run build failed" }
} finally {
    Pop-Location
}

# ---------- 2. Start API ----------
Write-Host "`n[2/5] Starting FastAPI backend on $Base ..."
$healthy = $false
try {
    $h = Invoke-RestMethod -Uri "$Base/api/health" -TimeoutSec 2
    if ($h.ok) { $healthy = $true }
} catch { }

if ($healthy) {
    Write-Host "  A server is already healthy on port $Port - reusing it."
} else {
    $proc = Start-Process -FilePath $PY `
        -ArgumentList "-m", "uvicorn", "dashboard.backend.app:app", "--host", "127.0.0.1", "--port", $Port `
        -WorkingDirectory $ROOT -RedirectStandardOutput $Log -RedirectStandardError $ErrLog -PassThru
    Write-Host "  Backend started (pid $($proc.Id)). Waiting for /api/health ..."
    $ok = $false
    for ($i = 0; $i -lt 60; $i++) {
        Start-Sleep -Seconds 1
        try {
            $h = Invoke-RestMethod -Uri "$Base/api/health" -TimeoutSec 2
            if ($h.ok) { $ok = $true; break }
        } catch { }
        if ($proc.HasExited) { break }
    }
    if (-not $ok) {
        Write-Host "  ERROR: backend did not start. Last lines of the log:"
        if (Test-Path $Log) { Get-Content $Log -Tail 25 }
        if (Test-Path $ErrLog) { Get-Content $ErrLog -Tail 25 }
        exit 1
    }
    Write-Host "  <- backend healthy: $($h | ConvertTo-Json -Compress)"
}

# ---------- 3. Endpoints ----------
Write-Host "`n[3/5] Checking every API endpoint..."
& $PY (Join-Path $ROOT "scripts\check_endpoints.py") --base-url $Base
if ($LASTEXITCODE -ne 0) {
    Write-Host "  ERROR: some endpoints failed."
    exit 1
}

# ---------- 4. Tests ----------
Write-Host ""
if ($env:SKIP_TESTS -eq "1") {
    Write-Host "[4/5] Skipping pytest (SKIP_TESTS=1)."
} else {
    Write-Host "[4/5] Running pytest validation suite..."
    & $PY -m pytest tests --latest --fast -q
    if ($LASTEXITCODE -ne 0) {
        Write-Host "  ERROR: pytest failed."
        exit 1
    }
}

# ---------- 5. Static report ----------
Write-Host "`n[5/5] Rebuilding static frontend reports..."
& $PY (Join-Path $ROOT "frontend\build.py")
if ($LASTEXITCODE -ne 0) {
    Write-Host "  ERROR: frontend/build.py failed."
    exit 1
}

# ---------- Done ----------
Write-Host "`n================ ALL STEPS COMPLETE ================"
Write-Host "Dashboard:       $Base/"
Write-Host "API health:      $Base/api/health"
Write-Host "API models:      $Base/api/models"
Write-Host "API predictions: $Base/api/predictions"
Write-Host "Server log:      $Log"
Write-Host ""
Write-Host "The API keeps running in the background. Stop it with:"
Write-Host "  Get-NetTCPConnection -LocalPort $Port -State Listen | ForEach-Object { Stop-Process -Id `$_.OwningProcess }"
