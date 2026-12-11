#!/usr/bin/env bash
# ============================================================
# Run everything — Physics-Informed Groundwater project (macOS / Linux)
#
#   ./run_all.sh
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
#   PYTHON=/path/to/python   use this interpreter
#   PORT=8010                API port
#   SKIP_TESTS=1             skip step 4
# ============================================================
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

PORT="${PORT:-8010}"
case "$PORT" in ''|*[!0-9]*) PORT=8010 ;; esac   # ignore an invalid or empty PORT value
if [ "$PORT" -lt 1 ] || [ "$PORT" -gt 65535 ]; then PORT=8010; fi
BASE="http://127.0.0.1:${PORT}"
LOG="/tmp/gw_uvicorn_${PORT}.log"

echo "================ RUNNING ALL STEPS ================"
echo "ROOT: $ROOT"

# ---------- 0. Python + dependencies ----------
echo ""
echo "[0/5] Checking Python and dependencies..."

deps_ok() {
  "$1" - <<'PY' >/dev/null 2>&1
import fastapi, uvicorn, pandas, numpy, scipy, pyarrow, torch, xarray, matplotlib, sklearn, yaml, dotenv, netCDF4, pytest
PY
}

PY=""
for c in "${PYTHON:-}" "$ROOT/.venv/bin/python" \
         /opt/homebrew/Caskroom/miniforge/base/bin/python3.13 \
         python3.13 python3.12 python3.11 python3; do
  [ -z "$c" ] && continue
  command -v "$c" >/dev/null 2>&1 || [ -x "$c" ] || continue
  PY="$c"
  if deps_ok "$PY"; then break; fi
done

if [ -z "$PY" ]; then
  echo "  ERROR: no Python interpreter found. Install Python 3.11+ first."
  exit 1
fi

if ! deps_ok "$PY"; then
  echo "  Missing Python packages. Creating .venv and installing requirements.txt ..."
  if [ ! -x "$ROOT/.venv/bin/python" ]; then
    "$PY" -m venv "$ROOT/.venv"
  fi
  PY="$ROOT/.venv/bin/python"
  "$PY" -m pip install --upgrade pip
  "$PY" -m pip install -r "$ROOT/requirements.txt"
fi

if ! deps_ok "$PY"; then
  echo "  ERROR: dependency install did not complete."
  echo "  Run this by hand and read the error:"
  echo "    \"$PY\" -m pip install -r requirements.txt"
  exit 1
fi
echo "  python: $PY ($("$PY" --version 2>&1))"

# ---------- 1. Frontend ----------
echo ""
echo "[1/5] Building dashboard frontend..."
command -v node >/dev/null 2>&1 || { echo "  ERROR: node not found. Install Node 18+ first."; exit 1; }
command -v npm  >/dev/null 2>&1 || { echo "  ERROR: npm not found. Install Node 18+ first."; exit 1; }
cd "$ROOT/dashboard/frontend"
if [ ! -d node_modules ]; then
  echo "  node_modules missing — running npm install..."
  npm install
fi
npm run build
cd "$ROOT"

# ---------- 2. Start API ----------
echo ""
echo "[2/5] Starting FastAPI backend on ${BASE} ..."
if curl -fsS --max-time 2 "$BASE/api/health" >/dev/null 2>&1; then
  echo "  A server is already healthy on port ${PORT} — reusing it."
else
  nohup "$PY" -m uvicorn dashboard.backend.app:app --host 127.0.0.1 --port "$PORT" > "$LOG" 2>&1 &
  PID=$!
  disown "$PID" 2>/dev/null || true
  echo "  Backend started (pid $PID). Waiting for /api/health ..."
  ok=0
  for _ in $(seq 1 60); do
    if curl -fsS --max-time 2 "$BASE/api/health" >/dev/null 2>&1; then ok=1; break; fi
    if ! kill -0 "$PID" 2>/dev/null; then break; fi
    sleep 1
  done
  if [ "$ok" -ne 1 ]; then
    echo "  ERROR: backend did not start. Last lines of $LOG:"
    tail -n 25 "$LOG" 2>/dev/null || true
    exit 1
  fi
  echo "  <- backend healthy: $(curl -fsS "$BASE/api/health")"
fi

# ---------- 3. Endpoints ----------
echo ""
echo "[3/5] Checking every API endpoint..."
"$PY" scripts/check_endpoints.py --base-url "$BASE"

# ---------- 4. Tests ----------
echo ""
if [ "${SKIP_TESTS:-0}" = "1" ]; then
  echo "[4/5] Skipping pytest (SKIP_TESTS=1)."
else
  echo "[4/5] Running pytest validation suite..."
  "$PY" -m pytest tests --latest --fast -q
fi

# ---------- 5. Static report ----------
echo ""
echo "[5/5] Rebuilding static frontend reports..."
"$PY" frontend/build.py

# ---------- Done ----------
echo ""
echo "================ ALL STEPS COMPLETE ================"
echo "Dashboard:      ${BASE}/"
echo "API health:     ${BASE}/api/health"
echo "API models:     ${BASE}/api/models"
echo "API predictions:${BASE}/api/predictions"
echo "Server log:     ${LOG}"
echo ""
echo "The API keeps running in the background. Stop it with:"
echo "  kill \$(lsof -ti tcp:${PORT})     # macOS/Linux"
