"""
Training Dashboard Server — FastAPI + WebSocket
Shows ONLY the currently running training: progress %, ETA, live loss curves.
Run: uvicorn src.dashboard.server:app --port 8000 --reload
"""

import json
import asyncio
import os
import glob
import time
from pathlib import Path
from typing import Optional
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse
import uvicorn

app = FastAPI(title="GW-PINN Training Dashboard")

# State shared between training process and dashboard
RUNS_DIR = Path(__file__).parent.parent.parent / "backend" / "runs"
ACTIVE_RUN_FILE = Path(__file__).parent / "active_run.json"

# WebSocket connection manager
class ConnectionManager:
    def __init__(self):
        self.active: list[WebSocket] = []

    async def connect(self, ws: WebSocket):
        await ws.accept()
        self.active.append(ws)

    def disconnect(self, ws: WebSocket):
        if ws in self.active:
            self.active.remove(ws)

    async def broadcast(self, data: dict):
        dead = []
        for ws in self.active:
            try:
                await ws.send_json(data)
            except Exception:
                dead.append(ws)
        for ws in dead:
            self.disconnect(ws)

manager = ConnectionManager()


HEARTBEAT_STALE_S = 180   # active_run.json older than this with no live PID => not running


def _pid_alive(pid) -> bool:
    try:
        os.kill(int(pid), 0)
        return True
    except (ProcessLookupError, ValueError, TypeError):
        return False
    except PermissionError:
        return True


ACTIVE_RUNS_DIR = Path(__file__).parent / "active_runs"


def _load_live(path: Path) -> Optional[dict]:
    """Load one heartbeat file; None unless its writer is alive and the heartbeat is fresh."""
    try:
        with open(path) as f:
            info = json.load(f)
        age = time.time() - path.stat().st_mtime
    except Exception:
        return None
    pid = info.get("pid")
    if pid is not None and not _pid_alive(pid):
        return None
    if pid is None and age > HEARTBEAT_STALE_S:
        return None
    if age > HEARTBEAT_STALE_S * 5:      # hung writer
        return None
    info["_hb_mtime"] = path.stat().st_mtime
    return info


def find_active_run() -> Optional[dict]:
    """Return the CURRENTLY RUNNING training job (freshest heartbeat), or None.

    Heartbeats: src/dashboard/active_runs/<run_id>.json (one per live trainer process) and the
    legacy src/dashboard/active_run.json. A run counts only if its PID is alive and the heartbeat is
    fresh. There is deliberately NO fallback that scans backend/runs/ for the newest losses.json:
    that would present a finished or crashed run as live training.
    """
    cands = []
    paths = list(ACTIVE_RUNS_DIR.glob("*.json")) if ACTIVE_RUNS_DIR.exists() else []
    if ACTIVE_RUN_FILE.exists():
        paths.append(ACTIVE_RUN_FILE)
    for pth in paths:
        info = _load_live(pth)
        if info:
            cands.append(info)
    if not cands:
        return None
    info = max(cands, key=lambda i: i["_hb_mtime"])
    info["n_live_runs"] = len(cands)

    losses = []
    losses_path = info.get("losses_path", "")
    if losses_path and Path(losses_path).exists():
        try:
            with open(losses_path) as f:
                losses = json.load(f)
        except Exception:
            losses = []
    info["losses"] = losses
    info["mtime"] = info["_hb_mtime"]
    return info


def compute_progress(run_info: dict) -> dict:
    """Compute progress metrics from run info."""
    config = run_info.get("config", {})
    losses = run_info.get("losses", [])

    # Config layout from config.json: {"name":"...", "config": {"train": {...}}}
    # Try both layouts
    inner  = config.get("config", config)              # unwrap one level if present
    train_cfg = inner.get("train", {})
    if not train_cfg:
        train_cfg = config.get("train", {})

    total_iters = int(train_cfg.get("iters", train_cfg.get("adam_iters", 1000)))
    total_iters += int(train_cfg.get("lbfgs_iters", 0))
    if total_iters == 0:
        total_iters = 15000  # fallback for R5a

    # Current iter from losses list
    current_iter = 0
    if isinstance(losses, list) and losses:
        current_iter = losses[-1].get("iter", len(losses) - 1)

    pct = min(100.0, (current_iter / max(total_iters, 1)) * 100)

    # ETA from actual elapsed time stored in losses
    eta_secs = 0
    if isinstance(losses, list) and len(losses) > 1:
        eta_secs = float(losses[-1].get("eta_s", 0))

    # Extract full loss history (all points, not just last 100)
    loss_history = []
    if isinstance(losses, list):
        for entry in losses:
            loss_history.append({
                "iter":      entry.get("iter", 0),
                "loss":      entry.get("loss", entry.get("total", 0)),
                "wells":     entry.get("wells", entry.get("loss_wells", 0)),
                "grace":     entry.get("grace", entry.get("loss_grace", 0)),
                "pde":       entry.get("pde",   entry.get("loss_pde", 0)),
                "pde_weight":entry.get("pde_weight", 0),
                "lr":        entry.get("lr", 0),
                "val_nse":   entry.get("val_nse"),
                "val_rmse":  entry.get("val_rmse"),
            })

    # Config name: top-level "name" field
    cfg_name = (config.get("name")
                or inner.get("name")
                or run_info.get("run_id", "unknown"))

    h = int(eta_secs // 3600)
    m = int((eta_secs % 3600) // 60)
    s = int(eta_secs % 60)
    eta_human = f"{h}h {m}m {s}s" if h > 0 else f"{m}m {s}s"

    return {
        "run_id":       run_info["run_id"],
        "current_iter": current_iter,
        "total_iters":  total_iters,
        "pct":          round(pct, 1),
        "eta_secs":     int(eta_secs),
        "eta_human":    eta_human,
        "loss_history": loss_history,
        "config_name":  cfg_name,
        "architecture": run_info.get("architecture", ""),
        "n_params":     run_info.get("n_params"),
        "seed":         run_info.get("seed"),
        "stage":        run_info.get("stage", ""),
        "n_live_runs":  run_info.get("n_live_runs", 1),
        "latest_val":   {k: v for k, v in (losses[-1] if losses else {}).items()
                         if k.startswith("val_")},
    }


# Background task: poll run state and push to WebSocket clients
async def poll_and_broadcast():
    last_mtime = 0.0
    while True:
        await asyncio.sleep(2)
        try:
            run_info = find_active_run()
            if run_info is None:
                await manager.broadcast({"type": "idle", "message": "No active training run found."})
                continue

            # Check if file changed
            current_mtime = run_info.get("mtime", 0)

            # Always send update (every 2s) even without file change
            progress = compute_progress(run_info)
            await manager.broadcast({"type": "progress", **progress})
            last_mtime = current_mtime
        except Exception as e:
            await manager.broadcast({"type": "error", "message": str(e)})


@app.on_event("startup")
async def startup_event():
    asyncio.create_task(poll_and_broadcast())


@app.get("/", response_class=HTMLResponse)
async def get_dashboard():
    static_path = Path(__file__).parent / "static" / "index.html"
    if static_path.exists():
        return static_path.read_text()
    return HTMLResponse(INLINE_DASHBOARD_HTML)


@app.websocket("/ws")
async def websocket_endpoint(ws: WebSocket):
    await manager.connect(ws)
    try:
        while True:
            await ws.receive_text()  # keep alive
    except WebSocketDisconnect:
        manager.disconnect(ws)


@app.get("/api/status")
async def get_status():
    run_info = find_active_run()
    if run_info is None:
        return {"status": "idle"}
    return {"status": "running", **compute_progress(run_info)}


# ── Read-only result endpoints: everything below is read from real artifacts on disk ──────────
PROJECT_ROOT = Path(__file__).parent.parent.parent
REPORTS_DIR = PROJECT_ROOT / "reports"
BASELINE_METRICS = PROJECT_ROOT / "backend" / "results" / "metrics.json"

_KEEP_TEST = ["nse", "nse_pooled", "kge", "rmse_head_m", "temporal_anomaly_nse_pooled",
              "temporal_anomaly_nse_median", "nse_debiased", "nse_pooled_debiased", "rmse_debiased_m", "n_wells_scored"]


def _clean(x):
    """Replace NaN/inf by None so every endpoint returns strict JSON."""
    import math
    if isinstance(x, float):
        return x if math.isfinite(x) else None
    if isinstance(x, dict):
        return {k: _clean(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_clean(v) for v in x]
    return x


def _read_json(path: Path):
    try:
        with open(path) as f:
            return _clean(json.load(f))
    except Exception:
        return None


@app.get("/api/history")
async def api_history():
    """Every finished run that wrote metrics.json (newest first). `comparable` = scored on the dh_m anomaly
    target that the LSTM / XGBoost baselines use; legacy R5a runs scored head_m (topography) and are NOT comparable."""
    out = []
    for d in sorted(RUNS_DIR.iterdir(), reverse=True) if RUNS_DIR.exists() else []:
        m = _read_json(d / "metrics.json") if d.is_dir() else None
        if not isinstance(m, dict) or "test" not in m:
            continue
        cfg = _read_json(d / "config.json") or {}
        c = cfg.get("config", {}) if isinstance(cfg.get("config"), dict) else {}
        target = c.get("target", "head_m")
        out.append({
            "run_id": d.name, "name": cfg.get("name", d.name), "arch": c.get("arch", "deeponet"),
            "target": target, "comparable": target == "dh_m", "seed": c.get("seed"),
            "mode": c.get("mode", "simulation"), "ablate": c.get("ablate", []),
            "mtime": (d / "metrics.json").stat().st_mtime,
            "test": {k: m["test"].get(k) for k in _KEEP_TEST if k in m["test"]},
            "val": {k: m.get("val", {}).get(k) for k in _KEEP_TEST if k in m.get("val", {})},
            "physics": m.get("physics"), "grace": m.get("grace"), "n_params": m.get("n_params"),
        })
    return _clean(out)


@app.get("/api/baselines")
async def api_baselines():
    j = _read_json(BASELINE_METRICS) or {}
    rows = []
    for r in j.get("metrics", []):
        if r.get("task") in ("simulation_ungauged", "forecast_gauged"):
            rows.append({k: r.get(k) for k in ("model", "task", "nse", "nse_pooled", "kge", "rmse_head_m",
                                               "n_points", "n_wells_scored", "run_id")})
    return rows


@app.get("/api/tests")
async def api_tests():
    """Latest validation-suite result (reports/test_results.json + reports/junit.xml if present)."""
    import re
    import xml.etree.ElementTree as ET
    res = _read_json(REPORTS_DIR / "test_results.json")
    out = {"available": res is not None}
    if res:
        tail = "\n".join(res.get("pytest_stdout_tail", []))
        counts = {}
        for key in ("passed", "failed", "skipped", "error", "errors"):
            mm = re.findall(r"(\d+) " + key, tail)
            if mm:
                counts[key] = int(mm[-1])
        out.update({"generated_at": res.get("generated_at"), "run_dir": res.get("run_dir"),
                    "returncode": res.get("pytest_returncode"), "counts": counts})
    junit = REPORTS_DIR / "junit.xml"
    if junit.exists():
        try:
            root = ET.parse(junit).getroot()
            cases = []
            for tc in root.iter("testcase"):
                status, msg = "passed", ""
                for ch in tc:
                    if ch.tag in ("failure", "error"):
                        status, msg = "failed", (ch.get("message") or "")[:300]
                    elif ch.tag == "skipped":
                        status, msg = "skipped", (ch.get("message") or "")[:200]
                cases.append({"name": f"{tc.get('classname','').split('.')[-1]}::{tc.get('name')}", "status": status, "message": msg})
            out["cases"] = cases
            out["junit_mtime"] = junit.stat().st_mtime
        except Exception:
            pass
    return out


@app.get("/api/aggregates")
async def api_aggregates():
    return _read_json(REPORTS_DIR / "aggregate_scores.json") or {"available": False}


@app.get("/api/experiments")
async def api_experiments():
    """Shared-protocol experiment results (reports/protocol_*.json): seed summaries per model family."""
    out = {}
    keys = ["pooled_nse", "pooled_kge_abs", "per_well_median_nse", "agg_district_min1", "agg_basin_min1", "agg_mascon_min1", "agg_state_min1", "rmse"]
    for f in sorted(REPORTS_DIR.glob("protocol_*.json")):
        j = _read_json(f)
        if not j:
            continue
        fam = {n: {k: v.get(k) for k in keys} | {"n_seeds": v.get("n_seeds")} for n, v in j.get("seed_summary", {}).items()}
        ens = {n: {k: sc.get(k) for k in keys} for n, sc in j.get("scores", {}).items() if n.endswith("_ens") or n.endswith("_stored")}
        boot = next((v for k, v in j.items() if k.startswith("bootstrap_vs_")), {})
        out[f.stem] = {"families": fam, "ensembles": ens, "bootstrap_vs_baseline": boot,
                       "baseline": next((k.replace("bootstrap_vs_", "") for k in j if k.startswith("bootstrap_vs_")), None)}
    return out


@app.get("/api/multiseed")
async def api_multiseed():
    return _read_json(REPORTS_DIR / "r6_multiseed.json") or {"available": False}


@app.get("/api/run/{run_id}/losses")
async def api_run_losses(run_id: str):
    if "/" in run_id or ".." in run_id:
        return []
    return _read_json(RUNS_DIR / run_id / "losses.json") or []


# Inline HTML dashboard (used if static/index.html doesn't exist)
INLINE_DASHBOARD_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>GW-PINN Training Dashboard</title>
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body { background: #0a0a0f; color: #e0e0e0; font-family: 'Segoe UI', system-ui, sans-serif; min-height: 100vh; padding: 24px; }
  h1 { font-size: 1.6rem; font-weight: 700; color: #4fc3f7; margin-bottom: 4px; }
  .subtitle { color: #888; font-size: 0.85rem; margin-bottom: 32px; }
  .card { background: #13131e; border: 1px solid #1e1e30; border-radius: 12px; padding: 24px; margin-bottom: 20px; }
  .card h2 { font-size: 0.75rem; text-transform: uppercase; letter-spacing: 2px; color: #666; margin-bottom: 16px; }
  .run-name { font-size: 1.3rem; font-weight: 600; color: #fff; margin-bottom: 8px; }
  .run-id { font-size: 0.75rem; color: #555; font-family: monospace; margin-bottom: 20px; }
  .progress-bar-wrap { background: #1a1a2e; border-radius: 8px; height: 24px; overflow: hidden; margin-bottom: 12px; }
  .progress-bar { height: 100%; background: linear-gradient(90deg, #0d47a1, #4fc3f7); border-radius: 8px; transition: width 0.5s ease; display: flex; align-items: center; justify-content: flex-end; padding-right: 8px; font-size: 0.75rem; font-weight: 700; color: #fff; min-width: 32px; }
  .stats { display: grid; grid-template-columns: repeat(3, 1fr); gap: 16px; margin-top: 16px; }
  .stat { text-align: center; }
  .stat-val { font-size: 1.8rem; font-weight: 700; color: #4fc3f7; }
  .stat-label { font-size: 0.7rem; text-transform: uppercase; color: #666; margin-top: 4px; }
  .status-dot { display: inline-block; width: 8px; height: 8px; border-radius: 50%; background: #4caf50; margin-right: 8px; animation: pulse 1.5s infinite; }
  @keyframes pulse { 0%,100%{opacity:1}50%{opacity:0.4} }
  #chart { width: 100%; height: 220px; }
  .idle-msg { text-align: center; color: #555; padding: 40px 0; font-size: 1rem; }
  .loss-row { display: flex; gap: 16px; margin-top: 12px; flex-wrap: wrap; }
  .loss-chip { background: #1a1a2e; border-radius: 6px; padding: 4px 10px; font-size: 0.75rem; }
  .loss-chip span { font-weight: 600; color: #4fc3f7; }
  #last-update { font-size: 0.7rem; color: #444; margin-top: 8px; }
</style>
</head>
<body>
<h1>🌊 GW-PINN Training Dashboard</h1>
<p class="subtitle">Karnataka Groundwater · Physics-Informed Neural Network</p>

<div class="card" id="run-card">
  <h2><span class="status-dot" id="dot"></span>Active Training Run</h2>
  <div id="run-content" class="idle-msg">Connecting to training monitor...</div>
</div>

<div class="card" id="chart-card" style="display:none">
  <h2>Live Loss Curves</h2>
  <canvas id="chart"></canvas>
</div>

<script>
const ws = new WebSocket(`ws://${location.host}/ws`);
let chartCtx = null;
let chartObj = null;
let lossData = { iters:[], total:[], wells:[], grace:[], pde:[] };

ws.onmessage = (e) => {
  const d = JSON.parse(e.data);
  if (d.type === 'idle') {
    document.getElementById('run-content').innerHTML = '<div class="idle-msg">⏳ No active training run. Start a training script to see progress.</div>';
    document.getElementById('chart-card').style.display = 'none';
    document.getElementById('dot').style.background = '#888';
    return;
  }
  if (d.type === 'error') {
    document.getElementById('run-content').innerHTML = `<div class="idle-msg" style="color:#f44">Error: ${d.message}</div>`;
    return;
  }
  if (d.type === 'progress') {
    document.getElementById('dot').style.background = '#4caf50';
    document.getElementById('chart-card').style.display = 'block';

    const pct = d.pct;
    document.getElementById('run-content').innerHTML = `
      <div class="run-name">${d.config_name || d.run_id}</div>
      <div class="run-id">${d.run_id}</div>
      <div class="progress-bar-wrap">
        <div class="progress-bar" style="width:${pct}%">${pct}%</div>
      </div>
      <div class="stats">
        <div class="stat"><div class="stat-val">${pct}%</div><div class="stat-label">Complete</div></div>
        <div class="stat"><div class="stat-val">${d.current_iter.toLocaleString()}</div><div class="stat-label">Iterations</div></div>
        <div class="stat"><div class="stat-val">${d.eta_human}</div><div class="stat-label">Est. Remaining</div></div>
      </div>
      ${renderLossChips(d.loss_history)}
      <div id="last-update">Last update: ${new Date().toLocaleTimeString()}</div>
    `;
    updateChart(d.loss_history);
  }
};

function renderLossChips(hist) {
  if (!hist || !hist.length) return '';
  const last = hist[hist.length - 1];
  return `<div class="loss-row">
    <div class="loss-chip">Total <span>${(last.total||0).toFixed(5)}</span></div>
    <div class="loss-chip">Wells <span>${(last.wells||0).toFixed(5)}</span></div>
    <div class="loss-chip">GRACE <span>${(last.grace||0).toFixed(5)}</span></div>
    <div class="loss-chip">PDE <span>${(last.pde||0).toFixed(5)}</span></div>
  </div>`;
}

function updateChart(hist) {
  if (!hist || !hist.length) return;
  const canvas = document.getElementById('chart');

  if (!window._chart) {
    // Simple canvas chart
    window._chart = true;
  }

  const ctx = canvas.getContext('2d');
  const W = canvas.offsetWidth; canvas.width = W; canvas.height = 220;
  ctx.clearRect(0, 0, W, 220);

  const maxLoss = Math.max(...hist.map(h => h.total || 0)) || 1;
  const minLoss = Math.min(...hist.map(h => h.total || 0).filter(v => v > 0)) || 0;
  const range = maxLoss - minLoss || 1;
  const pad = { l: 60, r: 20, t: 20, b: 40 };
  const cW = W - pad.l - pad.r;
  const cH = 220 - pad.t - pad.b;

  // Grid
  ctx.strokeStyle = '#1e1e30'; ctx.lineWidth = 1;
  for (let i = 0; i <= 4; i++) {
    const y = pad.t + (cH / 4) * i;
    ctx.beginPath(); ctx.moveTo(pad.l, y); ctx.lineTo(W - pad.r, y); ctx.stroke();
    ctx.fillStyle = '#555'; ctx.font = '10px monospace'; ctx.textAlign = 'right';
    ctx.fillText((maxLoss - (range/4)*i).toExponential(2), pad.l - 4, y + 4);
  }

  // Lines
  const drawLine = (key, color) => {
    ctx.strokeStyle = color; ctx.lineWidth = 2; ctx.beginPath();
    hist.forEach((h, i) => {
      const x = pad.l + (i / (hist.length - 1 || 1)) * cW;
      const val = h[key] || 0;
      const y = pad.t + cH - ((val - minLoss) / range) * cH;
      i === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y);
    });
    ctx.stroke();
  };

  drawLine('total', '#4fc3f7');
  drawLine('wells', '#81c784');
  drawLine('grace', '#ffb74d');
  drawLine('pde',   '#e57373');

  // Legend
  const legend = [['Total','#4fc3f7'],['Wells','#81c784'],['GRACE','#ffb74d'],['PDE','#e57373']];
  legend.forEach(([label, color], i) => {
    ctx.fillStyle = color;
    ctx.fillRect(pad.l + i * 80, 220 - 14, 12, 12);
    ctx.fillStyle = '#aaa'; ctx.font = '11px sans-serif'; ctx.textAlign = 'left';
    ctx.fillText(label, pad.l + i * 80 + 16, 220 - 4);
  });
}

ws.onerror = () => {
  document.getElementById('run-content').innerHTML = '<div class="idle-msg" style="color:#f44">WebSocket error. Is the dashboard server running?</div>';
};
</script>
</body>
</html>"""

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
