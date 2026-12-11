# Physics-Informed Neural Networks for Regional Aquifer & Drought Forecasting

A physics-informed machine learning and analytics platform for **Karnataka groundwater**. It joins CGWB borehole water levels (1,542 stations, 2013–2022), GRACE/GRACE-FO satellite gravimetry (6 valid mascons), DEM terrain, NASA POWER / CHIRPS meteorology and NWIC telemetry with:

- **2D Boussinesq PINNs** (R6 PirateNet-PINN),
- **gradient-boosted ensembles** (HistGBDT, CatBoost),
- a **validation framework** of pytest suites (A–L plus leakage and physics audits),
- an **interactive web dashboard** (React + MapLibre + FastAPI).

---

## 1. What you get

| Part | What it does | Where it runs |
|---|---|---|
| Dashboard UI | 8 analytical pages: Guide, Overview, Spatial, Temporal, Hydrogeology, Rainfall, Models, Forecast, Risk | `http://127.0.0.1:8010/` |
| Dashboard API | 17 JSON endpoints over the real project data | `http://127.0.0.1:8010/api/*` |
| Validation suite | 66 tests: data leakage, physics, benchmarks, R6 gate, protocol | `pytest tests` |
| Static reports | HTML analysis pages built from the data | `frontend/index.html` |
| Models | R6 PINN and Track A/B/C research pipelines | `src/` |

---

## 2. Requirements

Install these before you start:

| Software | Version | Why | Download |
|---|---|---|---|
| Python | 3.11 or newer | API, tests, models | <https://www.python.org/downloads/> |
| Node.js | 18 or newer (comes with npm) | build the dashboard frontend | <https://nodejs.org/> |
| Git | any | get the code | <https://git-scm.com/> |

Also needed:

- About **3 GB free disk space**. PyTorch is a large download.
- Internet access on the first run, to install packages and to load map tiles.
- macOS, Linux or Windows 10/11.

> **Python note:** the scripts pick a working Python for you. On macOS, `/opt/homebrew/Caskroom/miniforge/base/bin/python3.13` is used when it exists. The system Python 3.9 does **not** work, because it has no `pyarrow`.

---

## 3. Quick start

### macOS / Linux

```bash
cd "/path/to/AA EL"
chmod +x run_all.sh        # first time only
./run_all.sh
```

### Windows

Open the project folder and double-click **`run_all.bat`**.

Or use PowerShell:

```powershell
cd "C:\path\to\AA EL"
powershell -ExecutionPolicy Bypass -File .\run_all.ps1
```

Then open <http://127.0.0.1:8010/>.

### What `run_all` does

| Step | Action |
|---|---|
| 0 | Finds a Python. If packages are missing, creates `.venv` and runs `pip install -r requirements.txt`. |
| 1 | Runs `npm install` if `dashboard/frontend/node_modules` is missing, then `npm run build`. |
| 2 | Starts the FastAPI server on `127.0.0.1:8010`. Reuses a healthy server if the port is already in use. |
| 3 | Calls **every** API endpoint and prints PASS/FAIL for each. |
| 4 | Runs `pytest tests --latest --fast`. |
| 5 | Rebuilds `frontend/index.html`. |

The first run is slow, because it downloads PyTorch. Later runs take less than a minute.

The API keeps running after the script ends. Stop it like this:

```bash
# macOS / Linux
kill $(lsof -ti tcp:8010)
```

```powershell
# Windows PowerShell
Get-NetTCPConnection -LocalPort 8010 -State Listen | ForEach-Object { Stop-Process -Id $_.OwningProcess }
```

### Options

| Setting | macOS / Linux | Windows PowerShell |
|---|---|---|
| Use a specific Python | `PYTHON=/path/to/python ./run_all.sh` | `$env:PYTHON="C:\path\python.exe"` |
| Change the port | `PORT=9000 ./run_all.sh` | `$env:PORT="9000"` |
| Skip the tests | `SKIP_TESTS=1 ./run_all.sh` | `$env:SKIP_TESTS="1"` |

---

## 4. Manual start (step by step)

Use this when you want to run only one part.

### 4.1 Install Python packages

```bash
# macOS / Linux
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

```powershell
# Windows PowerShell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 4.2 Build the dashboard frontend

```bash
cd dashboard/frontend
npm install      # first time only
npm run build
cd ../..
```

Output goes to `dashboard/frontend/dist/`. The API serves it at `/`.

### 4.3 Start the API and the dashboard

```bash
# macOS / Linux (use the Python from step 4.1)
.venv/bin/python -m uvicorn dashboard.backend.app:app --host 127.0.0.1 --port 8010

# Windows
.\.venv\Scripts\python.exe -m uvicorn dashboard.backend.app:app --host 127.0.0.1 --port 8010
```

Open <http://127.0.0.1:8010/>. The API docs are at <http://127.0.0.1:8010/docs>.

Development with hot reload:

```bash
# terminal 1 — API
python -m uvicorn dashboard.backend.app:app --port 8010

# terminal 2 — Vite dev server, proxies /api to port 8010
cd dashboard/frontend
npm run dev            # http://127.0.0.1:5173
```

### 4.4 Check every endpoint

```bash
python scripts/check_endpoints.py --base-url http://127.0.0.1:8010
```

The script exits with code 1 if an endpoint fails.

---

## 5. API endpoints

All endpoints are read-only and return JSON. Geo endpoints return GeoJSON.

| Endpoint | Returns |
|---|---|
| `GET /` | The built dashboard (SPA) |
| `GET /api/health` | Server status, row and station counts |
| `GET /api/overview` | Statewide KPIs, depth histogram, yearly anomaly and rain |
| `GET /api/stations` | All 1,542 wells with metadata and trend |
| `GET /api/station/{id}` | One well: monthly series, rain, soil moisture, GRACE |
| `GET /api/station_grid` | Per-well aligned quarter series (map slider, 3D view) |
| `GET /api/districts` | District aggregates and trends |
| `GET /api/district/{name}` | One district: monthly series and daily rain |
| `GET /api/hydrogeology` | Depth and trend by aquifer and geological age |
| `GET /api/rainfall/lag` | Lagged rainfall/soil-moisture correlation |
| `GET /api/models` | Track A/B/C leaderboard, ablation, significance |
| `GET /api/predictions` | Per-well test predictions and per-station errors |
| `GET /api/forecast` | Track C skill against lead time |
| `GET /api/risk` | Project-defined district risk ranking |
| `GET /api/insights` | Auto-generated findings |
| `GET /api/geo/karnataka` | State boundary GeoJSON |
| `GET /api/geo/aquifer` | Aquifer polygons GeoJSON |

A second, older contract API lives in `backend/src/aquifer_pinn/api/main.py` (`/api/v1/*`, port 8000). The dashboard does not use it.

---

## 6. Tests

```bash
# fast validation (about 10 seconds)
python -m pytest tests --latest --fast -q

# one suite
python -m pytest tests/test_suite_b_physics.py

# full validation (slow: retraining and multi-seed runs), then refresh reports
python tests/run_full_validation.py --latest
```

`--latest` uses the run pinned in `backend/runs/CURRENT_BEST.txt`.

---

## 7. Train the R6 model

```bash
# PDE + soft GRACE mass balance
python -u src/training/train_r6.py --seed 0 --name r6_final

# PDE-only ablation (GRACE as input only)
python -u src/training/train_r6.py --seed 0 --name r6_abl_pdeonly --ablate no_grace_loss

# multi-seed ensemble and paired bootstrap against LSTM/XGBoost
python src/training/ensemble_eval.py --pattern r6_final
```

Use CPU. It is measured faster than Apple MPS for this model size. A run takes about 10–20 minutes.

Research pipelines (Track A/B/C):

```bash
python src/research/final_eval.py     # writes reports/research/final_eval.json
python frontend/build.py              # rebuild the static HTML report
```

---

## 8. Project layout

```
.
├── run_all.sh, run_all.ps1, run_all.bat   # one-command runners
├── requirements.txt                       # Python packages
├── scripts/check_endpoints.py             # endpoint health check
├── backend/
│   ├── src/aquifer_pinn/   # data, physics, models, training, evaluation, contract API
│   ├── configs/            # one YAML per experiment (R0, R2, R4, PINN v1–v3)
│   ├── scripts/            # download, preprocess, train, export entry points
│   └── data/ processed/raw # local data (gitignored)
├── src/
│   ├── data/               # GroundwaterDataset loader
│   ├── models/             # R6 PirateNet-PINN, R5a DeepONet-PINN
│   ├── physics/            # Boussinesq residual, physics metrics
│   ├── training/           # trainers, metrics, ensembles, protocol evaluation
│   ├── research/           # Track A/B/C tabular pipeline
│   ├── analysis/           # telemetry, network, spatial product studies
│   └── dashboard/          # live training monitor
├── dashboard/
│   ├── backend/app.py      # dashboard API + static SPA hosting
│   └── frontend/           # React 18 + TypeScript + Vite + MapLibre + R3F + ECharts
├── frontend/               # static HTML analysis reports and build scripts
├── tests/                  # pytest Suites A–L, leakage audit, R6 gate
├── reports/                # verified metrics, protocol outputs, figures
├── documents/              # research log and the RVCE report
├── docs/                   # PRD, API contract, knowledge base
└── data_external/          # NWIC, CHIRPS, POWER downloads (gitignored)
```

---

## 9. Results summary

Full details are in [`CurrentBest.md`](CurrentBest.md).

| Benchmark | Reference | Our result |
|---|---|---|
| R0 Burgers, relative L2 | 6.7e-4 (Raissi 2019) | **3.6e-4** |
| R2 1-D mass balance, GMBE | 1.58e-3 (Mamud 2024) | **2.3e-4** (div-free 3.6e-13) |
| R4 Theis inversion, noise-free | < 5 % | **T 0.06 %, S 0.85 %** |
| R6 GGDI drought index | ≤ −0.5 | **−1.19** |

Groundwater anomaly on 251 spatially held-out wells (target `dh_m`):

| Track | Best model | Pooled NSE |
|---|---|---|
| A — fully ungauged | HistGBDT + CatBoost | **0.2302** |
| A — PINN | R6 PirateNet-PINN, PDE-only, 5 seeds | 0.207 ± 0.004 |
| B — semi-gauged (20 km) | HistGBDT + CatBoost + nb20 | **0.2469** |
| C — gauged 1-month forecast | AR3 + GRACE + met | 0.608 |

The data ceiling for the ungauged task is about 0.23. More wells and more features do not raise it. See Parts 10–14 of `CurrentBest.md` for the evidence.

---

## 10. Troubleshooting

| Problem | Cause | Fix |
|---|---|---|
| Browser shows `ERR_CONNECTION_REFUSED` | API not running | Run `./run_all.sh` (macOS/Linux) or `run_all.bat` (Windows). Read the error in the terminal. |
| `Unable to find a usable engine ... pyarrow` | old Python without `pyarrow` | The new scripts handle this. By hand: `python -m pip install pyarrow`. |
| `ModuleNotFoundError: No module named 'pandas'` (or similar) | packages not installed | `python -m pip install -r requirements.txt` |
| `Address already in use` on port 8010 | old server still running | Stop it (see §3) or run with `PORT=9000` / `$env:PORT="9000"`. |
| `permission denied: ./run_all.sh` | file is not executable | `chmod +x run_all.sh` |
| PowerShell says "running scripts is disabled" | execution policy | Use `run_all.bat`, or run `powershell -ExecutionPolicy Bypass -File .\run_all.ps1`. |
| `npm: command not found` | Node.js not installed | Install Node.js 18+ and reopen the terminal. |
| `npm run build` fails with `tsc` errors | frontend edit broke types | Read the message. `npm run build` runs `tsc -b && vite build`. |
| Tests skip some suites | `--fast` mode, or no external data | This is expected. 61 pass, 5 skip. |
| Map tiles do not show | no internet | The basemap comes from CARTO. Charts still work. |
| Install of `torch` is slow | large wheel | Wait. It is a one-time download per environment. |

---

## 11. Data and honesty notes

- Groundwater is **quarterly** (Jan, May, Aug, Nov), not daily. The dashboard never interpolates it to daily.
- The target is `dh_m`: the anomaly against each well's own 2013–2019 mean.
- Splits are **spatial**. 251 test wells are held out as whole blocks and never seen in training.
- Tracks are never mixed: A = fully ungauged, B = semi-gauged, C = forecasting (needs the well's own history).
- The risk score is project-defined, not an official classification.
- Rainfall figures are correlations, not causal claims.

---

## 12. More documentation

- [`CurrentBest.md`](CurrentBest.md) — canonical scores, ceilings, Track A/B/C findings
- [`Handoff.md`](Handoff.md) — verified commands and lessons learned
- [`documents/research_log.md`](documents/research_log.md) — chronological experiment log
- [`documents/Karnataka_Groundwater_PINN_Report.pdf`](documents/Karnataka_Groundwater_PINN_Report.pdf) — full project report
- [`dashboard/README.md`](dashboard/README.md) — dashboard details and data provenance
- [`tests/README.md`](tests/README.md) — test suite descriptions
- [`docs/PRD.md`](docs/PRD.md), [`docs/api/API_CONTRACT.md`](docs/api/API_CONTRACT.md) — product and API contract
