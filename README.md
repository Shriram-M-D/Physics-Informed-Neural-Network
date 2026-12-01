# Physics-Informed Neural Networks for Regional Aquifer & Drought Forecasting

A physics-informed machine learning and spatial-temporal analytics platform for Karnataka groundwater monitoring and forecasting. It combines **CGWB borehole water levels** (1,542 stations, 2013–2022), **GRACE/GRACE-FO satellite gravimetry** (6 valid mascons), **DEM terrain**, **NASA POWER / CHIRPS meteorology**, and **NWIC six-hourly telemetry** (2018–2026) with **2D Boussinesq PINNs**, **gradient-boosted ensembles**, a **13-suite validation framework**, and an **interactive web intelligence dashboard**.

---

## Repository layout

```
.
├── backend/            # Core aquifer_pinn package, configs, data scripts, REST API, and benchmarks (R0/R2/R4/R6)
├── src/
│   ├── data/           # Loaders for CGWB wells, GRACE, DEM, NASA POWER, ERA5-Land, and NWIC telemetry
│   ├── models/         # R5a DeepONet-PINN (deeponet_pinn.py) and R6 PirateNet-PINN (pirate_pinn.py)
│   ├── physics/        # 2D Boussinesq/Darcy PDE residuals and physics-consistency metrics (P1–P8)
│   ├── training/       # R5a/R6 trainers, multi-seed ensemble, forecast assimilation, and shared protocol scorer
│   ├── research/       # Track A/B/C tabular pipeline, variance decomposition, response transfer, final eval
│   ├── analysis/       # NWIC telemetry ceiling, network density, and spatial product experiments
│   └── dashboard/      # Live FastAPI + WebSocket training-progress monitor
├── dashboard/
│   ├── backend/        # FastAPI intelligence API + precomputed GeoJSON/parquet static assets
│   └── frontend/       # React 18 + TypeScript + Vite + MapLibre GL + React Three Fiber + ECharts SPA
├── frontend/           # Static HTML analysis reports (index.html, explore.html) and build/analysis scripts
├── tests/              # Pytest validation suites (leakage audit, Suites A–L, synthetic twins, R6 gate)
├── climate_test/       # CHIRPS & NASA POWER climate + neighbour feature ablation experiments
├── reports/            # Verified JSON/CSV metrics, protocol outputs, telemetry assessment, and figures
├── documents/          # Research log, ceiling analysis, explanation notes, and final RVCE synopsis report
├── docs/               # PRD, versioned API contract, live API examples, and knowledge base
├── CurrentBest.md      # Canonical scoreboard across physics benchmarks and Tracks A/B/C
├── Handoff.md          # Reproducible commands and operational notes
├── ImplementationPlan.md
├── context.md
└── pytest.ini
```

---

## Verified Results Summary

Full details and methodology are documented in [`CurrentBest.md`](CurrentBest.md) and [`documents/Karnataka_Groundwater_PINN_Report.pdf`](documents/Karnataka_Groundwater_PINN_Report.pdf).

### Physics Benchmarks
| Benchmark | Reference | Our Result | Notes |
|---|---|---|---|
| **R0** Burgers 1D (`L2` error) | `6.7 × 10⁻⁴` (Raissi et al. 2019) | **`3.6 × 10⁻⁴`** | `float64` + L-BFGS |
| **R2** 1D Mass Balance (`GMBE`) | `1.58 × 10⁻³` (Mamud et al. 2024) | **`2.3 × 10⁻⁴`** | Div-free variant: `≈ 3.6 × 10⁻¹³` |
| **R4** Theis Inversion (noise-free) | `< 5%` | **`T`: 0.06%, `S`: 0.85%** | Degrades cleanly under 1–10% noise |
| **R6** GGDI Drought Signal (2016–19) | `≤ −0.5` | **`−1.19`** | Skill vs persistence `+0.11 / +0.18 / +0.20` (leads 1/2/3) |

### Groundwater Anomaly (`dh_m`) Modeling — 251 Spatially Held-Out Test Wells

> **Note:** Target `dh_m` is 98.9% within-station temporal variance. Absolute `head_m` scores (e.g. R5a `nse_pooled = 0.930`) reflect static elevation variance rather than temporal skill and are superseded by R6 and Track A/B models on `dh_m`.

| Track | Model | Pooled NSE ↑ | Per-Well Median NSE ↑ | RMSE (m) ↓ |
|---|---|---|---|---|
| **Track A** (fully ungauged) | LSTM baseline | 0.185 | 0.195 | 2.328 |
| **Track A** (fully ungauged) | **R6 PirateNet-PINN (PDE-only, 5 seeds)** | 0.207 ± 0.004 | 0.258 ± 0.015 | 2.297 ± 0.006 |
| **Track A** (fully ungauged) | HistGBDT baseline (5-seed ens.) | 0.225 | 0.276 | 2.270 |
| **Track A** (fully ungauged) | **HistGBDT + CatBoost ensemble** | **0.2302** | 0.263 | **2.2625** |
| **Track B** (semi-gauged, 20 km) | **HistGBDT + CatBoost + in-region nb20** | **0.2469** | **0.279** | **2.2378** |
| **Track C** (gauged 1-mo forecast) | AR3 + GRACE + POWER met (telemetry) | **0.608** | 0.513 | — |

---

## Quick Start

### 1. Interactive Groundwater Intelligence Dashboard (`dashboard/`)

Serves 8 interactive analytical sections (**Overview**, **Spatial 2D/3D**, **Temporal**, **Hydrogeology**, **Rainfall**, **Models**, **Forecast**, **Risk**) backed by `reports/research/features.parquet` and precomputed Karnataka geo-assets. See [`dashboard/README.md`](dashboard/README.md) for full details.

```bash
# 1. Build the React/TypeScript frontend (first time or after UI edits)
cd dashboard/frontend
npm install
npm run build
cd ../..

# 2. Launch the FastAPI backend (serves both /api/* and the built SPA at /)
python -m uvicorn dashboard.backend.app:app --host 127.0.0.1 --port 8010
```

Open `http://127.0.0.1:8010/` in your browser.

### 2. R6 PirateNet-PINN Training & Shared-Protocol Evaluation

Requires processed data under `backend/data/processed/` (gitignored; see [`backend/README.md`](backend/README.md)).

```bash
# Train R6 PirateNet-PINN (PDE + soft GRACE mass balance)
python -u src/training/train_r6.py --seed 0 --name r6_final

# Train R6 PDE-only ablation (GRACE as input only)
python -u src/training/train_r6.py --seed 0 --name r6_abl_pdeonly --ablate no_grace_loss

# Multi-seed ensemble & paired bootstrap against LSTM/XGBoost
python src/training/ensemble_eval.py --pattern r6_final

# Shared-protocol evaluation across members and blends
python src/training/protocol_eval.py --models a,b,c --baseline trees_ens --out reports/protocol_eval.json
```

### 3. Validation & Physics Audit Suite (`tests/`)

See [`tests/README.md`](tests/README.md) for suite descriptions (Suites A–L, leakage audit, synthetic twin, R6 gate).

```bash
# Fast validation against the pinned/latest R6 run
python -m pytest tests --latest --fast

# Full validation (including slow multi-seed & synthetic twin tests) + report/figure regeneration
python tests/run_full_validation.py --latest
```

### 4. Track A/B/C Research & Static Reports

```bash
# Reproduce Track A/B evaluation on reports/research/features.parquet
python src/research/final_eval.py

# Rebuild static HTML analysis report (frontend/index.html)
python frontend/build.py
```

### 5. Core Backend & API Contract

- Backend pipeline and REST API: [`backend/README.md`](backend/README.md)
- Product requirements & API contract: [`docs/PRD.md`](docs/PRD.md) and [`docs/api/API_CONTRACT.md`](docs/api/API_CONTRACT.md)
- Frontend integration plan: [`frontend/README.md`](frontend/README.md)

---

## Key Documentation

- [`CurrentBest.md`](CurrentBest.md) — Canonical scores, ceiling analyses, and Track A/B/C findings
- [`Handoff.md`](Handoff.md) — Exact run commands, environment notes, and critical lessons learned
- [`reports/telemetry/NWIC_DATA_ASSESSMENT.md`](reports/telemetry/NWIC_DATA_ASSESSMENT.md) — Full assessment of NWIC 6-hourly telemetry and coverage limits
- [`documents/research_log.md`](documents/research_log.md) — Chronological experiment log
- [`documents/Karnataka_Groundwater_PINN_Report.pdf`](documents/Karnataka_Groundwater_PINN_Report.pdf) — Full project report
