# Karnataka Groundwater Intelligence — Dashboard

An interactive analytical application built on the project's real groundwater
artifacts. It is **not** a mock: every number, series, map point and model score
is served by a FastAPI backend reading the project's parquet/CSV/JSON outputs.

```
dashboard/
├── backend/
│   ├── app.py                # FastAPI app + all /api endpoints; serves the built SPA
│   ├── prep_geo.py           # boundary + aquifer geojson, district centroids
│   ├── prep_data.py          # station → aquifer-name lookup
│   ├── prep_rain.py          # daily gauge rainfall → district-day parquet
│   └── static/               # precomputed geodata + district-daily rainfall
└── frontend/
    ├── src/
    │   ├── App.tsx           # shell + 8-section navigation
    │   ├── sections/         # Guide, Overview, Map3D, Temporal, Hydro, Rainfall, Models, Forecast, Risk
    │   ├── components/       # KarnatakaMap (MapLibre), Scene3D (R3F), EChart, UI kit
    │   └── lib/              # api client, colour scales, chart theme, formatters
    └── dist/                 # production build (served by the backend at /)
```

## Run

The backend serves both the API and the production build.

```bash
# from the project root
/opt/homebrew/Caskroom/miniforge/base/bin/python3.13 -m uvicorn \
  dashboard.backend.app:app --host 127.0.0.1 --port 8010
```

Open <http://127.0.0.1:8010/>.

### Frontend development (hot reload)

```bash
# terminal 1 — API
/opt/homebrew/Caskroom/miniforge/base/bin/python3.13 -m uvicorn \
  dashboard.backend.app:app --port 8010

# terminal 2 — Vite dev server (proxies /api → 127.0.0.1:8010)
cd dashboard/frontend
npm run dev            # http://127.0.0.1:5173
```

### Rebuild the production bundle

```bash
cd dashboard/frontend
npm install            # first time
npm run build          # tsc -b && vite build  → dist/
```

### Regenerate static assets (only when source data changes)

```bash
/opt/homebrew/Caskroom/miniforge/base/bin/python3.13 dashboard/backend/prep_geo.py
/opt/homebrew/Caskroom/miniforge/base/bin/python3.13 dashboard/backend/prep_data.py
/opt/homebrew/Caskroom/miniforge/base/bin/python3.13 dashboard/backend/prep_rain.py
```

## Sections

| Section | What it does |
|---|---|
| **Guide** | Landing page. Explains every section in plain language: what it shows, what to try, and what to watch out for. Also holds the glossary, reading rules and control map. |
| **Overview** | Statewide KPIs, depth distribution, anomaly-vs-rainfall, auto-generated insights, data-coverage audit. |
| **Spatial** | MapLibre map of 1,542 wells with a quarterly time slider, colour-by depth/anomaly/trend/aquifer, aquifer overlay, and an optional React-Three-Fiber 3D depth field. Click a well for its history. |
| **Temporal** | District time series, year-over-year quarter comparison, seasonal profile, and the real daily gauge-rainfall series (2013–2022). |
| **Hydrogeology** | Depth and trend by major principal aquifer and geological age; aquifer × district coverage heatmap. |
| **Rainfall** | Lagged correlation curves (rainfall / soil moisture vs anomaly) and per-district peak-lag table. |
| **Models** | Curated leaderboard split strictly into Track A / B / C, per-well NSE and residual distributions, feature ablation, and paired-bootstrap significance. |
| **Forecast** | Track C skill-vs-lead curves against persistence/climatology, with explicit gauged-task caveats. |
| **Risk** | Project-defined composite risk (decline + depth + monitoring gap), bubble chart and ranked table. |

## API

All endpoints return JSON (except `/api/geo/*` and `/`).

```
GET /api/health
GET /api/overview
GET /api/stations
GET /api/station/{station_id}
GET /api/station_grid          # per-station aligned quarter series (map/3D slider)
GET /api/districts
GET /api/district/{name}
GET /api/hydrogeology
GET /api/rainfall/lag?group=district|aquifer&name=...
GET /api/models
GET /api/predictions
GET /api/forecast
GET /api/risk
GET /api/insights
GET /api/geo/{karnataka|aquifer}
```

## Data provenance

| Layer | Source |
|---|---|
| Groundwater observations | `backend/data/processed/wells/wells_monthly.csv` (CGWB quarterly panel) |
| Station metadata | `backend/data/processed/wells/stations.csv` |
| Engineered features | `reports/research/features.parquet` (39,052 × 59) |
| Test predictions | `reports/research/final_test_predictions.csv` |
| Model metrics | `reports/research/*.json` |
| Boundary | `backend/data/raw/boundaries/karnataka.geojson` |
| Aquifers | `data_external/nwic/aquifer_shp/` → simplified GeoJSON |
| Daily rainfall | `data_external/nwic/ka_rain_*.csv` → district-day totals |

Nothing in `backend/data/` is modified by the dashboard.

## Honest scope (read this)

- **Groundwater is quarterly** (Jan / May / Aug / Nov), not monthly or daily.
  The app never interpolates groundwater to daily; daily rainfall is shown as a
  separate series.
- **Target** is `dh_m`, the anomaly versus each well's own 2013–2019 baseline.
- **Splits are spatial**: 251 wells are held out as whole blocks and never seen
  in training. The map shows train/val/test membership.
- **Tracks are never mixed**:
  - A — fully ungauged (no observation of the target well),
  - B — semi-gauged (same-month monitored neighbours),
  - C — forecasting (the target's own history is required; gauged).
- **Risk score is project-defined** (`0.5·decline + 0.3·depth + 0.2·monitoring-gap`,
  z-scored). It is not an official government classification.
- Rainfall–groundwater figures are **correlations**, not causal claims.
- Validation is systematically easier than test; the app reports test-split
  numbers, not validation.

## Implementation notes

- The chart wrapper calls ECharts directly and forces a synchronous paint
  (`getZr().refreshImmediately()`), so charts render correctly in background
  tabs, print and screenshots, independent of the animation loop.
- Bundle is code-split (react / echarts / three / maplibre); MapLibre basemap
  tiles come from CARTO and require network access.
- The backend loads the feature frame once at import (~2 s) and keeps it in
  memory; all endpoints respond in milliseconds.
