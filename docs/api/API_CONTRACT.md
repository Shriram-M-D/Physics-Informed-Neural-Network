# API Contract

**Contract version:** `0.1.3`
**Base URL:** `{API_BASE_URL}/api/v1` (dev default: `http://localhost:8000/api/v1`)
**Format:** JSON, UTF-8. Dates are ISO-8601. Monthly quantities use `YYYY-MM`.
**Auth:** none (v1, local/demo only).

> **Change process.** This file and `examples/` are the *only* shared surface between `backend/` and `frontend/`. To change them: open a PR from a `contract/<change>` branch that touches only `docs/api/`, bump the version (patch = additive optional field, minor = new endpoint, major = breaking), update the matching example JSON, and get approval from both owners. The backend must keep serving the previous minor version's shape until the frontend has migrated.

---

## Conventions

- Every response that carries data includes `"units"` (SI or `mm` for water-equivalent thickness).
- Model ids: `pinn_forward`, `pinn_inverse`, `pinn_conservative`, `lstm`, `xgboost`, `xgboost_sim`, `modflow`, `persistence`, `climatology`, `climatology_regional`, `damped_persistence`, plus `grace_obs` (GRACE-observed layers, not a model). `/meta` lists the ones actually available; never hard-code the list.
- Not-yet-produced data returns **404** with `error.code = "not_available"`. Show an empty state, not an error page.
- Uncertainty, when present, is `{ "lower": ..., "upper": ..., "level": 0.9 }`. If absent, the field is `null` (never omitted).
- Errors: HTTP 4xx/5xx with body `{ "error": { "code": "string", "message": "string" } }`.
- Missing grid cells: `null` inside `values`.

## Endpoints

### `GET /health`
Liveness check. → `{ "status": "ok", "contract_version": "0.1.3" }`

### `GET /meta`
What the UI can show: region, time range, variables, models, runs. → [`examples/meta.json`](examples/meta.json). Optional `datasets`: `{wells, grace, gws}` each `{start, end}` (YYYY-MM) or `null`. `grid`, `time_range` may be `null`; `models` may be empty before any model is trained.

`models[]` entries carry an optional `task` (see `/metrics`) and `kind` ∈ `pinn` | `baseline` | `observation`. `grid` is the shape of every `/grid` and `/forecast` response (0.05°, Karnataka). `time_range` spans all data; per-layer availability is in `datasets` (wells 2013-01…2022-04, ΔGWS 2002-04…2025-12, GRACE TWS to 2026-09).

### `GET /wells`
GeoJSON `FeatureCollection` of observation wells. → [`examples/wells.json`](examples/wells.json)

Feature `properties`: `well_id`, `name`, `aquifer_type`, `n_obs`, `first_obs`, `last_obs`, `split` (`train` | `val` | `test`), plus optional `district`, `basin`, `ground_elev_m` (m, Copernicus DEM). `aquifer_type` is `null` for now (not in the CGWB export). `well_id` contains `|` characters, so URL-encode it in paths.

### `GET /wells/{well_id}/timeseries?models=pinn_inverse,lstm&start=YYYY-MM&end=YYYY-MM`
Observed and predicted head anomaly for one well. → [`examples/well_timeseries.json`](examples/well_timeseries.json)

### `GET /grid/{variable}?date=YYYY-MM&model={model_id}`
One gridded layer for one month.

`variable` ∈ `head_anomaly` (m) · `gws_anomaly` (mm) · `pumping` (mm/month) · `specific_yield` (–) · `ggdi` (–) · `mass_balance_error` (–).

`model` is optional. Without it the backend uses the first of `pinn_inverse`, `grace_obs` that has this variable for this month, and the response's `model` says which one it used. `grace_obs` provides `gws_anomaly` and `ggdi` for 2002-04…2025-12. Its value is **constant within each ~300 km GRACE mascon** because GRACE carries no finer information, so draw it as blocks, not as a smooth field. Coastal mascons are excluded (`null`). `mass_balance_error` is not produced yet.

→ [`examples/grid.json`](examples/grid.json). `values` is row-major, `ny` rows from **north to south**, `nx` columns from **west to east**. Cell centres are at `lon = bbox[0] + (i+0.5)·dx` and `lat = bbox[3] − (j+0.5)·dy`.

### `GET /mascons?date=YYYY-MM&model={model_id}`
GRACE mascon polygons with observed and predicted ΔGWS and σ. GeoJSON `FeatureCollection`. → [`examples/mascons.json`](examples/mascons.json)

Optional properties: `tws_obs` (total water storage anomaly, mm, before soil-moisture removal) and `n_solutions` (two months of the GRACE record contain two solutions, averaged here). `gws_obs` is `null` until ERA5-Land soil moisture has been processed; `gws_pred` is `null` until a model is trained. Anomalies are relative to the 2013–2019 mean.

### `GET /forecast?issue_date=YYYY-MM&lead={1|2|3}&variable=gws_anomaly`
Forecast grid with an uncertainty grid. Same shape as `/grid`, plus `lower`, `upper`, `exceedance_prob` arrays (any may be `null` before B11 exists). → [`examples/forecast.json`](examples/forecast.json)

`variable` ∈ `gws_anomaly` (mm) · `ggdi` (–). Current model: `damped_persistence`, a reference forecast of GGDI per mascon with a Gaussian 90% interval. Like `grace_obs`, it is constant within each mascon. `issue_date` must be a month with a ΔGWS value, latest = `meta.forecast.latest_issue_date`. Other months return `not_available`.

### `GET /drought/alerts?issue_date=YYYY-MM`
Ranked list of sub-regions with drought-exceedance probability by lead time. → [`examples/drought_alerts.json`](examples/drought_alerts.json)

Sub-regions are currently GRACE mascons. `region_id` = `M<n>`, the same id as `mascon_id` in `/mascons`, so the frontend can take the geometry from there to zoom or highlight. `region_name` lists the main districts. Optional top-level `model`. `level`: `high` if P(lead 1) ≥ 0.5, `medium` if ≥ 0.25, else `low`. Sorted by lead-1 probability, descending.

### `GET /metrics?split=test`
Evaluation metrics per model. The frontend never computes metrics itself. → [`examples/metrics.json`](examples/metrics.json)

Rows carry optional `task`, `run_id`, `nse_pooled`, `n_points`, `n_wells_scored`. **Only compare rows with the same `task`:**
- `forecast_gauged`: next-step head at wells with history (persistence, climatology, xgboost)
- `simulation_ungauged`: head at held-out test wells never seen in training (climatology_regional, xgboost_sim, lstm, pinn_inverse). `nse`/`kge` are per-well medians.
- `forecast_ggdi`: GGDI forecast per mascon (damped_persistence); `skill_vs_persistence` by lead, `crps` and `coverage_90` at lead 1

### `GET /benchmarks`
Replication results R0–R6: our value vs the published reference. → [`examples/benchmarks.json`](examples/benchmarks.json)

### `GET /runs` and `GET /runs/{run_id}/losses`
Training runs and per-term loss curves (P2). `/runs` → [`examples/runs.json`](examples/runs.json); `/runs/{run_id}/losses` → [`examples/run_losses.json`](examples/run_losses.json). Loss files may also carry `stage` (per logged iteration: `adam` | `lbfgs`), `total` and `seconds`.

## Changelog

| Version | Change |
|---|---|
| 0.1.0 | Initial contract |
| 0.1.1 | `/benchmarks`: each entry gains optional `run_id` (string or null) — additive |
| 0.1.3 | Additive: model ids `grace_obs`, `damped_persistence`, `xgboost_sim`, `climatology_regional`; `meta.models[].task`, `kind: observation`; `/grid` default-model rule; `/forecast` `variable=ggdi`; `/drought/alerts` `model` + mascon region ids; `/metrics` `task` and count fields. Real responses in `examples/live/` |
| 0.1.2 | Additive: optional well props `district`, `basin`, `ground_elev_m`; mascon props `tws_obs`, `n_solutions`; `meta.datasets`; `/runs` example; loss-file `stage`/`total`/`seconds` |
