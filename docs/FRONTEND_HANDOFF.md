# Frontend handoff (backend → frontend)

**Date:** 2026-11-30 · **Contract:** [`api/API_CONTRACT.md`](api/API_CONTRACT.md) **v0.1.3** · **Frontend plan:** [`../frontend/IMPLEMENTATION_PLAN.md`](../frontend/IMPLEMENTATION_PLAN.md)

Everything the dashboard needs is defined by the contract and its examples. Every endpoint is implemented. Most serve real Karnataka data today. The rest return a clean `not_available` error until their results exist.

## 1. What to build against

| Folder | Use it for |
|---|---|
| `docs/api/examples/*.json` | Hand-written **contract reference**, small (3×3 grids). Use these for MSW mocks and TypeScript types (frontend plan step 0.3, 0.5). |
| `docs/api/examples/live/*.json` | **Real responses** from the backend today (Karnataka, 1,542 wells, 91×139 grids). Use them to check map orientation, performance, null handling and the look of real data. `_index.json` lists the URL for each file. |

Start mock-first (`VITE_USE_MOCKS=true`) as planned. Live data is optional until integration.

## 2. Endpoint status

| Endpoint | Status | Notes |
|---|---|---|
| `/health`, `/meta` | ✅ live | `meta.models` lists what actually exists. Never hard-code model ids |
| `/wells` | ✅ live | 1,542 CGWB wells, `split` train/val/test. **`well_id` contains `\|`, so URL-encode it** |
| `/wells/{id}/timeseries` | ✅ live | Observed head anomaly 2013-01…2022-04 (quarterly). Test-split wells also carry predictions from lstm, xgboost_sim, climatology_regional, pinn_inverse. `uncertainty` is always `null` for now |
| `/mascons?date=` | ✅ live | ~300 km GRACE footprints, `gws_obs`, `tws_obs`, `sigma`. `gws_pred` is `null` |
| `/grid/{variable}?date=&model=` | ✅ partly | `gws_anomaly`, `ggdi` from `grace_obs` (2002-04…2025-12). `head_anomaly`, `gws_anomaly`, `pumping`, `specific_yield` from `pinn_inverse` (2013-01…2022-04). `mass_balance_error`: `not_available` |
| `/forecast?issue_date=&lead=&variable=` | ✅ live | `gws_anomaly` or `ggdi`, with a 90% interval and P(GGDI < −1). Model `damped_persistence`. Latest issue date in `meta.forecast.latest_issue_date` (2025-12) |
| `/drought/alerts?issue_date=` | ✅ live | 6 regions = GRACE mascons. `region_id` `M<n>` matches `mascon_id` in `/mascons` (use it for geometry/zoom) |
| `/metrics?split=test` | ✅ live | Rows have a `task`. **Only compare rows with the same task** (see contract) |
| `/benchmarks` | ✅ live | R0, R2, R4, R6 (R1, R3, R5 not run yet) |
| `/runs`, `/runs/{id}/losses` | ✅ live | Real loss curves (Adam/L-BFGS stages for R0, per-term for PINN runs) |

## 3. Things that will bite you

1. **Grid orientation**: `values` is row-major, first row = **north**. Cell centre: `lon = bbox[0] + (i+0.5)·dx`, `lat = bbox[3] − (j+0.5)·dy`. Cells outside Karnataka are `null` (transparent).
2. **`grace_obs` and `damped_persistence` grids are blocky on purpose.** GRACE has one number per ~300 km mascon, so the value is constant inside each mascon. Draw it as blocks. Smoothing it would invent detail the data doesn't have. Coastal mascons are `null` because their signal is ocean-dominated.
3. **`not_available` is normal.** HTTP 404 + `{"error":{"code":"not_available"}}` means "not produced yet / no data that month", not "broken". Show an empty state (frontend plan 6.3). GRACE has gaps (e.g. 2017-07…2018-05 between missions).
4. **Different date ranges per layer.** Wells 2013-01…2022-04, ΔGWS/GGDI 2002-04…2025-12, GRACE TWS to 2026-09, PINN grids 2013-01…2022-04. The time slider should use `meta.datasets` for the active layer, not only `meta.time_range`.
5. **Metrics are per task.** `forecast_gauged` (next-step at known wells), `simulation_ungauged` (unseen test wells: this is where the PINN competes), `forecast_ggdi` (drought forecast). Mixing them in one ranked table would be misleading.
6. **Negative NSE is real, not a bug.** Several models score below 0 (worse than the mean). Show it honestly (frontend plan 3.5: "negative skill clearly visible").

## 4. Running the real backend locally (optional, for integration)

Data and results are gitignored. Ask the backend owner for `api_bundle.zip` (~15 MB, made by `python scripts/pack_api_bundle.py`). Then:

```bash
cd backend
python -m venv .venv && .venv\Scripts\activate      # macOS/Linux: source .venv/bin/activate
pip install -e ".[dev]"                             # CPU-only torch is fine for serving
# extract api_bundle.zip here (it contains data/, results/, runs/)
uvicorn aquifer_pinn.api.main:app --port 8000      # docs at http://localhost:8000/docs
```

Then set `VITE_USE_MOCKS=false` in `frontend/.env.local`. CORS allows `http://localhost:5173` (`API_CORS_ORIGINS` to change).

## 5. Current results (so the UI copy is accurate)

| Result | Value | Honest reading |
|---|---|---|
| Regional PINN (`pinn_inverse`, v3), GRACE fit | NSE **0.95**, RMSE/σ **0.43** | Fits the satellite signal within its error bars |
| PINN inferred pumping / recharge coefficient | median **93 mm/yr** / **0.05** | **Not a result yet.** The synthetic-twin test (30 Nov) showed this configuration returns its prior values instead of recovering known pumping. Label the `pumping` layer "experimental" |
| PINN on unseen test wells (`simulation_ungauged`) | pooled NSE **−0.02**, median well NSE −0.18 | **Not yet better than the LSTM baseline (0.19)**. Research in progress |
| Best ungauged baseline (LSTM) | median well NSE 0.19 | |
| Drought forecast (`damped_persistence`) | skill vs persistence +0.11 / +0.18 / +0.20 at lead 1/2/3, 90% coverage 0.90 at lead 1 | Reference forecast; a learned model has to beat this |
| GGDI (R6) | mean −1.19 over 2016–2019 | The 2016–19 Karnataka drought stands out clearly; recovery in 2021–22 |

Suggested UI framing: the PINN is a *regional* storage field that matches GRACE; its `pumping` and `specific_yield` layers are experimental until the redesigned model passes the synthetic-twin test. At individual wells it doesn't yet beat data-driven baselines. Present it that way, not as "the best model".

PINN `specific_yield` currently sits at its prior upper bound (0.05) almost everywhere, so that layer will look nearly uniform. That's expected for now.

## 6. Process

- Contract changes: `contract/*` branch touching only `docs/api/`, version bump, both approve (see the contract header). If something in the live data doesn't match the contract, open an issue. Don't patch around it.
- The backend keeps all 0.1.x shapes working; new fields are additive only.
- Refresh `examples/live/` after new results: `python scripts/snapshot_api.py` (backend owner).
