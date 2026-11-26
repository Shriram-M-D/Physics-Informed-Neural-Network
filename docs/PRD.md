# Product Requirements Document (PRD)

**Product:** AquiferPINN: Physics-Informed Groundwater & Drought Intelligence
**Version:** 1.0 (draft)
**Owner:** Shriram (backend / ML / data / docs)
**Contributors:** Frontend teammate (dashboard)
**Related docs:** [Knowledge Base](knowledge-base/project_overview_and_knowledge_base_document.md) · [Literature Review & Research Gaps](knowledge-base/kb_addendum_literature_review_and_research_gaps.md) · [API Contract](api/API_CONTRACT.md)

---

## 1. Problem

Regional water managers need to know three things, months ahead: how much groundwater is left, where it is being depleted, and where drought is coming. Today they have two kinds of tools, and neither is good enough:

- **Numerical solvers (MODFLOW):** physically sound, but they need dense hydrogeological parameters that do not exist for most Indian aquifers, and they don't use satellite data easily.
- **Pure ML (LSTM, etc.):** easy to fit, but they can produce physically impossible outputs and break down under unseen climate extremes.

Two facts make this harder in South India:

- **Groundwater pumping is largely unmetered.** It is the dominant, climate-sensitive term in the water balance, yet no model observes it.
- **GRACE resolution is coarse.** Satellite gravimetry sees only about 300 km blocks (3° mascons), far coarser than management units such as districts and taluks.

## 2. Solution summary

A physics-informed neural network (PINN) system that:

1. Fuses GRACE/GRACE-FO storage anomalies, ERA5-Land precipitation/ET, soil-moisture products and borehole heads, through a **footprint-aware GRACE observation operator** (KB addendum §6.3).
2. Solves a 2D unconfined-aquifer (Boussinesq) equation coupled to recharge, and **infers the unknown pumping field** and specific yield as an inverse problem (research gap G1).
3. **Measures** mass conservation instead of assuming it (gap G2, replicating and improving on Mamud et al. 2024).
4. Produces 1–3-month forecasts with uncertainty and drought exceedance probabilities (G3, G4).
5. Serves everything through a REST API to a web dashboard.

## 3. Users & use cases

| User | Need | Key screens |
|---|---|---|
| **Water-resource planner** (primary persona) | Where is groundwater falling, how fast, and where will drought hit next season? | Map explorer, drought alerts, forecast view |
| **Researcher / evaluator** (faculty, reviewers) | Is the model right, physically consistent, and better than baselines? | Model comparison, mass-balance diagnostics, benchmark/replication results, training runs |
| **Demo audience** (project expo, viva) | Understand the system in 2 minutes | Landing / story page, guided tour |

## 4. Goals & non-goals

**Goals**
- G-1: Reproduce published reference results (R0–R6 in the KB addendum §4) to validate the pipeline.
- G-2: Estimate groundwater-storage anomaly and pumping for one Karnataka basin or sub-basin, at monthly resolution.
- G-3: Beat persistence and LSTM baselines at held-out wells (NSE/KGE) while reporting mass-balance error.
- G-4: Deliver an interactive dashboard that shows maps, time series, forecasts, uncertainty and diagnostics.

**Non-goals (v1)**
- Real-time or operational deployment, user accounts, multi-tenant hosting.
- All-India coverage. v1 covers one basin; the architecture should not prevent scaling later.
- Mobile-native apps. A responsive web app is enough.
- Water-quality modelling.

## 5. Features & priorities

P0 = must ship · P1 = should ship · P2 = stretch

### 5.1 Backend / ML (owner: Shriram)

| ID | Feature | Priority |
|---|---|---|
| B1 | Data ingestion: GRACE RL06.3 CRI mascons, ERA5-Land, soil moisture (SMAP L4 or fallback), well levels, aquifer/basin boundaries | P0 |
| B2 | Preprocessing: anomaly computation, GWS separation (ΔTWS − ΔSM − ΔSW), QC, gridding (no GRACE downscaling by interpolation) | P0 |
| B3 | Verification suite: Burgers (R0), Tracy analytic Richards (R1), Theis inversion (R4) | P0 |
| B4 | Mass-balance study: replicate Mamud et al. (R2), then conservative / weak-form variants (G2) | P0 |
| B5 | Forward 2D Boussinesq PINN with recharge, data + PDE + BC + IC losses, loss balancing | P0 |
| B6 | Inverse PINN: pumping field P(x,y,t) ≥ 0 and S_y(x,y), with GRACE observation operator (G1) on a synthetic FloPy twin, then real data | P0 |
| B7 | Baselines: persistence, climatology, LSTM (Wunsch et al. harness, R5), XGBoost, MODFLOW/FloPy | P0 |
| B8 | Evaluation module: NSE, KGE, RMSE, skill score, e_loc, e_glob, violation rate | P0 |
| B9 | Drought index: GGDI with surface-water correction (R6) | P1 |
| B10 | Forecasting: forcing-conditioned physics-informed operator, 1–3-month leads (G3) | P1 |
| B11 | Uncertainty: deep ensembles → CRPS, interval coverage, exceedance probabilities (G4) | P1 |
| B12 | REST API (FastAPI) implementing `docs/api/API_CONTRACT.md`; precomputed results served from disk | P0 |
| B13 | Architecture upgrades: PirateNet / SPINN backbones, SOAP optimiser, RAR-D sampling (G6) | P2 |

### 5.2 Frontend (owner: teammate)

| ID | Feature | Priority |
|---|---|---|
| F1 | App shell: layout, navigation, region/date/model selectors held in global state, light/dark theme | P0 |
| F2 | **Map explorer:** gridded layers (head anomaly, GWS anomaly, pumping, GGDI, mass-balance error), well markers, GRACE mascon overlay, legend, time slider | P0 |
| F3 | **Well detail:** observed vs predicted time series per model, uncertainty band, metrics for that well | P0 |
| F4 | **Model comparison:** metrics table and charts (NSE, KGE, RMSE, skill, e_loc, e_glob) across PINN variants and baselines | P0 |
| F5 | **Mass-balance diagnostics:** maps of local error, global balance chart | P1 |
| F6 | **Forecast & drought alerts:** forecast map by lead time, exceedance-probability map, ranked alert list | P1 |
| F7 | **Benchmarks page:** R0–R6 replication results (our value vs published value, pass/fail) | P1 |
| F8 | **Training runs:** loss curves per term (data/PDE/BC/IC) and loss weights over iterations | P2 |
| F9 | **Story / landing page:** project explainer with a guided tour, for the demo | P1 |
| F10 | Data export (CSV/PNG) from charts and maps | P2 |

## 6. Functional requirements (key)

- **FR-1** The API must follow `docs/api/API_CONTRACT.md` exactly. Both sides code against the example JSON in `docs/api/examples/`.
- **FR-2** Every prediction exposed to the UI must state its **units**, **model id**, and **run id**, and include an uncertainty interval whenever B11 exists.
- **FR-3** Gridded data is served as JSON grids in v1 (bbox + shape + flat values). Raster tiles are an optional later optimisation.
- **FR-4** The frontend must run fully on mocks, with no backend, using a single env flag.
- **FR-5** All metrics shown in the UI are computed by the backend evaluation module (B8). The frontend never computes metrics.
- **FR-6** Every reported metric must be reproducible from a tagged config plus a run id.

## 7. Non-functional requirements

| Area | Requirement |
|---|---|
| Performance | API p95 < 500 ms for precomputed endpoints on a laptop. A map layer for one month renders in < 1 s. |
| Reproducibility | Fixed seeds, versioned configs, `environment` lock (uv or pip-tools), run metadata saved with each checkpoint |
| Accessibility | Colour-blind-safe palettes (sequential for magnitudes, diverging for anomalies), keyboard navigation, WCAG AA contrast |
| Portability | Backend runs on CPU for inference; training on a single GPU (local or Colab/Kaggle) |
| Data hygiene | No raw data, credentials, or model weights in git. Earthdata/CDS credentials come from `.env` only |
| Browser | Latest Chrome, Firefox, Edge |

## 8. Success metrics

| Metric | Target (v1) |
|---|---|
| Replications R0–R4 | Each meets its pass criterion (KB addendum §4) |
| Mass balance (G2) | Measured reduction in e_loc and e_glob compared with the replicated Mamud et al. vanilla-PINN baseline |
| Held-out well accuracy | Median NSE ≥ LSTM baseline; forecast skill score > 0 vs persistence at 1-month lead |
| Storage accuracy | Mascon RMSE / σ_GRACE ≈ 1 (at GRACE noise level) |
| Inverse (synthetic twin) | Pumping-field relative L2 error reported, with a noise-degradation curve |
| Physical plausibility | 0% bound violations (pumping ≥ 0, S_y within prior, θ within [θ_r, θ_s]) |
| Dashboard | All P0 screens working against the live API; demo flow < 3 min |

## 9. System architecture

```
 ┌────────────────────────── backend/ (Python) ──────────────────────────┐
 │  data/ ingestion → preprocessing → physics/ + models/ → training/     │
 │                                              │                         │
 │                               evaluation/ (metrics, GGDI)              │
 │                                              │                         │
 │                    results store (NetCDF/Parquet/JSON on disk)         │
 │                                              │                         │
 │                            api/ (FastAPI, read-only)                   │
 └──────────────────────────────────┬────────────────────────────────────┘
                                    │  REST/JSON  (docs/api/API_CONTRACT.md)
 ┌──────────────────────────────────┴────────────────────────────────────┐
 │  frontend/ (React + TS)  — mock layer (MSW) ⇄ live API via env flag   │
 └───────────────────────────────────────────────────────────────────────┘
```

Training is offline and batch. The API **only serves precomputed results**, so it stays fast and simple, and the frontend never waits on a GPU.

## 10. Milestones & integration points

Week numbers are relative to project start. The two plans are designed to be worked in parallel.

| Week | Backend milestone | Frontend milestone | Integration point |
|---|---|---|---|
| 1 | Repo, env, contract v0.1 + example JSON | Scaffold, routing, mocks from examples | **Contract v0.1 frozen** |
| 2–3 | Verification suite R0, R1, R4 | App shell + map explorer on mocks | — |
| 4–5 | Data ingestion + preprocessing (B1, B2) | Well detail + model comparison on mocks | — |
| 6 | API skeleton serving R-results + metadata | Benchmarks page | **First live integration** (`/meta`, `/benchmarks`) |
| 7–8 | R2 replication + G2 variants; baselines | Mass-balance diagnostics | Contract v0.2 if needed |
| 9–11 | Forward + inverse PINN (synthetic → real) | Polish map (time slider, mascons, legends) | **Live maps & wells** |
| 12–13 | Forecast + ensembles + GGDI | Forecast & drought alerts page | **Live forecasts** |
| 14 | Final runs, report | Story page, demo polish, export | **Feature freeze** |
| 15 | Report / paper, viva prep | Bug fixes, deploy static build | Demo |

## 11. Risks & mitigations

| Risk | Impact | Mitigation |
|---|---|---|
| PINN fails to train on real data | High | The verification and replication results (R0–R4, G2) are publishable on their own. Keep the synthetic twin as a fallback case study |
| SMAP / GRACE-FO data continuity (NASA 2026 Senior Review) | Medium | ERA5-Land / ESA-CCI soil moisture fallback; GRAiCE reconstruction for gaps |
| Well data access or quality (state boards) | High | Request early (week 1). India-WRIS / CGWB public data as a fallback |
| Contract churn breaks the frontend | Medium | Versioned contract, PR-only changes, example JSON kept in sync, frontend on mocks |
| GPU limits | Medium | Small basin, SPINN/PirateNet efficiency, Colab/Kaggle, precompute results |
| Two-person bandwidth | Medium | P0/P1/P2 tiers; cut P2 first |

## 12. Open questions

1. Which basin or sub-basin is the case study? (It needs dense wells plus at least one full GRACE mascon.)
2. Which well-level source and access route (state Groundwater Directorate vs CGWB / India-WRIS)?
3. Deployment target for the demo: local only, or a static frontend host plus a small API host?
4. Frontend stack confirmation. The plan assumes React + TypeScript + Vite + MapLibre, and the teammate may change it inside `frontend/`.
