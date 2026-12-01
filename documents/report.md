# Karnataka Groundwater Intelligence — Synopsis

**RV College of Engineering — Experiential Learning — 2025-26**

**Title:** Karnataka Groundwater Intelligence: A Spatial-Temporal Analytical Dashboard on Real Data
**Theme:** Trustworthy AI / Data-Driven Environmental Intelligence
**Team:** Raghottam Girish Nadgoudar (1RV24CS214), Shriram M Dasappanavar (1RV24CS270), Sandesh M Patrot (1RV24CS250)
**Mentor:** Dr. Chethana R Murthy, Associate Professor, Department of CSE, RVCE

---

## 1. Introduction
Groundwater is the backbone of Karnataka's agriculture and rural drinking water, monitored only quarterly at 1,542 wells (Jan/May/Aug/Nov) by CGWB. This project builds an interactive analytical dashboard over the real quarterly panel (39,052 observations, 2013-2022) and a rigorously evaluated ML pipeline predicting groundwater at never-monitored wells. It has two halves: research (reproduce 0.225 baseline, variance decomposition, honest ceilings for Tracks A/B/C) and engineering (React+TS+Vite dashboard over real data/API). Tracks A/B/C are kept strictly separate.

## 2. Problem Definition
### 2.1 Problem Statement
Predict the groundwater anomaly (dh_m) of a never-observed well from static and large-scale features only, with no leakage from test wells. Determine how much better than ~0.225 is achievable and why. Complications: signal is 98.9% temporal; panel is quarterly; validation is easier than test.

### 2.2 Background
Spatial interpolation of levels is uninformative (station-mean NSE 0.011; only 1.1% between-station variance). Shared linear response fits 0.226 in-sample but 0.149-0.164 on test; per-station response 0.765 (overfit). Adding rainfall/geology/harmonics lowers test NSE. Honest Track A ceiling ≈0.226-0.230. The often-quoted 0.46 at 5 km is an unattainable oracle using other test wells; strict train-only coverage is 0%/6%/20%/57% at 2/5/10/20 km.

## 3. Objectives
- Reproduce the 0.225 baseline on the 251-well spatial test split.
- Decompose variance (within- vs between-station).
- Establish Track A ceiling and best model with CIs and ablations.
- Quantify legitimate Track B gains with train-only neighbours.
- Quantify Track C skill at 1/2/3-month leads.
- Build a production dashboard over real data/API.
- Report pooled and per-well NSE, mean±std, CIs, ablations.
- Keep Tracks A/B/C strictly separate.

## 4. Methodology
### 4.1 Data and Split
39,052 quarterly observations, 1,542 wells, 2013-2022, 30 districts, 7 aquifers. Target dh_m = depth − station 2013-2019 baseline. Fixed 251-well spatial test split; no test-well leakage. Validation never used for selection.

### 4.2 Feature Engineering
13 baseline features (GRACE/static). Ablation shows rainfall, geology, harmonics lower test NSE. Station-agnostic models score 0.149-0.166; lat/lon adds +0.05 over shared.

### 4.3 Models
HistGBDT (baseline), CatBoost, LightGBM, ensembles (equal blend, val-weighted). Track B: IDW neighbour features at 2/5/10/20 km (strict + in-region). Track C: AR3 + GRACE + meteorology at 1/2/3-month leads with persistence/climatology baselines.

### 4.4 Evaluation Protocol
Pooled NSE, per-well (median) NSE, RMSE, KGE. Mean±std over seeds/folds, bootstrap CIs, paired significance. Ablation and regularization scans. Variance decomposition and response-transfer diagnostics.

### 4.5 Dashboard and API
FastAPI backend: /health, /overview, /stations, /station/{id}, /station_grid, /districts, /district/{name}, /hydrogeology, /rainfall/lag, /models, /predictions, /forecast, /risk, /insights, /geo/{name}. Static assets: karnataka.geojson, aquifer.geojson (42 polygons), districts.json, station_aquifer.csv, district_daily_rain.parquet (282,206 rows). Frontend: React 18, TS, Vite, MapLibre, R3F, ECharts, Tailwind; code-split; dark/light.

## 5. Results and Discussion
| Track | Model | Pooled NSE | Per-well | RMSE |
|---|---|---|---|---|
| A | HistGBDT baseline | 0.2254 | 0.276 | 2.270 |
| A | Ensemble HistGBDT+CatBoost | 0.2302 | 0.263 | 2.263 |
| B | Semi-gauged ensemble | 0.2469 | 0.279 | 2.238 |
| B | nb20 in-region 20 km | 0.2342 | 0.258 | 2.257 |
| C | AR3+GRACE+met, 1-month | 0.6083 | 0.513 | 1.833 |
| C | AR3+GRACE+met, 2-month | 0.3589 | 0.265 | 2.340 |
| C | AR3+GRACE+met, 3-month | 0.112 | — | — |

Tracks must not be compared directly. Key findings: (i) Track A ceiling ≈0.226-0.230; +0.0049 gain marginal (P=0.93). (ii) Track B significant +0.0222 (P=1.0) in-region. (iii) Strict train-only neighbours coverage-limited (0.162 at 20 km). (iv) Track C skill decays to ~0 by 3 months. (v) Dashboard renders all 8 sections with zero console errors over real data.

## 6. Expected Outcomes
- Reproducible pipeline with canonical artifacts.
- Honest ceilings: Track A ≈0.23, Track B ≈0.247, Track C ≈0.61/0.36/0.11.
- Production dashboard served at http://127.0.0.1:8010/ with Guide page and 8 sections.
- Transparent project-defined risk score with downloadable explanation.
- Documentation: CurrentBest.md (Parts 1-15), dashboard/README.md, documents/explanation.md.

## 7. References
1. CGWB India — quarterly groundwater levels, Karnataka 2013-2022.
2. KSNDMC — daily district rainfall 2001-2025.
3. GRACE/GRACE-FO terrestrial water storage anomalies.
4. Scikit-learn HistGradientBoostingRegressor; CatBoost; LightGBM.
5. FastAPI/Uvicorn; React, TS, Vite, MapLibre GL, Three.js/R3F, ECharts, Tailwind.
6. Project artifacts: reports/research/{baseline_repro, variance_decomp, track_a_advanced, track_b_semigauged, final_eval}.json.
