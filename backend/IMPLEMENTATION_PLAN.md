# Backend Implementation Plan (Data · ML · Evaluation · API)

**Owner:** Shriram · **Branch prefix:** `be/` · **Reference:** [PRD](../docs/PRD.md), [KB addendum](../docs/knowledge-base/kb_addendum_literature_review_and_research_gaps.md), [API contract](../docs/api/API_CONTRACT.md)

## Progress log

| Date | Step(s) | Status |
|---|---|---|
| 2026-11-26 | 0.1 env (Python 3.13.9 venv on D:, PyTorch 2.14.1+cu126, RTX 3050 6 GB) | ✅ |
| 2026-11-26 | 0.2 tests (13 unit tests: autodiff, MLP, samplers, metrics, GRACE mascon grouping, well cleaning/split) | ✅ |
| 2026-11-26 | 0.3 config + run tracking (`config.py`, `runs/<run_id>/`) | ✅ |
| 2026-11-26 | 1.1–1.4 MLP/Fourier, autodiff, LHS + RAR-D, Adam→L-BFGS trainer with loss balancing | ✅ code, R0 in progress |
| 2026-11-26 | 2.1 Karnataka boundary (geoBoundaries, 191,745 km²) | ✅ |
| 2026-11-26 | 2.2 GRACE: JPL RL06.3 CRI v04, 2002-04 → 2026-09, 259 months (35 missing kept missing), 10 mascon groups over padded Karnataka | ✅ |
| 2026-11-26 | 2.3–2.4 ERA5-Land monthly (P, ET, runoff, 4-layer soil water, T2m), 2002–2025 | ✅ code, ⏳ CDS download running |
| 2026-11-26 | 2.5 wells: CGWB export (India Data Portal), 1,542 stations / 30 districts, 2013-01 → 2022-04, quarterly; split 1,034 / 257 / 251 | ✅ |
| 2026-11-26 | DEM (added): Copernicus GLO-90, 0.05° grid + ground elevation for all 1,542 wells → hydraulic head | ✅ |
| 2026-11-26 | 2.6 GWS separation (ΔTWS − ΔSM per mascon; ΔSW not removed, documented) + differentiable `MasconOperator` | ✅ code, ⏳ runs once ERA5 is in |
| 2026-11-26 | 3.1–3.3 FastAPI: `/health`, `/meta`, `/benchmarks`, `/wells`, `/wells/{id}/timeseries`, `/mascons`, `/runs`, `/runs/{id}/losses` on real data; model-dependent endpoints return `not_available`; contract tests | ✅ (contract v0.1.2) |
| — | Design change: common anomaly baseline 2013–2019 (wells start 2013) | ✅ `config.ANOMALY_BASELINE` |
| 2026-11-26 | R0 Burgers: relative L2 **3.57×10⁻⁴** (paper 6.7×10⁻⁴), float64 L-BFGS; float32 stalls at 3.5×10⁻³ | ✅ pass |
| 2026-11-26 | 2.3–2.6 ERA5-Land 2002–2025 processed (mean P ≈ 1,160 mm/yr); ΔGWS per mascon; coastal mascons 0/1/4 excluded (ocean-dominated TWS) | ✅ |
| 2026-11-26 | **Phase 4 / R2 → G2 mass balance**: gap reproduced (PINN GMBE 8–9 orders > FV); optimiser 2–7×; hard BC 65× (hom.) but 3× worse (het.); exact conservation only by construction (div-free flux), at 2% Darcy inconsistency. Write-up: `docs/knowledge-base/results_g2.md` | ✅ pass |
| 2026-11-26 | **Phase 5 baselines** (real wells). Task F forecast: XGBoost-AR pooled NSE 0.41 (skill +0.39 vs persistence). Task S ungauged (251 test wells): LSTM pooled NSE 0.185 / median well NSE 0.195; XGBoost 0.15; regional climatology 0.08 | ✅ (R5 Wunsch replication not yet done) |
| 2026-11-26 | R4 Theis inversion: code + exact-solution tests | ✅ code, ⏳ not run yet (stopped) |
| 2026-11-26 | **Phase 6 regional PINN v1** (`train_aquifer.py`, run 20261126-230604): test pooled NSE **−0.09** (worse than all baselines); GRACE RMSE/σ 2.8; sources collapsed (c_R ≈ 1e-4, pumping ≈ 0.08 mm/yr), S_y at lower bound. Head net overfits training wells during warm-up (val NSE −4.5 at iter 3,000) | ❌ needs redesign, see "Next session" |
| 2026-11-26 | API: `/metrics` (real baselines; includes the failed PINN v1 row), well-timeseries predictions, `/grid` endpoint + `scripts/export_grids.py` (not run) | ✅ |

| 2026-11-30 | GRACE/wells consistency check: mascon-mean well Δh vs GRACE ΔGWS, corr +0.2…+0.85 and implied S_y 0.016–0.042 on the 5 well-dense inland mascons (M5 −0.27) → GRACE term was fine, v1 failure was training dynamics | ✅ |
| 2026-11-30 | **PINN v2** (`pinn_inverse_v2.yaml`: no Fourier, width 64, no warm-up, log-space source priors, GRACE w=1, early stopping): GRACE NSE 0.87 (v1 −0.06), sources no longer collapse; but head net underfits (train pooled NSE 0.07), test pooled NSE −0.04 | ⚠️ |
| 2026-11-30 | **PINN v3** (v2 + width 128, 32 Fourier features σ=0.5), run 20261130-195523: GRACE NSE **0.95**, RMSE/σ 0.43; pumping median 93 mm/yr, c_R 0.051; test pooled NSE **−0.02**, median well NSE −0.18 (LSTM 0.19). S_y at upper bound 0.05. Grids exported (`results/grids/pinn_inverse.nc`) | ⚠️ G1 not met |
| 2026-11-30 | **R6 GGDI** (`evaluation/ggdi.py`, `scripts/export_drought.py`): 6 inland mascons, mean GGDI 2016–19 = −1.19 (Karnataka drought) | ✅ pass |
| 2026-11-30 | GGDI damped-persistence forecast (fit ≤ 2019, scored 2020+): skill vs persistence +0.11/+0.18/+0.20 (lead 1/2/3), CRPS 0.34, 90% coverage 0.90 (lead 1) | ✅ reference forecast |
| 2026-11-30 | API: `/grid` (`grace_obs` + `pinn_inverse`), `/forecast`, `/drought/alerts` live; `meta.models` from results; contract **0.1.3** (additive); `examples/live/` snapshots; `pack_api_bundle.py`; frontend handoff `docs/FRONTEND_HANDOFF.md` | ✅ |
| 2026-11-30 | R4 Theis: first run failed (noise-free T err 80%, S err ~200×). Cause: log-coordinate residual coefficient κ = D·t/r² spans ~13 decades. Residual now normalised by (1+κ) | ✅ fixed |
| 2026-11-30 | **R4 Theis** with normalised residual (Adam 4k + L-BFGS 1k), noise-free: T err **0.06%**, S err **0.85%** (run 20261130-202436_r4_theis). Noise sweep: 1% → T 0.21% / S 1.6%; 5% → T 0.33% / S 5.2%; 10% → T 4.8% / S **45%** (S depends on early-time drawdown, the first signal lost in noise) | ✅ pass |

| 2026-11-30 | **Synthetic twin (6.4)**: `data/twin.py` + `scripts/make_twin.py`: truth = the PINN's own anomaly equation, daily explicit FD on the ERA5 0.1° land grid, real ERA5 forcing; known S_y, c_R (0.08–0.18), pumping (50 mm/yr + hot spots to ~300); sampled at the real wells/months and real GRACE months via the real operator. Water balance check 2.5% (lateral flow). Truth well std 1.8 m (2 m noise ≈ real 2.7 m spread); GRACE std 38 mm vs σ 33 (SNR lower than real) | ✅ |
| 2026-11-30 | **Twin result, v3 PINN, noise-free**: fits wells (val NSE 0.955) but **does not recover sources**: pumping −26% (= prior 70 mm/yr), c_R = prior 0.05 (truth 0.13), S_y corr −0.22, monsoon pumping forced to 0. PDE loss stays 0.59 (data ~0.01). Ablations: no priors → pumping +278%, corr 0.17; no priors + PDE×10 → +52%, c_R corr −0.91, head NSE 0.88. ⇒ The v3 real-data source estimates (93 mm/yr) are prior-driven and must not be reported as results | ❌ G1 method fails as designed |
| 2026-11-30 | **Network-free check** (`scripts/twin_integral_check.py`): per-well least squares on the *integral* water balance between consecutive quarterly readings recovers c_P/S_y and c_R/S_y to **2.1% / 1.4%** (noise-free, 1,509 wells), 21% at 0.5 m noise, 83% at 2 m (unbiased: median ratio ≈ 1.0). ⇒ Sources are identifiable from the existing sampling; the bottleneck is the PINN's pointwise ∂h/∂t residual (smooth head net cannot carry month-to-month ∂h/∂t from monthly forcing). Wells identify only source/S_y; absolute pumping needs GRACE for S_y, at mascon scale | ✅ diagnosis |

| 2026-11-30 | **v4: integral water-balance residual** (`physics/water_balance.py`; S_y Δh over whole months = ∫N dt + lateral at midpoint; unit tests + exact twin-truth check 0.1% of scale). Noise-free twin: PDE loss **0.59 → 0.004**, head NSE 0.98, GRACE rmse/σ 0.01 — physics now consistent. Sources still wrong: pumping +254%, recharge ≈0 | ⚠️ |
| 2026-11-30 | **Why (diagnostics)**: (1) recharge forcing is 83% one space×time mode (monsoon) → a free pumping profile g(t) can imitate it; (2) in anomaly form, −c_P(g/ḡ−1) is positive in the monsoon like recharge: corr(recharge anomaly, pumping shape) = +0.63; only the 29% interannual part of recharge separates them; (3) S_y Δh = ∫N is invariant to scaling S_y, c_R, c_P by λ(x): wells identify only source/S_y, GRACE only mascon means. Oracle true timing: pumping −52%, recharge still ≈0. PDE×10 (residual 0.002): no change (oracle −52%, learned +106%). Recharge collapses to 0.002–0.005 (true 0.13) in every v4 run. Scoring now reports identifiable quantities (`scripts/rescore_twin.py`) | ❌ G1 split not identified |

| 2026-11-30 | **B: network-free identifiability** (`scripts/identifiability_study.py`, results/identifiability_deg{4,8}.json). At 2 m noise a pooled smooth-field regression recovers c_R/S_y to 0.13–0.20 and c_P/S_y to 0.27–0.40 relL2 **even with unknown timing** (timing corr 0.97); per-well fails (1.17/0.83). GRACE-only mascon means: 3–6% noise-free, ~70% with twin GRACE noise (twin SNR ≈1.1 vs real ≈2.8). ⇒ the data carry the split; the PINN was the limit | ✅ |
| 2026-11-30 | **C: PINN fixes.** More Fourier capacity: did not train (inconclusive). Oracle true recharge: PINN still mis-places pumping (corr −0.42) → the PINN bends its own heads between readings. **Observation-anchored well balance** (`ObservedIncrements`, `weights.well_balance`): ×10 noise-free c_P/S_y 0.25 (corr 0.91, = pooled regression), timing 0.90; at 2 m noise pattern corr 0.86, timing 0.91, mascon pumping +6%; but recharge 3–5× low and S_y drifts low, so ratio levels wrong | ⚠️ partial |

### Next session: start here

0. **G1 (decided 30 Nov: B identifiability study + C method fixes).** Write-up: `docs/knowledge-base/results_g1_identifiability.md`. Next: (i) pin S_y via GRACE: restrict the GRACE operator to well-constrained heads, or add a GRACE increment balance like `ObservedIncrements`; (ii) explain the ~25% pumping/S_y floor of the pooled regression (lateral-flow leakage?); (iii) full noise sweep 0/0.5/1/2 m for the best variant; (iv) only then real data. Bar: beat pooled estimator E3 (`scripts/identifiability_study.py`) at 2 m noise on recharge/S_y and pumping/S_y.

1. **PINN vs wells (G1).** v3 fits GRACE but not individual wells. Likely structural: a smooth regional head field can't follow per-well variance (local pumping, perched levels). Options, in order:
   - Score the PINN on what it can represent: mascon- or district-averaged well anomalies, next to per-well scores.
   - Widen `sy_range` (S_y is pinned at 0.05) or let S_y vary with the CGWB aquifer type when available.
   - Hybrid: PINN regional field + per-well residual model (LSTM on residuals), compared with LSTM alone.
   - Gradient-based loss balancing (`Trainer`) instead of fixed weights.
2. R1 (Tracy 3D Richards), R5 (Wunsch et al. replication), surface-water correction for GGDI (Akl et al. 2025).
3. A forecast model that beats `damped_persistence` (Phase 7.2), with ensembles for `uncertainty` in well time series.
4. Re-run `python scripts/snapshot_api.py` after any new results so `docs/api/examples/live/` stays current.

Each step has a **deliverable** and a **done-when** check. Steps marked 🔗 are integration points with the frontend (see PRD §10). Week numbers are targets, not deadlines.

---

## Phase 0: Foundations (Week 1)

| Step | Task | Deliverable | Done when |
|---|---|---|---|
| 0.1 | Create venv, install `pyproject.toml`, confirm `torch` sees the GPU (or Colab/Kaggle fallback) | Working env | `python -c "import torch; print(torch.cuda.is_available())"` runs |
| 0.2 | Add `ruff` + `pytest` and one passing smoke test | `tests/test_smoke.py` | `pytest` is green |
| 0.3 | Config system: YAML per experiment, loaded into a dataclass; run folder `runs/<run_id>/` stores config copy, git hash, seed, metrics | `training/config.py`, `training/run.py` | Two runs with the same config + seed give identical losses |
| 0.4 | 🔗 Freeze **contract v0.1** with the frontend teammate (walk through `docs/api/examples/`) | Contract v0.1.0 | Both people approve |
| 0.5 | Request well-level data from the state Groundwater Directorate / CGWB (India-WRIS) **now**, because it has the longest lead time | Email / request sent | Request logged in PRD open questions |
| 0.6 | Create Earthdata + CDS accounts, put keys in `.env` | Credentials | A test download works |

## Phase 1: Verification suite (Weeks 2–3) · PRD B3

Goal: prove the PINN machinery is correct on problems with known answers, before touching real data.

| Step | Task | Deliverable | Done when |
|---|---|---|---|
| 1.1 | `models/mlp.py`: MLP with optional Fourier-feature embedding, tanh/SiLU/sine activations, Xavier init | Backbone | Unit test for output shape and gradients |
| 1.2 | `physics/autodiff.py`: helpers for ∂u/∂t, ∇u, ∇·(K∇u) via `torch.autograd.grad(create_graph=True)` | Derivative utils | Matches analytic derivatives of sin/polynomial test functions to 1e-6 |
| 1.3 | `training/samplers.py`: uniform, LHS, and **RAR-D** residual-adaptive sampling | Samplers | Visual check plus a test that RAR-D concentrates points where the residual is high |
| 1.4 | `training/loop.py`: Adam → L-BFGS two-stage trainer, loss-term logging, gradient-based loss balancing (Wang et al. 2021 form, KB addendum §6.4) | Trainer | Loss curves saved to `runs/<id>/losses.json` |
| 1.5 | **R0** Burgers forward problem | `configs/r0_burgers.yaml` | Relative L2 ≤ 1e-3 (published ≈ 6.7e-4) |
| 1.6 | **R1** Tracy (2006) 3D transient Richards analytic solution (use `gwassess` for the reference) | `physics/richards.py`, `configs/r1_tracy.yaml` | Relative L2 < 1e-2 |
| 1.7 | **R4** Theis pumping-test inversion: learn T and S from synthetic drawdown | `configs/r4_theis.yaml` | < 5% error noise-free; plot of error vs noise level (1%, 5%, 10%) |
| 1.8 | Export R0/R1/R4 to `results/benchmarks.json` in contract shape | Results file | Validates against `docs/api/examples/benchmarks.json` keys |

## Phase 2: Data pipeline (Weeks 4–5) · PRD B1, B2

| Step | Task | Deliverable | Done when |
|---|---|---|---|
| 2.1 | Pick the **study basin** (dense wells, ≥ 1 full 3° mascon) and store its boundary GeoJSON | `data/boundaries/` | Boundary + bbox recorded in a config |
| 2.2 | `data/grace.py`: download JPL RL06.3Mv04 **CRI** mascons (`earthaccess`), subset, keep mascon ids + σ, compute anomalies against the baseline period | GRACE loader | Basin TWS time series plotted; no interpolation below mascon scale |
| 2.3 | `data/era5.py`: ERA5-Land P, ET, (runoff) via `cdsapi`, monthly aggregates on the 0.05° model grid | Forcing loader | Basin-mean P − ET seasonal cycle looks right (monsoon peak) |
| 2.4 | `data/soil_moisture.py`: SMAP L4 root-zone **or** ERA5-Land soil layers as fallback; column-integrated ΔSM in mm | SM loader | Units checked (m³/m³ × depth → mm) |
| 2.5 | `data/wells.py`: clean well levels (rolling-Z outlier removal, min record length), convert depth-to-water → head, monthly resample, **spatial-block train/val/test split** | Well dataset | Split file saved; no test well within one block of a train well |
| 2.6 | `physics/grace_operator.py`: ΔGWS_obs = ΔTWS − ΔSM − ΔSW; mascon-average operator for model fields (KB addendum §6.3) | Observation operator | Unit test: a constant field S_y·Δh averages back exactly |
| 2.7 | Data-QA notebook: coverage maps, gaps, units table | `notebooks/01_data_qa.ipynb` | Reviewed; issues logged |

## Phase 3: API skeleton (Week 6) · PRD B12 · 🔗 first live integration

| Step | Task | Deliverable | Done when |
|---|---|---|---|
| 3.1 | `api/main.py`: FastAPI app, CORS from `API_CORS_ORIGINS`, `/health`, `/meta`, `/benchmarks` served from `results/` | Running API | `curl localhost:8000/api/v1/health` returns contract version |
| 3.2 | `api/schemas.py`: Pydantic models mirroring the contract | Schemas | OpenAPI docs at `/docs` |
| 3.3 | `tests/test_contract.py`: for every endpoint, check the response has the same keys and types as `docs/api/examples/*.json` | Contract tests | CI/local test green. **This test is what prevents breaking the frontend** |
| 3.4 | 🔗 Frontend switches `/meta` and `/benchmarks` from mocks to live | Integration | Benchmarks page shows real R0/R1/R4 |

## Phase 4: Mass-balance study (Weeks 7–8) · PRD B4 · gap G2

| Step | Task | Deliverable | Done when |
|---|---|---|---|
| 4.1 | `evaluation/mass_balance.py`: e_loc (control-volume flux imbalance) and e_glob (domain water balance), KB addendum §6.5 | Metrics | Zero error on an exact analytic solution |
| 4.2 | **R2**: replicate Mamud et al. (2024) 1D saturated groundwater setup (homogeneous + heterogeneous K) with vanilla PINN plus a finite-volume reference | `configs/r2_*.yaml` | Reproduces the qualitative result: PINN e_loc/e_glob ≫ FV |
| 4.3 | Variants: (a) weak-form/integral residual over control volumes, (b) flux-continuity conservative formulation, (c) RAR-D + better optimiser (L-BFGS / SOAP if available) | Variant configs | Table: accuracy × e_loc × e_glob × runtime for all variants |
| 4.4 | Write up the G2 result (figures + table) | `docs/knowledge-base/results_g2.md` | First paper-quality result |

## Phase 5: Baselines (Weeks 7–8, in parallel with Phase 4) · PRD B7

| Step | Task | Deliverable | Done when |
|---|---|---|---|
| 5.1 | **R5**: run the Wunsch et al. (2021) public code/data and reproduce their NSE values | Baseline harness | Within run-to-run spread of the paper |
| 5.2 | Port the harness to our wells: persistence, climatology, LSTM, XGBoost | `models/baselines/` | Metrics on the test split saved |
| 5.3 | FloPy/MODFLOW model of the basin (coarse, uniform-parameter) as the physics baseline | `models/baselines/modflow.py` | Runs end-to-end; e_glob computed |
| 5.4 | `evaluation/metrics.py`: NSE, KGE, RMSE, skill score vs persistence/climatology, violation rate | Metrics module | Unit tests against hand-computed values |

## Phase 6: Forward & inverse PINN (Weeks 9–11) · PRD B5, B6 · gap G1 · 🔗 live maps & wells

| Step | Task | Deliverable | Done when |
|---|---|---|---|
| 6.1 | `physics/boussinesq.py`: 2D unconfined residual S_y ∂h/∂t = ∇·[K(h − z_b)∇h] + R − P (KB addendum §6.2) | Residual | Verified on a manufactured solution |
| 6.2 | Non-dimensionalise x, y, t, h by physical scales (not just min-max) | Scaling utils | Residual terms O(1) at init |
| 6.3 | Forward PINN: losses = wells + GRACE operator + PDE + BC + IC | `configs/pinn_forward.yaml` | Trains stably on the basin |
| 6.4 | **Synthetic twin**: FloPy model with a *known* pumping field → synthetic wells + synthetic mascon ΔGWS | `scripts/make_twin.py` | Twin dataset saved |
| 6.5 | Inverse PINN: extra heads P(x,y,t) ≥ 0 (softplus) and S_y(x,y) ∈ prior range (scaled sigmoid); seasonal / cropland priors | `models/inverse.py` | Pumping relative L2 on the twin reported, with a noise-degradation curve |
| 6.6 | Inverse PINN on real data | `configs/pinn_inverse.yaml` | Held-out-well NSE/KGE, mascon RMSE/σ, e_loc, e_glob all reported |
| 6.7 | Compare inferred annual draft with CGWB district/taluk groundwater-draft estimates | Validation table | Correlation + bias reported |
| 6.8 | `scripts/export_results.py`: write `grid`, `wells`, `well_timeseries`, `mascons`, `metrics` results in contract shape | Results store | Contract tests pass for these endpoints |
| 6.9 | 🔗 Implement `/wells`, `/wells/{id}/timeseries`, `/grid/{variable}`, `/mascons`, `/metrics` | Live endpoints | Frontend map + well pages run on live data |

## Phase 7: Forecasting, uncertainty, drought (Weeks 12–13) · PRD B9–B11 · gaps G3, G4 · 🔗 live forecasts

| Step | Task | Deliverable | Done when |
|---|---|---|---|
| 7.1 | `evaluation/ggdi.py`: GGDI with surface-water correction (R6) | GGDI | Known drought years in the basin stand out |
| 7.2 | Forcing-conditioned physics-informed operator (DeepONet-style: branch = forcing history, trunk = x,y,lead) with PDE residual | `models/operator.py` | Skill score > 0 vs persistence at 1-month lead on the temporal hold-out |
| 7.3 | Deep ensemble (5–10 seeds) → mean, 90% interval, exceedance probability for GGDI < −1 | Ensemble runner | CRPS + 90% coverage reported |
| 7.4 | Event scores: POD, FAR, CSI for drought onset | `evaluation/events.py` | Table by lead time |
| 7.5 | 🔗 Implement `/forecast`, `/drought/alerts`, `/runs`, `/runs/{id}/losses` | Live endpoints | Frontend forecast page runs on live data |

## Phase 8: Hardening & write-up (Weeks 14–15)

| Step | Task | Done when |
|---|---|---|
| 8.1 | (P2) PirateNet / SPINN backbone + SOAP ablation (G6): accuracy, wall-clock, memory | Table added, or explicitly cut |
| 8.2 | Re-run all final configs from clean, regenerate `results/`, tag release `v1.0` | Every number in the report maps to a run id |
| 8.3 | Final contract-test pass; freeze API | Green |
| 8.4 | Report / paper: methods, R0–R6, G1, G2 (G3/G4 if done), limitations | Draft reviewed by mentor |

---

## Working agreements

- One branch per step or small group of steps (`be/r1-tracy`, `be/grace-loader`). PR into `main`, squash-merge.
- Never edit `frontend/`. Contract changes only through a `contract/*` PR (see the contract's change process).
- If an endpoint's real data isn't ready, keep serving the example JSON from `docs/api/examples/` so the frontend is never blocked.
- Log every experiment: config + seed + git hash in `runs/<run_id>/`.
