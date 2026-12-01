# Groundwater DeepONet-PINN Validation Framework (`tests/`)

Independent, research-grade `pytest` suite built for auditing the R5a DeepONet-PINN baseline and any newly trained checkpoints (e.g., R5a-v2, R5b) once training finishes.

## Quick Commands for the Coding Agent

Activate / use the project Miniforge Python (`/opt/homebrew/Caskroom/miniforge/base/bin/python3.13`):

### 1. Validate the newest completed R5* run automatically:
```bash
cd "/Users/raghottamgirishnadgoudar/RVCE/AA EL"
/opt/homebrew/Caskroom/miniforge/base/bin/python3.13 -m pytest tests --latest --fast
```

### 2. Validate a specific training run (e.g. R5a baseline or R5a-v2):
```bash
/opt/homebrew/Caskroom/miniforge/base/bin/python3.13 -m pytest tests --run-dir backend/runs/20261130-221827_r5a_deeponet_pinn --fast
```

### 3. Run the full suite (including slow 20-seed & PINN twin tests) and regenerate `reports/` + figures:
```bash
/opt/homebrew/Caskroom/miniforge/base/bin/python3.13 tests/run_full_validation.py --latest
```

### 4. Run individual suites:
```bash
/opt/homebrew/Caskroom/miniforge/base/bin/python3.13 -m pytest tests/test_01_data_leakage_and_audit.py
/opt/homebrew/Caskroom/miniforge/base/bin/python3.13 -m pytest tests/test_suite_a_math.py tests/test_suite_b_physics.py
/opt/homebrew/Caskroom/miniforge/base/bin/python3.13 -m pytest tests/test_suite_d_synthetic_twin.py
```

## Suite Overview

| File | Coverage |
|---|---|
| `test_01_data_leakage_and_audit.py` | Split disjointness, coordinate duplicates, target elevation vs anomaly audit, GRACE/bias leakage, Protocol 3 |
| `test_suite_a_math.py` | Autograd vs finite diff, analytical Boussinesq PDE check, dimensional/anisotropy scaling, parameter bounds |
| `test_suite_b_physics.py` | Independent 2D FV mass conservation across 5 regimes, Darcy relaxation, trained PDE & seasonal flux check |
| `test_suite_c_benchmarks.py` | SHA-256 dataset hashes, R0/R2/R4/R6 cross-check, LSTM/XGBoost CSV verification, R5a temporal anomaly check |
| `test_suite_d_synthetic_twin.py` | 10 twin scenarios (noise, wrong priors, wrong Sy/T, heterogeneity, multi-well cones) + SVD identifiability |
| `test_suite_e_robustness.py` | GRACE zero/negate/permute/mask sensitivity, ±15d jitter, 20-seed noise+outliers, sparse vs dense wells |
| `test_suite_f_generalization.py` | Fair identical-split baselines (5-NN, HistGBDT), basin breakdown, physical plausibility, Dataset A-E hooks |
| `test_suite_g_ablation.py` | Controlled ablations (no PDE, no GRACE, `head_m` vs `dh_m` anomaly target) |
| `test_suite_h_stability.py` | Seed determinism, float32 vs float64, MPS vs CPU, Adam vs L-BFGS, 20-seed CI |
| `test_suite_i_r6_gate.py` | Hand-over gate for dh_m models: anomaly NSE > 0.195 (pooled+median), RMSE < 2.328, beats LSTM on the 4 benchmark metrics, monsoon recharge, no-clamp gradient, train-only normalisation, multi-seed report |
| `test_suite_k_aggregates.py` | Aggregate (state/mascon/basin/district) scores reproduce independently from stored predictions |
| `test_suite_l_protocol.py` | Shared-protocol files: format, val/test separation, plan reference values reproduce, mascon assignment rule |
| `test_suite_j_physics_metrics.py` | Physics-informed metrics P1-P8 (PDE residual, storage-flux split, GRACE consistency, annual closure, seasonality, Sy, skill, dStorage); writes `reports/physics_metrics.json` |

## External Datasets (`backend/data/external/`)

Place downloaded external files matching the catalog patterns in `tests/external_data_utils.py` (`nwdp_*.csv`, `cgwb_*.csv`, `csr_grace*.*`, `usgs_*.csv`, `era5_*.nc`) to enable external Protocol 2 and cross-product GRACE tests. Until downloaded, external tests cleanly skip with `INCONCLUSIVE`.

## Notes (2026-12-01)
- The loader supports `arch: pirate_gw` (R6, target dh_m) and the legacy DeepONet (target head_m); helpers `target_truth` / `target_denorm` in `conftest.py` pick the right target.
- `--latest` uses `backend/runs/CURRENT_BEST.txt` when present (a run pinned by VALIDATION score); runs with `abl`, `tune`, `forecast`, `smoke` in the name are never auto-selected.
- Derivative check uses Richardson-extrapolated finite differences (tolerances unchanged).
- Known limits: external datasets A-E are not downloaded (tests skip); the forecast task is evaluated by `src/training/forecast_assimilate.py`, not by pytest.
