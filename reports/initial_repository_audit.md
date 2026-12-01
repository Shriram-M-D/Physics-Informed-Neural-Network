# Initial Repository Audit (`reports/initial_repository_audit.md`)

> Audited prior to running external experiments on the frozen R5a baseline (`backend/runs/20261130-221827_r5a_deeponet_pinn`) and active `src/` implementation.

---

## 1. Architecture & Data Flow Diagram

```
backend/data/processed/
  ├── grace/mascon_series_karnataka.csv  ──(6 valid mascons × 85 months, tws_norm)──► BranchNet (1D Conv + AvgPool(5) + MLP) ──► b ∈ R^p (SINGLE constant vector!)
  └── wells/wells_monthly.csv (39,052 rows, 1,542 CGWB stations)
        ├── (lat_n, lon_n, t_norm) ───────────────────────────────────────────────► TrunkNet (Fourier(32, σ=0.5) + 5×Tanh(256)) ──► t ∈ R^p
        │                                                                                                                               │
        │                                                                           h_norm = <b, t> + bias [+ station_bias(sid) in v2] ◄┘
        │                                                                           h_m = h_norm * 255.85 + 603.77  (TARGET = head_m = ground_elev_m - dtw_mbgl)
        └── Collocation points (lat_n, lon_n, t_norm) ~ U[0,1]^3 ─────────────────► ParameterFieldNet -> Sy, cr(lat,lon), cp(lat,lon,t)
                                                                                    compute_pde_residual() via autograd
```

---

## 2. Implemented Equations & Loss Formulation

From `src/models/deeponet_pinn.py` and `src/training/train_r5a.py`:

1. **Forward Prediction**:
   $$\hat{h}_{\text{norm}}(x,y,t) = \sum_{i=1}^{128} b_i(\mathbf{u}_{\text{GRACE}})\, t_i(\text{lat}_n, \text{lon}_n, t_n) + \beta_0 \quad (+ \beta_{\text{station}} \text{ in R5a-v2})$$
2. **PDE Residual (`compute_pde_residual`)**:
   $$r = S_y(x,y) \frac{\partial \hat{h}_{\text{norm}}}{\partial t_n} - 1.0 \cdot \left(\frac{\partial^2 \hat{h}_{\text{norm}}}{\partial \text{lat}_n^2} + \frac{\partial^2 \hat{h}_{\text{norm}}}{\partial \text{lon}_n^2}\right) - \bigl(c_r(x,y) - 0.001\,c_p(x,y,t)\bigr)$$
3. **Total Training Loss**:
   $$\mathcal{L} = 1.0\,\mathcal{L}_{\text{wells}} + 0.10\,\mathcal{L}_{\text{GRACE}} + 0.20\,w_{\text{pde}}(it)\,\operatorname{clamp}(\mathbb{E}[r^2], \max=0.5) + 0.01\,\mathbb{E}[(S_y - 0.025)^2]$$
   where $\mathcal{L}_{\text{GRACE}}$ matches the mean predicted $\hat{h}_{\text{norm}}$ on an $8 \times 8$ grid against the mean normalized GRACE TWS anomaly across the 6 valid mascons.

---

## 3. Critical Audit Findings & Suspected Implementation Errors

### Finding 1 — Target Mismatch (`head_m` Topographic Elevation vs `dh_m` Groundwater Anomaly)
- Direct inspection of `backend/data/processed/wells/wells_monthly.csv` confirms:
  $$\text{head\_m} = \text{ground\_elev\_m} - \text{dtw\_mbgl} \quad (\max|\text{diff}| = 2.27\times 10^{-13}\,\text{m})$$
- Across the 1,542 CGWB stations, `ground_elev_m` has **spatial std = 263.7 m** (0 to 1,338 m a.s.l.), whereas per-station **temporal groundwater variability** has **median std = 1.95 m** (`dh_m` overall std = 2.67 m).
- **Consequence**: The reported R5a `RMSE = 68.4 m` and `NSE_pooled = 0.930` reflect **coarse spatial topography reconstruction** (~68 m elevation error, >30× larger than groundwater dynamics), NOT groundwater forecasting skill! Because `backend/results/metrics.json` evaluates LSTM (2.328 m), XGBoost (2.382 m), and PINN v3 (2.606 m) on `dh_m` anomaly rather than `head_m`, comparing `NSE_pooled = 0.930` (R5a) to `0.185` (LSTM) is **apples-to-oranges** unless evaluated on per-station demeaned temporal anomalies (`temporal_anomaly_nse`).

### Finding 2 — Per-Station Bias Correction (`station_bias` in R5a-v2) Does Not Fix Unseen Spatial Holdout
- In `src/data/loader.py`, `wells_test` consists of **251 unseen stations** (`station_id` disjoint from train/val).
- Training `station_bias` on `wells_train` updates only training indices; unseen test station embeddings remain `0.0`. Thus `station_bias` cannot fix the absolute-elevation offset at held-out test stations in `simulation_ungauged` (unless test labels leaked into training, which Suite `test_01` explicitly prohibits and checks).
- Incorporating the unused DEM (`backend/data/processed/dem/dem_karnataka_005deg.nc`) or training directly on `dh_m` / `dtw_mbgl` is physically required to decouple surface elevation from aquifer head variations.

### Finding 3 — Anisotropic & Unscaled PDE Coordinates + GRACE Physical Scale Mismatch
- `lat_n` spans `7.0°` (~778 km), while `lon_n` spans `4.8°` (~515 km at 15° N). Computing $\partial^2/\partial \text{lat}_n^2 + \partial^2/\partial \text{lon}_n^2$ directly in $[0,1]^2$ introduces a **2.28× spatial anisotropy distortion**.
- Setting `T_norm = 1.0` without `head_std / t_scale` and metric $L_x^2, L_y^2$ scaling implies an effective hydraulic diffusivity $>10^7\text{ m}^2/\text{day}$, orders of magnitude above real hard-rock aquifers.
- Equating spatial-mean `h_norm` (normalized by topographic `std = 255.85 m`) to `tws_norm` (`std ≈ 70 mm`) implicitly treats a 70 mm TWS swing as a 256 m head swing ($S_y \approx 0.00027$).

### Finding 4 — Single-Trajectory `BranchNet` Degeneracy & Recharge/Pumping Non-Identifiability
- On every training step, `model.encode_branch(grace_u)` encodes the **exact same static `(85, 6)` GRACE tensor**, yielding a constant vector `b ∈ R^128`. The network therefore never sees varying operator inputs $u$.
- In `ParameterFieldNet`, `cr(lat, lon)` has **no time input** (cannot represent monsoon pulses!), and `cr - 0.001*cp` has an exact algebraic nullspace ($R + \Delta, P + \Delta$) unless independent recharge forcing (e.g., ERA5-Land precipitation) and constrained seasonal pumping structures are provided.

### Finding 5 — Clamped PDE Loss Zeroes Out Physics Gradients (`torch.clamp(loss_pde, max=0.5)`)
- In `src/training/train_r5a.py` line 209: `loss_pde = torch.clamp(loss_pde, max=0.5)`.
- Whenever $\mathbb{E}[r^2] > 0.5$, $\frac{\partial}{\partial \theta}\operatorname{clamp}(\mathcal{L}_{\text{pde}}, \max=0.5) \equiv 0$.
- Independent evaluation on `20261130-221827_r5a_deeponet_pinn/best_model.pt` shows the **actual PDE residual RMSE is `1,441.6`** (`max = 14,964.8`, global imbalance = `138.4`), even though `losses.json` reports `pde = 0.500`!

### Finding 6 — Data Split Integrity & Gaps
- **Verified clean**: Zero `station_id` overlap and zero coordinate overlap across train (1,034) / val (257) / test (251) splits.
- **GRACE CSV horizon**: Raw `mascon_series_karnataka.csv` spans up to `2026-09`; `loader.py` slices `[2013-01, 2022-04]`.
- **Note**: All 1,542 stations in `wells_monthly.csv` originate from `CGWB` (37 seasonal months, 2013-01 to 2022-04), and 32 stations share colocated coordinates within the same split (1,510 unique `(lat, lon)` pairs vs 1,542 `station_id`s).
- **Existing test coverage prior to this suite**: `0` pytest tests existed in the repository (`src/training/train_r5a.py` only had ad-hoc smoke snippets). External datasets (Datasets A–E) are not yet downloaded under `backend/data/external/`.

---

## 4. Reproducibility Commands

Run the newly built validation framework after training finishes:
```bash
cd "/Users/raghottamgirishnadgoudar/RVCE/AA EL"
/opt/homebrew/Caskroom/miniforge/base/bin/python3.13 tests/run_full_validation.py --run-dir backend/runs/20261130-221827_r5a_deeponet_pinn --fast
```


---

## Appendix (2026-12-01): status of the audit findings after R6

| Finding | Status | Evidence |
|---|---|---|
| 1 target mismatch | Fixed in R6 (dh_m target; baselines compared on dh_m) | `reports/r6_multiseed.json` |
| 2 station bias | Not used; no learned per-station parameters | R6 has no station embedding |
| 3 anisotropy / unscaled PDE | Fixed: derivatives in metres and days, cos(lat) metric, flux non-dimensionalised by 0.1 mm/day | `src/models/pirate_pinn.py`; PDE rmse 0.69-0.73 |
| 4 static branch / R-P nullspace | Fixed: time-dependent GRACE features at 4 lags; R = A_R(x,y) * monsoon pulse * GRACE modulation, P = A_P(x,y) * dry-season pulse; non-negative with distinct supports. Partly open: recharge-minus-pumping explains only ~37 % of storage flux, a penalised discrepancy flux E carries the rest | `reports/physics_metrics.json` |
| 5 clamp | Fixed: no clamp, adaptive gradient-norm balancing; regression test `test_pde_loss_gradient_is_never_clamped` | tests suite I |
| 5b GRACE scale | Fixed in water depth with a learned amplification eta (~3.8). Finding: shallow wells imply only ~1/eta of GRACE GWS amplitude; GRACE fit RMSE 73 mm | `reports/physics_metrics.json` |
| `nse_pooled_debiased` inflation in metrics.py | Fixed: now the pooled temporal-anomaly NSE | `src/training/metrics.py` |
| Dashboard showed finished runs as live | Fixed: PID + heartbeat; no fallback scan | `src/dashboard/server.py` |
