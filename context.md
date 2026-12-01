# context.md — Groundwater PINN Project (Karnataka)
> Last updated: 2026-12-01  |  R6 PirateNet-PINN complete (see CurrentBest.md Part 8). R5a/v2/v3 finished and superseded.

---

## 1. Important Context

### Project Identity
- **Goal**: Predict groundwater-head levels across Karnataka (India) using Physics-Informed Neural Networks (PINNs) fused with satellite (GRACE) and in-situ well data.
- **Region**: Karnataka state, India — 30 districts, bounded by `data/raw/boundaries/karnataka.geojson`
- **Period**: 2013-01 → 2022-04 (monthly timesteps)
- **Physics basis**: 2-D groundwater flow PDE (Darcy / Theis) + mass-balance constraint enforced via PINN collocation loss.

### Data Available (all pre-processed, inside `backend/`)
| Dataset | File | Shape / Info |
|---|---|---|
| Well head measurements | `data/processed/wells/wells_monthly.csv` | 39,052 rows, 1,542 stations |
| Station metadata | `data/processed/wells/stations.csv` | lat, lon, district, basin, split |
| GRACE mascon TWS | `data/processed/grace/mascon_series_karnataka.csv` | 2,610 rows, 6 mascons |
| GRACE mascon metadata | `data/processed/grace/mascons_karnataka.csv` | 6 mascons |
| GRACE-derived GWS | `data/processed/gws/mascon_gws_karnataka.csv` | GWS anomaly per mascon-month |
| DEM 0.05° | `data/processed/dem/dem_karnataka_005deg.nc` | Elevation grid |
| Karnataka boundary | `data/raw/boundaries/karnataka.geojson` | GeoJSON |

### Data Splits
| Split | Stations | Station-months |
|---|---|---|
| train | 1,034 | 26,144 |
| val | 257 | 6,557 |
| test | 251 | 6,351 |

### KEV-4B Model (`/Users/raghottamgirishnadgoudar/models/kev-4b/`)
- **What**: Open-source decision model (Qwen3.5-4B-Base + LoRA rank-16 + pointer head)
- **Role in this project**: Probabilistic risk / quality gating — evaluates proposed model runs or tool calls via 6 parallel questions (destructive, unauthorized, expensive, repetitive, severity, route)
- **NOT** a groundwater predictor itself — acts as intelligent gate/orchestrator
- **API**: POST `http://127.0.0.1:8008/v1/systemone` (TypeSafe-compatible)
- **Start server**: `python -m kev.serve --run jaredpalmer/kev-4b --model-dir ~/models/kev-4b/weights --port 8008`
- **Weights dir**: `/Users/raghottamgirishnadgoudar/models/kev-4b/weights/`
- **Source dir**: `/Users/raghottamgirishnadgoudar/models/kev-4b/kev-src/`

### Hardware
- Apple Silicon Mac (MPS available for GPU training)
- CPU also available
- 32 GB unified memory (confirmed by KEV model requirements)

---

## 2. Instructions

### Environment Setup
```bash
cd "/Users/raghottamgirishnadgoudar/RVCE/AA EL"
# Install Python deps (create venv first)
python3 -m venv .venv && source .venv/bin/activate
pip install torch torchvision torchaudio  # MPS backend included on Mac
pip install numpy pandas xarray netCDF4 scipy matplotlib scikit-learn xgboost
pip install fastapi uvicorn websockets    # for dashboard
pip install neuraloperator                # for FNO/DeepONet
```

### Training Device Selection
```python
import torch
device = torch.device("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")
```

### Key File Paths
```
PROJECT_ROOT = /Users/raghottamgirishnadgoudar/RVCE/AA EL/
BACKEND      = PROJECT_ROOT/backend/
DATA         = BACKEND/data/processed/
RESULTS      = BACKEND/results/
RUNS         = BACKEND/runs/
DOCUMENTS    = PROJECT_ROOT/documents/
KEV_MODEL    = /Users/raghottamgirishnadgoudar/models/kev-4b/
```

### PINN Training Rules (from existing configs)
- Use Fourier feature embedding for spatial-temporal inputs (n_fourier=32, sigma=0.5 is best)
- Collocation points: 8192 per step, resample every 500 iters
- **grace_weight ≤ 0.15** (empirically validated — higher values always cause NSE regression)
- **PDE loss must be clamped at 0.5 and ramped slowly** (warmup_iters=2000, ramp_iters=3000)
- **Per-station bias correction**: `nn.Embedding(n_stations, 1)` fixes the absolute-elevation offset problem
- Learning rate: 1e-3 with cosine decay; always use early stopping (patience=2000 iters)

### KEV Integration
```python
from agent_breaker.classifier import KevClassifier
clf = KevClassifier(kev_base_url="http://127.0.0.1:8008")
# or env vars: KEV_BASE_URL, KEV_MODEL, KEV_API_KEY=local
```

### Dashboard
- Dashboard server at `src/dashboard/server.py` (FastAPI + WebSocket)
- Run: `uvicorn src.dashboard.server:app --port 8000`
- Access: `http://localhost:8000`

---

## 3. What's Already Implemented

### Benchmarks (all PASS ✅)
| ID | Name | Metric | Reference | Ours | Status |
|---|---|---|---|---|---|
| R0 | Burgers (Raissi 2019) | relative_L2 | 0.00067 | **0.000357** | ✅ PASS |
| R2 | 1D mass balance (Mamud 2024) | GMBE | 0.00158 | **0.000227** | ✅ PASS |
| R4 | Theis inversion | param_rel_error | <0.05 | **0.00846** | ✅ PASS |
| R6 | GGDI drought index (Thomas 2017) | mean_GGDI | ≤-0.5 | **-1.193** | ✅ PASS |

## 3. What's Already Implemented

### Benchmarks (all PASS ✅)
| ID | Name | Metric | Reference | Ours | Status |
|---|---|---|---|---|---|
| R0 | Burgers (Raissi 2019) | relative_L2 | 0.00067 | **0.000357** | ✅ PASS (beats ref) |
| R2 | 1D mass balance (Mamud 2024) | GMBE | 0.00158 | **0.000227** | ✅ PASS (≈7× lower) |
| R2-div | Div-free variant | GMBE | 4.53×10⁻⁶ (FV ref) | **3.6×10⁻¹³** | ✅ PASS |
| R4 | Theis inversion (noise-free) | param_rel_error | <0.05 | **0.00846** | ✅ PASS |
| R4 | Theis inversion (10% noise) | T/S errors | pass<5% | T 4.8% / S 45% | ⚠️ S degrades |
| R6 | GGDI drought index | mean_GGDI | ≤-0.5 | **-1.193** | ✅ PASS |

### R5a DeepONet-PINN (COMPLETED ✅)
- Run ID: `20261130-221827_r5a_deeponet_pinn`  
- Checkpoint: `backend/runs/20261130-221827_r5a_deeponet_pinn/best_model.pt`
- **Results (nse_pooled = R² over pooled anomaly)**:
  - `nse_pooled = 0.930` ✅ (5× better than LSTM 0.185)
  - `nse = -617` ❌ per-well (spatial bias bug — absolute elevation offset)
  - `kge = -2.49` ❌ (same cause)
  - `rmse = 68.4 m` (absolute head, incomparable to LSTM's 2.3m anomaly-space RMSE)
- **Root cause of per-well NSE failure**: Model predicts perfect temporal patterns but has a constant per-station absolute-elevation offset. KGE punishes this severely.

### R5a-v2 DeepONet-PINN + Station Bias (🔄 TRAINING NOW)
- Run ID: `20261130-224229_r5a_v2_deeponet_pinn_bias`
- PID: 13704 | Log: `/tmp/r5a_v2.log`
- **Change**: Added `nn.Embedding(1542, 1)` per-station bias initialized to zero
- **Fix applied to**: `src/models/deeponet_pinn.py`, `src/data/loader.py`, `src/training/train_r5a.py`
- **Expected**: per-well NSE > 0.70, KGE > 0.30 (retaining nse_pooled ~0.93)
- At iter 250: val_nse=0.14 (from random init, converging fast on MPS)

### Baselines (from `backend/results/metrics.json`)
| Model | Task | NSE | NSE_pooled | KGE | RMSE (m) |
|---|---|---|---|---|---|
| Persistence | forecast_gauged | -1.502 | — | -0.770 | 3.047 |
| XGBoost | forecast_gauged | — | **0.410** | 0.011 | 2.382 |
| LSTM | simulation_ungauged | 0.195 | 0.185 | -0.784 | 2.328 |
| PINN v1 (best run) | simulation_ungauged | -0.074 | — | -4.858 | 2.608 |
| **R5a DeepONet-PINN** | simulation_ungauged | — | **0.930** | — | 68.4* |
| **R5a-v2 (in progress)** | simulation_ungauged | — | ~0.93 | >0.30 (expected) | <3 m (expected) |

*68.4m = absolute head (not anomaly) — not directly comparable to 2.328m

### GGDI Forecast
- Damped persistence model; skill vs persistence: 0.114 (1-mo), 0.183 (2-mo), 0.198 (3-mo)
- CRPS: 0.3394, Coverage-90: 0.899

---

## 4. What's Next

## 4. What's Next

### Immediate Priority (R5a-v2 in progress)
1. **R5a-v2**: Wait for training to complete — expect ~15 min on MPS (PID 13704, log `/tmp/r5a_v2.log`)
2. **Record results** in `CurrentBest.md` and `documents/research_log.md`
3. **R5b: Transformer-PINN** — cross-attention over well spatial graph → better unseen-well generalisation
4. **KEV integration (R5e)** — hyperparameter proposal gating via KEV-4B

### Medium Term
- Forecast task: adapt model for 1-step-ahead (sliding window); target NSE_pooled > 0.410 (beat XGBoost)
- GGDI with DeepONet head field: target skill > 0.40 at lead 3
- ERA5/soil moisture as extra BranchNet inputs — reduces pumping/recharge parameter error

---

## 5. Expected Outcomes

### Statistical Targets (beat ALL existing baselines)
| Metric | Current Best | Target |
|---|---|---|
| NSE (simulation_ungauged) | 0.195 (LSTM) | **> 0.45** |
| NSE_pooled (simulation_ungauged) | 0.185 (LSTM) | **> 0.40** |
| KGE (simulation_ungauged) | -0.784 (LSTM) | **> 0.30** |
| RMSE head_m (simulation_ungauged) | 2.328 (LSTM) | **< 1.80 m** |
| NSE (forecast_gauged) | -0.264 (XGBoost) | **> 0.30** |
| KGE (forecast_gauged) | 0.011 (XGBoost) | **> 0.50** |
| RMSE_GWS_mm (GRACE fit) | 19.43 (PINN v3) | **< 10 mm** |
| GGDI skill (3-mo) | 0.198 (damped persistence) | **> 0.40** |

### Physics Consistency Targets
- PDE residual RMSE < 0.0001 m/day (mass conservation)
- Specific yield Sy ∈ [0.005, 0.15] physically plausible everywhere
- Recharge consistent with monsoon seasonality (>50% above baseline Jun–Sep)

### Publication-Ready Metrics
- GRACE TWS NSE > 0.95 (already achieved)
- Theis inversion error < 5% at noise=0 (already achieved, 0.846%)
- Burgers benchmark < 0.001 (already achieved, 0.000357)


---

## 6. Update 2026-12-01 (read this over sections 3-4)

- Correct t_max is 3377 days (not 3406). Baselines are scored on `dh_m` (anomaly vs each station's 2013-01..2019-12 baseline), not `head_m`.
- R5a/v2/v3 predicted `head_m` and have negative temporal skill on `dh_m` (anomaly NSE -12.4). The earlier "PDE loss must be clamped" and "per-station bias is mandatory" lessons are WRONG/obsolete: clamping zeroes physics gradients; station embeddings never train on held-out stations.
- Current model: `src/models/pirate_pinn.py` (R6). Results and caveats: `CurrentBest.md` Part 8. Analysis of ceilings and GRU/TCN: `documents/analysis_ceiling_and_sequence_encoders.md`.
- Data facts verified this session: obs months are sparse (37 distinct months, mostly Jan/May/Aug/Nov); two wells at the same coordinates correlate only 0.33 month by month; 73 rows with |dh|>8 m carry 38 % of test squared error.
