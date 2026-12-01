# ImplementationPlan.md — PINN Groundwater Karnataka
> Created: 2026-11-30 | Updated: 2026-11-30 23:17 IST

---

## Problem Statement

Predict monthly hydraulic head (groundwater level) across Karnataka:
1. **Simulation (ungauged)**: Spatial generalization to held-out wells
2. **Forecast (gauged)**: 1–3 step ahead prediction at known wells
3. **Physical consistency**: PDE residuals, mass balance, parameter recovery

**Current bottleneck**: The model captures pooled temporal variance well (`nse_pooled=0.930`) but per-well NSE is poor because per-well seasonal amplitude (~2m) is smaller than cross-well spatial offset (~68m absolute). The fix is to improve **temporal amplitude resolution** per well, not just the global spatial pattern.

---

## Architecture Comparison Table

| Architecture | Spatial generalization | Physics enforcement | Temporal memory | Complexity | Priority |
|---|---|---|---|---|---|
| Vanilla PINN (MLP) | ⚠️ limited | ✅ hard | ❌ none | Low | Done |
| Fourier-PINN | ✅ better | ✅ hard | ❌ none | Low | Done (v3) |
| **DeepONet-PINN** | ✅✅ excellent | ✅ hard | ⚠️ soft | Medium | **R5a — DONE** |
| **Transformer-PINN** | ✅✅ excellent | ✅ hard | ✅ built-in | High | **R5b — Next** |
| **GNN-PINN** | ✅✅ graph-based | ✅ hard | ✅ LSTM+GNN | High | R5c |
| **NeuralODE-PINN** | ✅ good | ✅✅ native | ✅✅ excellent | Medium | R5d |
| **KEV-guided PINN** | ✅ good | ✅ hard | ✅ LSTM | Medium | R5e |

---

## Round Plan

### ✅ R0 — Burgers Benchmark (DONE)
- Vanilla PINN on 1D Burgers equation
- Relative L2 = 0.000357 (reference: 0.00067) — **PASS**

### ✅ R2 — Mass Balance Benchmark (DONE)  
- 1D heterogeneous mass balance
- GMBE = 0.000227 (reference: 0.00158) — **PASS**

### ✅ R4 — Theis Inversion (DONE)
- Aquifer parameter recovery (T, S) from pumping test data
- Rel error = 0.00846 at noise=0 — **PASS**

### ✅ R6 — GGDI Drought Index (DONE)
- GRACE-based drought index; mean GGDI = -1.193 (threshold: ≤-0.5) — **PASS**

---

### ✅ R5a — DeepONet-PINN Hybrid (COMPLETE)

**Status**: ✅ DONE — 3 runs (v1, v2, v3)  

| Run | Key change | Test NSE_pooled | Test nse_debiased | Outcome |
|---|---|---|---|---|
| R5a (20261130-221827) | Base DeepONet-PINN | **0.930** | **−15 (RMSE 9.4m)** | Best pooled |
| R5a-v2 (20261130-224229) | Station embedding | 0.850 ❌ | — | Embedding leaks train only |
| R5a-v3 (20261130-231549) | Debiased evaluation | 🔄 | 🔄 | Running now |

**Key lessons**:
- `nse_pooled=0.930` already beats LSTM (0.185) by 5×
- Raw per-well NSE=−617 is a measurement artifact (absolute elevation offset), not a prediction failure
- After debiasing: `nse_pooled_debiased=0.9987`, but `rmse_debiased=9.4m` vs per-well std 2m → model temporal amplitude is too smooth
- Learned embedding for unseen stations always = 0 (init) → worsens results; use analytical correction instead
- `metrics.py:apply_station_bias_correction()` is the correct approach

**Architecture** (513,892 params, MPS):
```
Branch Net: Conv1D(6_mascons → 32ch) × 3 + AvgPool + MLP → (128,) embedding
Trunk Net:  Fourier(x,y,t) + MLP(256×5 Tanh) → (128,) embedding  
Output:     h = branch · trunk + bias
```

**Config** (validated):
- grace_weight=0.10, pde_weight=0.20, ramp_iters=3000
- PDE loss clamped at 0.5 internally
- early_stop_patience=4000

---

### 🔄 R5b — Transformer-PINN (NEXT after R5a-v3)

**Hypothesis**: Self-attention over spatial well locations enables the model to learn inter-well dependencies AND capture per-well amplitude patterns through attention-weighted context. Cross-attending test wells to train wells gives each unseen well a customised context from spatially similar training neighbours.

**Key upgrade over R5a**: DeepONet uses a **single global branch embedding** for all wells — the same GRACE encoding is applied everywhere. Transformer cross-attention gives each query location a unique context vector weighted by similarity to training wells → should directly improve per-well amplitude resolution.

**Architecture**:
```
Input encoder:   (lat, lon, t) → Fourier embedding (D,)
Well memory:     Train well (lat, lon) + head history → K keys, V values  
Cross-attention: Query(test_well) × Keys(train_wells) → weighted context
Physics head:    MLP(context + query) → h(x,y,t)
PDE loss:        Same Boussinesq residual via autograd
```

**Code**: `src/models/transformer_pinn.py`

**Expected**: nse_debiased > 0.0 and rmse_debiased < 5m (beats current 9.4m).

---

### 🔄 R5c — GNN-PINN

**Hypothesis**: Build a spatial graph where wells are nodes, edges connect wells within R=50km. Graph convolutions propagate information between nearby wells, capturing lateral groundwater flow explicitly.

**Architecture**:
```
Node features: (lat, lon, dtw, basin_id, ground_elev)
Edge features: distance, elevation difference, basin membership
GNN layers: 3× Graph Attention Network (GAT) layers  
Time integration: LSTM over monthly timesteps
Physics residual: Computed at graph-edge level (flow between nodes)
```

---

### 🔄 R5d — NeuralODE-PINN

**Hypothesis**: Replace the PINN collocation with a true ODE solver that integrates the groundwater PDE forward in time. This guarantees time consistency by construction.

**Architecture**:
```
State: h(x, y, t) on a spatial grid
Dynamics: dh/dt = f_θ(h, precip, pumping) where f_θ satisfies Boussinesq
Solver: torchdiffeq adjoint method (memory efficient)
Data assimilation: Nudging term at well locations
```

---

### 🔄 R5e — KEV-Guided PINN Hyperparameter Search

**Hypothesis**: Use KEV-4B as an intelligent oracle to select hyperparameters and architecture choices, replacing random search with structured probabilistic evaluation.

**Flow**:
```
1. Propose config (via LHS sampling)
2. KEV evaluates: expensive? repetitive? better_than_current?
3. If route=allow → train; else → skip
4. Update KEV state with run result
5. Repeat for 50 candidates
```

---

## Implementation Schedule

| Phase | Task | Estimated Time | Target |
|---|---|---|---|
| Phase 1 | Setup env + data loaders | 2h | - |
| Phase 2 | DeepONet-PINN (R5a) | 4h train | NSE > 0.35 |
| Phase 3 | Transformer-PINN (R5b) | 6h train | NSE > 0.42 |
| Phase 4 | GNN-PINN (R5c) | 8h train | NSE > 0.45 |
| Phase 5 | Ensemble + KEV gating | 2h | NSE > 0.50 |
| Phase 6 | Probabilistic extension | 4h | Coverage-90 > 0.85 |

---

## Code Structure

```
/Users/raghottamgirishnadgoudar/RVCE/AA EL/
├── backend/                    # Data & results (from api_bundle.zip)
│   ├── data/processed/         # Wells, GRACE, DEM
│   ├── results/                # Existing metrics, predictions
│   └── runs/                   # Training logs
├── src/
│   ├── data/
│   │   ├── loader.py           # DataLoader for wells + GRACE
│   │   └── features.py         # Feature engineering
│   ├── models/
│   │   ├── pinn_base.py        # Base PINN (existing, to reconstruct)
│   │   ├── deeponet_pinn.py    # R5a — DeepONet-PINN
│   │   ├── transformer_pinn.py # R5b — Transformer-PINN
│   │   ├── gnn_pinn.py         # R5c — GNN-PINN
│   │   └── neuralode_pinn.py   # R5d — NeuralODE-PINN
│   ├── physics/
│   │   ├── pde.py              # Boussinesq/Darcy PDE residuals
│   │   └── theis.py            # Theis solution (reference)
│   ├── training/
│   │   ├── trainer.py          # Training loop with dashboard logging
│   │   └── metrics.py          # NSE, KGE, RMSE, CRPS
│   ├── dashboard/
│   │   ├── server.py           # FastAPI + WebSocket server
│   │   └── static/index.html   # Training progress UI
│   └── kev_gate/
│       └── classifier.py       # KEV-4B integration
├── context.md                  # This project context
├── CurrentBest.md              # Best scores tracker
├── ImplementationPlan.md       # This file
├── Handoff.md                  # Agent handoff guide
└── documents/                  # Research documents (auto-updated)
```

---

## Key Hyperparameters (from PINN v3, to inherit)

```yaml
physics:
  transmissivity: 50.0        # m²/day baseline
  sy_range: [0.005, 0.05]    # specific yield range
  cr_max: 0.2                 # max recharge coefficient
  pde_scale_m_per_day: 0.001
  cp_scale: 0.0002
  cr_ref: 0.05
  cp_ref_mm_per_yr: 70.0

data:
  min_mascon_cells: 12
  min_tws_std_mm: 50.0
  operator_res: 0.25          # degrees
  s_h: 3.0                    # head scaling
  S_ref: 0.02

mascons_used: [2, 3, 5, 6, 8, 9]  # 6 of the GRACE mascons
t_start: 0.0                # days from 2013-01-01
t_end: 3406.0               # days to 2022-04-30
```


---

## R6 status (2026-12-01) — supersedes the R5b-R5e plan above

Done: PirateNet-PINN on dh_m (`src/models/pirate_pinn.py`), physical-unit PDE (metres/days, metric factors), adaptive gradient-norm balancing, discrepancy flux E, soft GRACE mass-balance in water depth with learned eta,
C2 DEM/GRACE interpolation, 5-seed runs for two configs, forecast mode, physics metrics P1-P8, test suites I/J, dashboard history panels.
Not done / open: GRU or TCN encoders (analysis only: `documents/analysis_ceiling_and_sequence_encoders.md`, no training), tree-style residual head to close the gap to HistGBDT, forecast_gauged parity with XGBoost,
GGDI with R6, external datasets A-E, KEV-4B gating. R5b Transformer-PINN / R5c GNN-PINN / R5d NeuralODE were not built.
