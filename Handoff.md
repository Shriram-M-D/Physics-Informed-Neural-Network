# Handoff.md — Agent Handoff Guide
> Updated: 2026-11-30 23:21 IST | R5a-v3 training in progress (PID 14284)

---

## CURRENT STATE (reconciled 2026-12-01)

- R5a-v3 is **finished** (run `20261130-231549_r5a_v3_deeponet_pinn_debiased`, early-stopped at iter 7750/15000, 17.8 min). No training from the R5a family is running.
- R5a/v2/v3 predicted `head_m` (>99 % topography); on the baselines' target `dh_m` they have *negative* temporal skill (anomaly NSE -12.41 pooled, -14.99 median). They are superseded by **R6** (`src/models/pirate_pinn.py`, `src/training/train_r6.py`) -- see `CurrentBest.md` Part 8 and `documents/research_log.md`.
- Dashboard: `src/dashboard/server.py` (restart with `uvicorn src.dashboard.server:app --port 8000`). Live panel shows only a trainer whose PID is alive (heartbeat in `src/dashboard/active_runs/`); lower panels read real artifacts.

### How to run R6 (verified commands)
```bash
cd "/Users/raghottamgirishnadgoudar/RVCE/AA EL"
PY=/opt/homebrew/Caskroom/miniforge/base/bin/python3.13
R6_THREADS=3 $PY -u src/training/train_r6.py --seed 0 --name r6_final            # PDE + soft GRACE mass balance (default config)
R6_THREADS=3 $PY -u src/training/train_r6.py --seed 0 --name r6_abl_pdeonly --ablate no_grace_loss
R6_THREADS=3 $PY -u src/training/train_r6.py --mode forecast --seed 0 --name r6_forecast_full \
  --set 'forecast={"train_end":"2019-12","val_start":"2019-10","val_end":"2019-12","issue":"2019-12"}' train.select_last=true train.iters=900 train.early_stop_patience=100000
$PY src/training/ensemble_eval.py --pattern r6_final            # -> reports/r6_multiseed.json (paired bootstrap vs LSTM/XGBoost)
$PY src/training/forecast_assimilate.py --pattern r6_forecast_full   # -> reports/r6_forecast.json
$PY -m pytest tests --latest --fast ; $PY tests/run_full_validation.py --latest
```
`--latest` uses `backend/runs/CURRENT_BEST.txt` (a run pinned by VALIDATION score) if present, else the newest `_r6` run without `abl`/`tune`/`forecast` in its name.
Use CPU (0.29 s/iter vs 0.45 on MPS). Dashboard heartbeats: `src/dashboard/active_runs/<run_id>.json`.
Gotchas learned: coordinate jitter (30 km) is the single biggest regulariser (pure data fit overfits within ~50 iters); a gradient-ratio-balanced GRACE term destroys validation skill; plain finite differences are inaccurate near DEM-cell edges (the suite now uses Richardson FD).

### Shared-protocol experiments (Part 9 of CurrentBest.md)
```bash
$PY src/training/build_members.py          # member predictions (val + test) -> backend/results/predictions_wells_v2*.csv
$PY src/training/stack_blend.py            # Experiment 1 blends (weights fitted on validation only)
$PY src/training/make_synthetic.py --seed S --nets 20     # Experiment 2 simulator -> backend/results/synthetic/
# arms: --name r6_synth_B --set 'synth={"path":".../synth_sS.npz","iters":3000,"lr":0.001,"finetune_lr":0.0005,"arm":"B"}'  (arm "C": no fine-tuning)
# Experiment 3: --name r6_abl_gwells_w02 --ablate no_grace_loss --set train.gwells_weight=0.2
$PY src/training/protocol_eval.py --models a,b,c --baseline trees_ens --out reports/protocol_X.json
```

## TL;DR for a New Agent

You are working on a **PINN-based groundwater prediction system** for Karnataka, India. The goal is to beat existing ML baselines using Physics-Informed Neural Networks. Everything is local — no cloud downloads needed.

---

## 1. Project Root

```
/Users/raghottamgirishnadgoudar/RVCE/AA EL/
```

## 2. File Map

| File/Dir | Purpose |
|---|---|
| `context.md` | Full project context — READ FIRST |
| `CurrentBest.md` | Current best scores per task |
| `ImplementationPlan.md` | Architecture roadmap & round plan |
| `Handoff.md` | This file |
| `documents/research_log.md` | Detailed experiment log |
| `backend/data/` | All pre-processed data (DO NOT modify) |
| `backend/results/` | Existing model outputs |
| `backend/runs/` | Per-run configs, losses, metrics |
| `src/data/loader.py` | ✅ Data loader (working, with station_idx) |
| `src/models/deeponet_pinn.py` | ✅ R5a-v2 model (with station_bias embedding) |
| `src/training/train_r5a.py` | ✅ Training loop (working, MPS, with research_log auto-append) |
| `src/training/metrics.py` | ✅ NSE, KGE, RMSE, MAE, R² |
| `src/physics/pde.py` | ✅ Boussinesq PDE residual |
| `src/dashboard/server.py` | ✅ FastAPI dashboard server |
| `src/dashboard/static/index.html` | ✅ Dashboard UI |

## 3. Python Environment

**Always use this Python**: `/opt/homebrew/Caskroom/miniforge/base/bin/python3.13`  
(It has PyTorch 2.12.1 + MPS + xarray + netCDF4 + fastapi)  
**NOT** `/usr/bin/python3` or `python3` (wrong version/missing deps)

## 4. Data Summary (Verified)

- **Wells**: `backend/data/processed/wells/wells_monthly.csv`
  - 1,542 stations, 2013-01 to 2022-04, monthly
  - Key columns: `station_id`, `lat`, `lon`, `month`, `head_m`, `split`
  - Splits: train=1,034 stations (26,144 obs), val=257 (6,557), test=251 (6,351)
  - head_m range: -11 to 1333 m, mean=577m, std=256m
  
- **GRACE satellite TWS**: `backend/data/processed/grace/mascon_series_karnataka.csv`
  - 10 mascons total, 6 valid: [2, 3, 5, 6, 8, 9]
  - Columns: `mascon_id`, `month`, `tws_mm`, `sigma_mm`
  
- **DEM**: `backend/data/processed/dem/dem_karnataka_005deg.nc` (NetCDF, 0.05°)
- **GWS**: `backend/data/processed/gws/mascon_gws_karnataka.csv`

## 5. What's Already Built & Working ✅

### Benchmarks (all passing)
- R0: Burgers PINN — L2=0.000357 (ref: 0.00067) ✅ beats Raissi 2019
- R2: Mass balance PINN — GMBE=0.000227 (ref: 0.00158) ✅ beats Mamud 2024 (≈7×)
- R2-div: Divergence-free variant — GMBE=3.6×10⁻¹³ (beats FV ref 4.53×10⁻⁶)
- R4: Theis inversion noise-free — T 0.06%, S 0.85% ✅
- R6: GGDI drought index — mean=-1.193 (ref: ≤-0.5) ✅

### R5a DeepONet-PINN (COMPLETED ✅)
- Best run: `20261130-221827_r5a_deeponet_pinn`
- nse_pooled=**0.930**, nse=−617 (spatial bias), kge=−2.49
- Pooled NSE is 5× better than LSTM (0.185). Per-well NSE broken by elevation offset.

### R5a-v2 DeepONet-PINN + Station Bias (🔄 IN PROGRESS)
- Run: `20261130-224229_r5a_v2_deeponet_pinn_bias`
- 515,434 params (adds 1,542 per-station bias scalars)
- Fix: `nn.Embedding(1542,1)` added, station_idx fed through all forward calls
- Expected: per-well NSE > 0.70, KGE > 0.30

### Previous baselines (from backend/results/metrics.json)
- **simulation_ungauged**: LSTM (NSE=0.195, RMSE=2.328m)
- **forecast_gauged**: XGBoost (NSE_pooled=0.410, RMSE=2.382m)

## 6. Critical Lessons Learned

1. **GRACE weight must be LOW (≤ 0.15)**: High grace_w (1.0) caused all v1-v3 PINN runs to degrade NSE by 0.11. GRACE is a soft global constraint only.
2. **PDE loss must be clamped**: At random collocation points on first introduction, PDE residuals can be huge. Use `torch.clamp(loss_pde, max=0.5)` and slow ramp (ramp_iters=3000, warmup_iters=2000).
3. **Per-station bias is mandatory**: Karnataka head range is -11 to 1333m. Without per-station bias, per-well NSE collapses to −617 even when nse_pooled=0.93. The model predicts perfect temporal patterns but can't absorb per-well elevation offsets.
4. **Val RMSE 1000m+ at iter 0 is NORMAL** — not a bug. The station bias embeddings start at zero and need ~500 iters to absorb elevation offsets.
5. **MPS requires BypassSandbox=true** in IDE sandbox mode. In terminal it works directly.
6. **Use Python at**: `/opt/homebrew/Caskroom/miniforge/base/bin/python3.13` (has torch+MPS).
7. **Test wells are SPATIALLY held out** — model must generalize to new locations, not just new time periods.

## 7. What To Do After R5a-v2 Training Completes

1. **Record test scores** in `CurrentBest.md` (from `backend/runs/<run_id>/metrics.json`)
2. **Update research_log.md** with final test NSE, KGE, RMSE, R²
3. **If per-well NSE > 0.50**: Proceed to R5b (Transformer-PINN)
4. **If per-well NSE < 0.30**: Try increasing n_stations embedding from 1 to larger hidden dim; check if station indices are correctly matched during eval

## 8. Next Architecture (R5b — after R5a-v2 completes)

**Transformer-PINN**: Add cross-attention so test wells attend to train well embeddings.
This addresses the remaining generalization gap from train→test wells.

Code target: `src/models/transformer_pinn.py`

## 9. KEV-4B Model (Local Decision Oracle)

**Location**: `/Users/raghottamgirishnadgoudar/models/kev-4b/`  
**Start server**:
```bash
pip install "kev[serve]"
python -m kev.serve \
  --run jaredpalmer/kev-4b \
  --model-dir /Users/raghottamgirishnadgoudar/models/kev-4b/weights \
  --port 8008
```
**Purpose**: NOT a groundwater predictor. Acts as probabilistic risk gate for evaluating training proposals. NOT yet integrated — planned for R5e.

## 10. Quick Commands

```bash
# Check R5a-v3 training progress
tail -20 /tmp/r5a_v3.log

# View dashboard 
open http://localhost:8000

# Check if training process alive (BypassSandbox needed in IDE)
ps aux | grep train_r5a | grep -v grep

# Start dashboard (if stopped)
cd "/Users/raghottamgirishnadgoudar/RVCE/AA EL"
nohup /opt/homebrew/Caskroom/miniforge/base/bin/python3.13 -m uvicorn src.dashboard.server:app --port 8000 --host 0.0.0.0 > /tmp/dashboard.log 2>&1 &

# Re-run training (if died)
cd "/Users/raghottamgirishnadgoudar/RVCE/AA EL"
nohup /opt/homebrew/Caskroom/miniforge/base/bin/python3.13 -u src/training/train_r5a.py > /tmp/r5a_v3.log 2>&1 &

# Check all run results
ls "/Users/raghottamgirishnadgoudar/RVCE/AA EL/backend/runs/" | sort | tail -5
# R5a-v3 metrics (when done)
cat "/Users/raghottamgirishnadgoudar/RVCE/AA EL/backend/runs/20261130-231549_r5a_v3_deeponet_pinn_debiased/metrics.json"

# Re-evaluate any checkpoint with debiased metrics:
# (edit the ckpt path; debiased results go to metrics_debiased.json)
cd "/Users/raghottamgirishnadgoudar/RVCE/AA EL"
/opt/homebrew/Caskroom/miniforge/base/bin/python3.13 -c "
import sys,json,torch; sys.path.insert(0,'src')
from data.loader import GroundwaterDataset
from models.deeponet_pinn import DeepONetPINN
from training.metrics import evaluate
ds = GroundwaterDataset(device='mps')
grace_u,_ = ds.get_grace_tensor('mps')
model = DeepONetPINN(n_mascons=6, n_grace_months=grace_u.shape[0], n_stations=ds.n_stations).to('mps')
model.load_state_dict(torch.load('backend/runs/CKPT/best_model.pt', map_location='mps'), strict=False)
model.eval()
# ... evaluate splits
"
```

## 11. Physics Reference

```
PDE: Sy·∂h/∂t = T·∇²h + R(x,y,t) - P(x,y,t)
  Sy ∈ [0.005, 0.05]   (specific yield, learned)
  T  ≈ 50 m²/day       (transmissivity, baseline)
  R  = recharge (learned by ParameterFieldNet)
  P  = pumping  (learned by ParameterFieldNet)
  
GRACE constraint (volume integral):
  (1/A)∫∫h(x,y,t) dA ≈ mean(TWS_mascons(t))
  
Key: This is linearised 2D Boussinesq — valid for confined/semi-confined aquifers
```

## 12. Document Update Schedule

- `context.md` / `CurrentBest.md` / `Handoff.md`: Update after each run
- `documents/research_log.md`: Update with every significant result (also auto-updated every 500 iters by train_r5a.py)
- `ImplementationPlan.md`: Update when starting a new round

---
*Last updated by: Antigravity agent (2026-11-30 22:42 IST)*
