# Skill ceiling, tree-based reference, and GRU / TCN encoders with physics

*Analysis only. No GRU/TCN model has been trained on the wells. All numbers below were produced by scripts run in this session
(scratch scripts: `ceiling.py`, `probe4.py`, `seqdiag.py`) or read from `reports/*.json`; the training runs are `backend/runs/*r6_*`.*

Task: `simulation_ungauged`, 251 spatially held-out test stations (6,351 rows), target `dh_m`.

## 1. Where the ceiling is

| Quantity | Value | How obtained |
|---|---|---|
| LSTM baseline (recomputed from `predictions_wells.csv`) | pooled NSE 0.185, median-station NSE 0.195, RMSE 2.328 m | independent recomputation |
| R6 PirateNet-PINN, PDE only, 5 seeds | pooled 0.207 ± 0.004, median 0.258 ± 0.015, RMSE 2.297 ± 0.006 | `reports/r6_pdeonly_multiseed.json` |
| R6 PirateNet-PINN, PDE + soft GRACE mass balance, 5 seeds | pooled 0.196 ± 0.005, median 0.243 ± 0.014, RMSE 2.312 ± 0.007 | `reports/r6_multiseed.json` |
| Tree ensemble (HistGBDT, 3 seeds, lat/lon/elev/month + local GRACE lags) | pooled 0.225, median 0.271, RMSE 2.271 | `probe4.py` (tuned on neither val nor test beyond 2 settings) |
| Oracle: per-station linear fit on the regional signal using the station's own test labels | pooled 0.212, median 0.256 | `probe2.py` (not deployable) |
| Oracle: month x basin mean from the test labels | pooled 0.291 | `ceiling.py` (not deployable) |
| **Reliability ceiling**: correlation of two wells at the *same coordinates* in the same month | r = 0.331 (608 pairs) | `ceiling.py` |

**Reading.** Two wells at the same location correlate only 0.33 month by month. If their noise is independent, the share
of variance that any model of location and time can ever explain is about 0.33, so **the practical ceiling for pooled NSE is
about 0.33**, and the real ceiling is lower because no model knows the latent signal exactly. Neighbour correlation falls
from 0.56 (nearest training well < 5 km) to 0.32 (10-20 km); the median test well is 18 km from the nearest training well, which
is why interpolation adds little. In addition, 73 rows (1.1 %) with |dh| > 8 m carry **38 % of the test sum of squares**,
so pooled NSE and RMSE are dominated by a few unpredictable points.

Where each model sits against that ceiling: LSTM 56 %, R6 63 % (PDE only), tree ensemble 68 %.
**The tree ensemble is still ahead of the PINN on pooled NSE (0.225 vs 0.207) and the gap is outside the seed spread of the PINN.**
The PINN's evidence of value is therefore physical consistency plus a significant win over the LSTM, not a win over trees.

Heterogeneity that trees capture and the PINN currently smooths: sharp regional/elevation interactions (axis-aligned splits)
and station-level offsets of the response amplitude. The coordinate-jitter regulariser (30 km) trades some of that for
robustness; a tree-style residual head would be the cheapest way to close the remaining ~0.02.

## 2. GRU / TCN: what the literature offers (web search, snippets only, not full-text verified)

* TCN vs LSTM for groundwater levels, 17 wells in Korea: TCN was reported 21-25 % better than LSTM at 1/3/6-month lead
  ([Water 2023](https://www.mdpi.com/2073-4441/15/23/4041)); a coastal-aquifer HESS study also reports higher R2 and shorter
  run time for TCN ([HESS 27, 83, 2023](https://hess.copernicus.org/articles/27/83/2023/hess-27-83-2023.pdf)).
* With only a few meteorological inputs, shallow NARX models beat LSTM/CNN when data are limited
  ([Wunsch et al., HESS 25, 1671, 2021](https://hess.copernicus.org/articles/25/1671/2021/)).
* A PINN embedded in a GRU for groundwater dynamics reportedly beats a linear-reservoir model and a plain GRU,
  especially at coarse time resolution ([EGU25-5434](https://meetingorganizer.copernicus.org/EGU25/EGU25-5434.html)).
* A physics-informed RNN built on reservoir transfer equations with data assimilation is reported ([arXiv 2603.25779](https://arxiv.org/abs/2603.25779)).
* I found **no** study that compares GRU, LSTM and TCN head-to-head for groundwater with few features, and no PINN-TCN head
  model. The claim "GRU works better than LSTM with few features" is therefore a hypothesis here, not established.
  Mechanistically it is plausible (a GRU has 3 gate blocks instead of 4, so fewer parameters per hidden unit) but it is not a theorem.

## 3. Cheap diagnostic on our data (not a training run of the real model)

Question: given GRACE windows, which temporal encoder best recovers the **regional well signal**? Targets: 181 region-month means
of training-station `dh_m` (6 mascon regions x months with >= 8 wells). Inputs: 12-month GRACE window + annual harmonics,
either the region's own mascon only (3 features/step) or all 6 mascons (8 features/step). Leave-one-year-out CV, 3 seeds,
hidden size 16, 250 Adam steps (untuned).

| Encoder | own mascon: LOYO R2 | all mascons: LOYO R2 |
|---|---|---|
| Ridge on flattened window | **0.565** | **0.575** |
| MLP | 0.008 ± 0.066 | 0.529 ± 0.011 |
| GRU | 0.233 ± 0.045 | 0.309 ± 0.041 |
| LSTM | 0.302 ± 0.032 | 0.277 ± 0.039 |
| TCN | -0.446 ± 0.082 | 0.361 ± 0.038 |

Findings: (a) **a linear map from GRACE beats every neural sequence encoder** at this sample size; (b) GRU is *not* better than
LSTM with one feature here (0.23 vs 0.30), so the "GRU wins with few features" hypothesis is **not supported** by this test;
(c) TCN is unstable with one input channel and recovers with six; (d) all of this is data-limited (181 samples), and the
regional signal alone explains only ~5 % of station-level variance (ridge: pooled NSE 0.05 on test stations), consistent with
section 1. Promising direction: low-capacity temporal encoders with strong priors, not deeper recurrence.

## 4. How GRU / TCN could meet the physics at prediction time (design, untested)

1. **Encode-then-interpolate branch.** Run a GRU/TCN over the causal GRACE window at the 85 monthly nodes, then interpolate
   the embeddings with the C2 quintic scheme already used for DEM/GRACE. The PDE autograd then differentiates through `t`
   exactly as today (a recurrent net itself cannot be differentiated w.r.t. a continuous `t`).
2. **Physics-structured recurrent cell.** Make the hidden state the storage anomaly `dh`; the cell update is the discretised
   balance `dh_{t+1} = dh_t + [R(g_t) - P(g_t) + E]/Sy` with `R >= 0`, `P >= 0` produced by gates; the PDE residual becomes a
   per-step consistency term, and GRACE enters as forcing instead of as a loss (which we found costs skill).
3. **Forecast roll-out.** For `forecast_gauged`, unroll the cell from the issue date using only GRACE up to the issue date
   (causal) and penalise the PDE residual along the whole roll-out; compare against the frozen-GRACE field model.
4. **Where it could add value over the present model:** lead-lag structure (response of wells to GRACE at 45-180 d lags is
   currently hand-set), and forecasting. Where it will not: pooled station-level skill, which is capped by section 1.

## 5. Physics-informed evaluation metrics (implemented in `src/physics/metrics.py`, tested in `tests/test_suite_j_physics_metrics.py`)

| ID | Metric | Pass rule used in the suite |
|---|---|---|
| P1 | PDE residual RMS, non-dimensionalised by 0.1 mm/day | < 1.0 |
| P2 | Fraction of storage flux explained by the physical `R - P` part (rest = discrepancy `E`) | reported |
| P3 | GRACE consistency in water depth: corr(eta*S, GWS), amplitude ratio, RMSE [mm] | corr reported, finite |
| P4 | Annual water-balance closure: cumulative `Sy*dh/dt` vs cumulative source, relative error | reported |
| P5 | Monsoon / dry-season recharge ratio (Jun-Sep vs Feb-May) | > 1.5 |
| P6 | Specific-yield plausibility (range and spatial mean) | 0.005-0.05 / 0.008-0.045 |
| P7 | Physics-consistent skill: temporal-anomaly NSE | > 0.195 |
| P8 | Storage-change consistency: NSE of month-to-month `Sy*dh` against GRACE `dGWS` at mascon scale | reported |
