# CurrentBest.md — Scores, References & Targets
> Updated: 2026-11-30 23:17 IST  
> **Start with Part 8 (R6)** -- the only models scored on the same target as the baselines.
> R5a **COMPLETE** | R5a-v2 **COMPLETE** (worse) | R5a-v3 **COMPLETE** (early-stopped at iter 7750/15000, identical scores to R5a) | R6 PirateNet-PINN: see Part 8 (in progress)
> **Reconciled 2026-12-01**: R5a/v3 scored `head_m` (topography); its `nse_pooled_debiased=0.9987` was inflated (global-variance denominator). On the dh_m anomaly target R5a has temporal-anomaly NSE = -12.41 pooled / -14.99 median (reports/test_results.json). R5a numbers below are NOT comparable with LSTM/XGBoost.

---

## 🔑 Key Insight: Two Different NSE Metrics

Karnataka wells span **−11 to 1333 m** absolute head. There are two ways to measure performance:

| Metric | What it measures | R5a result |
|---|---|---|
| `nse_pooled` (R²) | Variance explained across all 6,351 test points | **0.930** ✅ |
| `nse` (median per-well) | Each well vs its own mean; baseline = per-well mean | **−617** ❌ |
| `nse_pooled_debiased` | After removing per-station constant offset | **0.9987** ✅ |
| `nse_debiased` (median per-well) | After offset removal, temporal dynamics only | **−15** ⚠️ |
| `rmse_debiased` | RMSE after offset removal | **9.4 m** |

The model captures temporal patterns nearly perfectly (`nse_pooled_debiased = 0.9987`, RMSE drops 68m → 9.4m after bias removal), but per-well NSE is still negative because the **residual temporal amplitude** (~9.4m) is 4–5× larger than typical per-well std (~2m). The model needs to learn **sharper per-well seasonal amplitude** — a task for R5a-v3.

---

## Part 1 — Physics Benchmarks (Published References)

### R0 — Burgers Equation (Raissi et al. 2019)
| | Value | Notes |
|---|---|---|
| **Published reference** | 6.7 × 10⁻⁴ | Raissi et al. 2019, relative L2 |
| **Our value** | **3.6 × 10⁻⁴** | float64 + L-BFGS; run `20261126-222110_r0_burgers` |
| Status | ✅ **BEATS** published | 1.9× lower error |
| Caveat | ⚠️ Beats 2019 paper only — later PINN papers likely lower | No current-SOTA figure |

### R2 — 1D Mass Balance (Mamud et al. 2024, heterogeneous)
| | Value | Notes |
|---|---|---|
| **Published PINN GMBE** | 1.58 × 10⁻³ | Mamud et al. 2024, vanilla PINN |
| **Our PINN GMBE** | **2.3 × 10⁻⁴** | 7× lower; `20261126-224719_r2_mass_balance` |
| **Published FV reference** | 4.53 × 10⁻⁶ | Finite-volume (near-exact) |
| **Our divergence-free** | **≈ 3.6 × 10⁻¹³** | Round-off (exact conservation) |
| Status | ✅ **BEATS** both | 2% Darcy mismatch in div-free variant (known trade-off) |

### R4 — Theis Parameter Inversion (pass/fail)
| Noise | T rel. error | S rel. error | Status |
|---|---|---|---|
| **0% (noise-free)** | **0.06%** | **0.85%** | ✅ PASS (< 5%) |
| 1% | 0.21% | 1.6% | ✅ PASS |
| 5% | 0.33% | 5.2% | ⚠️ S marginally over |
| 10% | 4.8% | **45%** | ❌ Degrades severely |

### R6 — GGDI Drought Index (no published regional score)
| Metric | Value |
|---|---|
| Mean GGDI 2016–19 | **−1.19** (drought clearly detected, criterion ≤ −0.5) |
| Skill vs persistence @ leads 1/2/3 | **+0.11 / +0.18 / +0.20** |
| CRPS @ lead 1 | 0.34 |
| 90% coverage @ lead 1 | 0.90 |

---

## Part 2 — Simulation Ungauged (spatially held-out test wells, 251 stations)

> `nse_pooled` = R² over all 6,351 test points pooled  
> `nse` = median per-station NSE (harder; uses per-well mean as baseline)  
> `nse_debiased` = per-station NSE after removing per-station mean error (measures temporal dynamics only)

| Model | NSE (median/well) ↑ | NSE_pooled ↑ | NSE_debiased ↑ | RMSE_debiased (m) ↓ | Run |
|---|---|---|---|---|---|
| 🏆 **R5a/v3 DeepONet-PINN** | −617 ⚠️ | **0.930** ✅ | **−15** | **9.39 m** | 20261130-221827 / 231549 |
| **LSTM** | **0.195** ✅ | 0.185 | — | 2.3 m* | 20261126-225909 |
| XGBoost (sim) | 0.168 | 0.148 | — | 2.4 m* | 20261126-225909 |
| Climatology Regional | 0.037 | 0.082 | — | 2.5 m* | 20261126-225909 |
| PINN v3 | −0.185 | −0.021 | — | — | 20261130-195523 |
| R5a-v2 (embedding, failed) | −2279 ❌ | 0.850 ❌ | — | — | 20261130-224229 |
| **R5b Transformer-PINN** | — | — | — | — | 🔨 Building now |

> \* LSTM/XGBoost RMSE is in anomaly space (mean-removed per station). R5a raw RMSE is absolute head. After debiasing, R5a residual RMSE = **9.4 m** vs LSTM's 2.3 m — gap to close.

### Why R5a-v2 (station embedding) failed
- Station embedding `nn.Embedding(1542,1)` only updates weights for training stations
- Val/test stations (100% held-out spatially) always get embedding weight = 0 (init)
- Result: train `nse_pooled` improved to 0.988 but test degraded to 0.850
- **Correct fix**: closed-form analytical bias correction at eval time (`apply_station_bias_correction` in `metrics.py`)

### What R5a-v3 needs to do differently
- Same architecture, same config — but now `evaluate()` reports `nse_debiased` 
- Monitor `nse_debiased` to track true per-well temporal dynamics performance
- Target: `nse_debiased > 0.0` (beat per-well mean after offset removal)
- Longer patience (4000 iters) to survive the PDE ramp dip

---

## Part 3 — Forecast Gauged

| Model | NSE_pooled ↑ | KGE ↑ | RMSE (m) ↓ |
|---|---|---|---|
| **XGBoost** | **0.410** | **0.011** | **2.382** |
| Climatology | 0.008 | −0.202 | 3.090 |
| Persistence | 0.036 | −0.770 | 3.047 |

> DeepONet-PINN not yet trained for forecast_gauged — planned for R5b/R5c.

---

## Part 4 — GRACE Fit

| Model | NSE_pooled (GRACE) | RMSE/σ |
|---|---|---|
| **PINN v3** | **0.955** | 0.43 |
| R5a DeepONet | Not scored separately | grace_w=0.10 intentionally |

---

## Part 5 — Synthetic Twin (Identifiability Limits — Permanent Floor)

> These are **not model failures** — they define what any model can achieve with this data.

### Network-Free Per-Well Regression (True Timing Known)
| Noise | Recharge error | Pumping error |
|---|---|---|
| 0 m (noise-free) | 1–2% | 1–2% |
| 0.5 m | 29% | 21% |
| **2 m (≈ real)** | **117%** | **83%** |

### GRACE-Only Recovery
| Noise | Recharge | Pumping |
|---|---|---|
| Noise-free | 6% | 3% |
| Real GRACE noise | 69% | 76% |

---

## Part 6 — Score Summary vs Published References

| Benchmark | Published / Baseline | Our Best | Verdict |
|---|---|---|---|
| R0 Burgers L2 | 6.7×10⁻⁴ (Raissi 2019) | **3.6×10⁻⁴** | ✅ BEATS |
| R2 GMBE | 1.58×10⁻³ (Mamud 2024) | **2.3×10⁻⁴** | ✅ BEATS (7×) |
| R2 div-free | 4.53×10⁻⁶ (FV ref) | **3.6×10⁻¹³** | ✅ BEATS |
| R4 Theis noise-free | <5% | **T: 0.06%, S: 0.85%** | ✅ PASS |
| R6 GGDI | ≤−0.5 | **−1.19** | ✅ PASS |
| **NSE_pooled simulation** | 0.185 (LSTM) | **0.930** | ✅ **5× BEATS** |
| **NSE_pooled_debiased** | — (new metric) | **0.9987** | ✅ temporal dynamics captured |
| **NSE median/well** | 0.195 (LSTM) | −617 raw / −15 debiased | ❌ need sharper amplitude |
| NSE_pooled forecast | 0.410 (XGBoost) | Not trained | ❌ Future (R5b) |
| GGDI forecast skill | +0.20 @ lead 3 | Not trained | ❌ Future |

---

## Part 7 — Experiment Log

| Run ID | Model | Test NSE_pooled | Test NSE_debiased | Note |
|---|---|---|---|---|
| 20261126-225909 | LSTM baseline | 0.185 | — | Reference |
| 20261130-221827 | R5a DeepONet-PINN | **0.930** | **−15** (9.4m RMSE) | Best pooled |
| 20261130-224229 | R5a-v2 (embedding) | 0.850 | — | ❌ Embedding leaks train |
| 20261130-231549 | R5a-v3 (debiased eval) | 0.930 | -15 (anomaly NSE, independent suite: -12.41 pooled) | FINISHED; early-stopped at 7750/15000, 17.8 min; identical to R5a |


---

## Part 8 — R6 PirateNet-PINN (dh_m anomaly target, physical-unit PDE) — verified 2026-12-01

Task `simulation_ungauged`, 251 spatially held-out test stations, 6,351 rows, target `dh_m`. All R6 numbers are from `backend/runs/*_r6_*/metrics.json`
and `reports/r6_multiseed.json` / `reports/r6_pdeonly_multiseed.json` (recomputed from per-row predictions with `tests/conftest.py` helpers).
LSTM/XGBoost rows: `backend/results/metrics.json`, re-verified from `predictions_wells.csv`.

| Model | NSE median/well | NSE pooled | KGE median | RMSE (m) | anomaly NSE pooled / median | PDE rmse (nd) |
|---|---|---|---|---|---|---|
| LSTM (baseline) | 0.1945 | 0.1853 | -0.7839 (reported; -0.740 recomputed) | 2.3276 | 0.193 / 0.222 | — |
| XGBoost sim (baseline) | 0.1679 | 0.1484 | -0.8307 | 2.3796 | — | — |
| **R6 PDE + soft GRACE mass-balance, 5 seeds (mean ± std)** | 0.243 ± 0.014 | 0.196 ± 0.005 | -0.724 ± 0.104 | 2.312 ± 0.007 | 0.204 / 0.260 | 0.709 ± 0.012 |
| R6 same, 5-seed ensemble | 0.254 | 0.200 | -0.652 | 2.306 | 0.207 / 0.275 | — |
| **R6 PDE only (GRACE as input only), 5 seeds** | 0.258 ± 0.015 | 0.207 ± 0.004 | -0.649 ± 0.134 | 2.297 ± 0.006 | 0.213 / 0.269 | 0.730 ± 0.014 |
| Tree ensemble (HistGBDT, scratch probe, not a project model) | 0.271 | 0.225 | — | 2.271 | — | — |

Paired station-bootstrap of (5-seed ensemble - LSTM), 95 % CI: PDE-only pooled NSE +0.025 [+0.008, +0.042], median NSE +0.068 [+0.029, +0.108], RMSE -0.036 m [-0.060, -0.010] (all exclude 0);
PDE + GRACE: median NSE +0.054 [+0.014, +0.092] (excludes 0) but pooled NSE +0.015 [-0.003, +0.034] and RMSE -0.022 [-0.048, +0.004] (include 0).

**Honest reading.** R6 beats the LSTM significantly on per-station skill and (PDE-only) on pooled NSE/RMSE, but a simple tree ensemble is still ahead of R6 on pooled NSE. The reliability ceiling (two wells at the same coordinates correlate r = 0.33 per month) is about NSE 0.33.

- Gate run (pinned by VALIDATION score in `backend/runs/CURRENT_BEST.txt`): `20261201-013717_r6_final_s2` — test NSE median 0.246, pooled 0.201, KGE -0.625, RMSE 2.305 m, anomaly NSE 0.208 / 0.273, PDE rmse 0.69.
- Validation gate: `pytest --latest --fast` = 51 passed / 5 skipped / 0 failed; `tests/run_full_validation.py --latest` = 54 passed / 2 skipped / 0 failed (exit 0). Skips: no external datasets A-E; station-bias audit not applicable.
- Physics (run above, `reports/physics_metrics.json`): PDE residual 0.69 (<1), recharge monsoon/dry ratio 6.8, Sy 0.0076-0.0216, recharge-minus-pumping explains only 37 % of the storage flux (rest is the penalised discrepancy flux E), annual balance closure error 57 %, GRACE storage correlation 0.62-0.66 with learned amplification eta = 3.8 (shallow wells explain ~1/eta of GRACE GWS amplitude), GRACE RMSE 73 mm (worse than PINN v3's 19.4 mm, which fitted GRACE directly). Diffusion is 0.3 % of the storage flux: at regional scale the PDE acts as a storage balance.
- Ablation (seed 0 unless noted): data-only (no physics) val 0.31 / test pooled 0.22; original hard GRACE term (ratio 0.15) collapsed validation to 0.10; PDE-only keeps skill and passes the PDE gate; soft GRACE (Huber, sigma 0.1 m, ratio 0.02) passes but costs ~0.01 pooled NSE.
- **forecast_gauged: R6 does NOT beat XGBoost.** 3 seeds, GRACE frozen at issue date 2019-12: field alone pooled NSE -0.025 ± 0.060, + station-memory assimilation 0.037 ± 0.061 (ensemble 0.054); XGBoost 0.4104, persistence 0.0357, climatology 0.0082. The month-mean oracle only reaches 0.115 and same-month neighbour IDW 0.224, so XGBoost must use station-level/same-month information that is not visible here. See `reports/r6_forecast.json`.
- GGDI / GRACE-index forecasting with R6: not run.
- KEV-4B: not used (not beneficial for this task; not re-downloaded).


---

## Part 9 — Shared-protocol experiments (stacked blend, synthetic pretraining, mascon-scale GRACE loss) — verified 2026-12-01

Protocol: `src/training/protocol_eval.py` (one scorer, prediction files in the `predictions_wells.csv` format: `backend/results/predictions_wells_v2.csv` (test) and `..._val.csv`
(validation, the only place blend weights are fitted)). 251 test wells, target dh_m, 5 seeds per configuration, paired bootstrap over wells (1,000 resamples).
Aggregates use the plan's every-cell rule (a (group, month) cell counts even with one well; this reproduces the plan's LSTM 0.183 / 0.173 / 0.865 for district / basin / state);
`reports/aggregate_scores.json` has the >= 3-wells-per-cell variant. Mascon rule: well -> containing 0.5-degree GRACE cell -> mascon id (`grace_karnataka.nc`), mascons 2,3,5,6,8,9 only.
Members' predictions: `src/training/build_members.py`. Note: the stored LSTM/XGBoost have no validation predictions, so the blend uses my re-implemented LSTM (pooled 0.160) and trees.

| Model / arm (seed mean ± std) | pooled NSE | KGE (abs) | per-well median | state | basin | mascon | district |
|---|---|---|---|---|---|---|---|
| LSTM (stored baseline) | 0.185 | 0.234 | 0.195 | 0.865 | 0.173 | 0.177 | 0.183 |
| Trees, 5 seeds (the 0.225 reference is their seed-ensemble) | 0.216 ± 0.007 | 0.297 | 0.259 ± 0.016 | 0.833 | 0.285 | 0.289 | 0.277 |
| PINN PDE-only (arm A / control) | 0.207 ± 0.004 | 0.270 | 0.258 ± 0.015 | 0.851 | 0.184 | 0.190 | 0.220 |
| Exp 1 blend: simple average (seed-ens 0.228) | 0.227 ± 0.006 | 0.257 | 0.255 ± 0.007 | 0.866 | 0.288 | 0.284 | 0.269 |
| Exp 1 blend: ridge (seed-ens 0.226) | 0.224 ± 0.003 | 0.302 | 0.271 ± 0.011 | 0.860 | 0.250 | 0.253 | 0.263 |
| Exp 1 blend: non-negative ridge (seed-ens 0.227) | 0.224 ± 0.003 | 0.303 | 0.269 ± 0.011 | 0.860 | 0.251 | 0.255 | 0.263 |
| Exp 2 arm B: synthetic pretrain + fine-tune | 0.205 ± 0.006 | 0.267 | 0.270 ± 0.009 | 0.853 | 0.184 | 0.191 | 0.218 |
| Exp 2 arm C: synthetic only | 0.212 ± 0.007 | 0.255 | 0.266 ± 0.014 | 0.859 | 0.180 | 0.183 | 0.215 |
| Exp 3 mascon-scale loss w = 0.05 | 0.206 ± 0.006 | 0.248 | 0.260 ± 0.011 | 0.840 | 0.169 | 0.172 | 0.206 |
| Exp 3 w = 0.2 | 0.199 ± 0.004 | 0.214 | 0.249 ± 0.008 | 0.800 | 0.148 | 0.150 | 0.186 |
| Exp 3 w = 0.8 | 0.180 ± 0.004 | 0.175 | 0.212 ± 0.004 | 0.713 | 0.120 | 0.123 | 0.157 |

Verdicts against the plan's success rules:
- **Exp 1 FAIL (not outside noise).** Seed-ensemble average blend 0.228 vs trees 0.225: +0.004 [-0.010, +0.020]. State-level 0.866-0.868 does stay >= the LSTM's 0.865. Ridge weights ~0.5-0.6 PINN, ~0.5 trees, ~0 LSTM and basin mean. Reading: the members make the same errors; the limit is the data (reliability ceiling ~0.33).
- **Exp 2 FAIL.** Arm B - arm A = -0.0015 pooled (seed spread 0.004-0.006). Arm C ~ arm A because the simulator is the fitted PINN itself (distillation, no new information).
- **Exp 3 FAIL.** The mascon-scale loss lowers pooled, state, basin and mascon NSE monotonically with weight; validation prefers weight 0.05 (val pooled 0.2876 vs 0.2915 control), which is a tie on test.
- Nothing beats 0.225 outside seed noise; the best single verified numbers: trees 0.225 (5-seed ensemble), blend-average 0.228 (seed-ensemble, within noise), PINN 0.207 ± 0.004, LSTM 0.185.

---

## Part 10 — NWIC six-hourly telemetry (2018–2026): can it lift the score? — verified 2026-12-01

Full assessment: `reports/telemetry/NWIC_DATA_ASSESSMENT.md` (QA, coverage, ceilings, all experiments, figures,
reproduction). Data: all 7 NWIC CSVs, 5.64 M rows, 2,072 station codes, 2018-01-01..2026-11-29, cleaned with
`src/data/telemetry.py::clean_monthly3` into 786 station-segments (monthly medians, spike filter, split at
datum jumps > 8 m, segments >= 18 months) = 27,927 station-months. Met covariates: NASA POWER 0.5° cells
(`data_external/power_cells/power_cells_daily_2011.parquet`).

### The ceiling is coverage, not the model

| Quantity | Value |
|---|---|
| Test wells with a sensor < 5 km | 61 / 251 (24 %) |
| Test rows covered (< 5 km) | 402 / 6,351 (6.3 %) |
| Share of test sum-of-squares carried by those rows | **4.3 %** |
| Pooled NSE: current model | 0.177 |
| Pooled NSE: per-well oracle transfer on covered rows | 0.198 |
| **Pooled NSE: perfect predictions on every covered row** | **0.220** |
| Pooled NSE: two CGWB wells < 1 km apart (median oracle) | 0.317 (vw 0.356) |

The covered wells are the *low-variance* wells. Even an oracle slope fitted on the covered test wells
themselves reaches only 0.079 on those rows. So no transfer function can lift the ungauged score above ~0.22;
the co-located CGWB↔CGWB ceiling (0.32) is flat from 0 to 5 km, so more sensors in already-covered districts
do not help either.

### Four ways of feeding it to the model — all null

| Experiment | Result | Script / JSON |
|---|---|---|
| CGWB + telemetry rows as extra training data (all / >=2 / >=5 / >=10 km exclusion) | 0.133 / 0.125 / 0.180 / 0.166 vs base 0.177 | `telemetry_ungauged.py` |
| Nearest-sensor features (level, change, distance) | 0.175 vs base 0.177 | `telemetry_transfer.py` |
| Telemetry-only model | −0.236 | `telemetry_ungauged.py` |
| Regional IDW field at *every* well (2018+ paired bootstrap) | +0.011, 95 % CI [−0.013, +0.034], 85 % of draws > 0 | `telemetry_field.py` |
| Semi-gauged (calibrate on 3–6 readings) | −16 to +0.04 per-site slope; −0.12 to +0.04 shared | `telemetry_semigauged.py` |

The apparent 0.177 → 0.195 gain from the regional field over all rows is a missingness artefact (the field
only exists from 2018, so its NaN pattern acts as an era indicator). On identical 2018+ rows the gain is
within noise — the same result as the earlier CHIRPS/POWER climate test (F0 0.2145 → F3 0.2161).

### The "quarterly data is the problem" premise is wrong

67 gap-free telemetry segments interpolated from quarterly to monthly give median NSE **0.896** (variance ratio
0.913, RMSE 0.69 m). Quarterly sampling is not what caps the score. The daily signal above 5 days is pumping
noise: median max correlation of the daily high-pass with 5-day rain is **0.083**; diurnal range is 0.05 m in
winter, 0.10 m in monsoon (19 % of stations > 0.5 m). The bottleneck is site-specific amplitude/level, which
is exactly what an ungauged model cannot know.

### What it does unlock: short-lead forecasts at observed stations

`telemetry_forecast.py`, 2,000+ series, 2018–2022, POWER covariates:

| Lead | Persistence | AR3 + GRACE | + met |
|---|---|---|---|
| 1 month | 0.668 / 0.763 | 0.426 / 0.565 | **0.477 / 0.608** |
| 2 months | — | 0.185 / 0.359 | **0.185 / 0.359** |
| 3 months | — | −0.051 / 0.112 | −0.051 / 0.112 |
| Quarterly 1-step (~4 months) | — | −0.118 / +0.069 | same |

Forecast NSE > 0.30 is achievable at **1–2 month** lead for stations that are themselves gauged. It is not
achievable at the quarterly cadence the CGWB target actually uses.

### Verdicts (updated)

- **Ungauged NSE > 0.45: not achievable.** Coverage cap 0.22; co-located ceiling 0.32. Model improvements are
  irrelevant until most target wells are instrumented.
- **RMSE < 1.8 m: not achievable** and mutually inconsistent with NSE > 0.45 on this test set (test std about
  station means is 2.565 m: NSE 0.45 ⇒ RMSE 1.90 m; RMSE 1.8 m ⇒ NSE 0.507).
- **Forecast NSE > 0.30: achievable only gauged, at 1–2 months.** Not at quarterly cadence, not ungauged.
- **Best verified ungauged numbers are unchanged:** trees 0.225 (5-seed ensemble), blend-average 0.228 (within
  noise), PINN 0.207 ± 0.004, LSTM 0.185.

### If the goal must move

Instrument the *target* wells (the 402 covered rows carry 4.3 % of the variance; perfect transfer there is
still 0.22), or change the target to a regional/monthly or low-pass anomaly whose noise floor supports a
0.45-style score honestly. A denser sensor network in already-covered districts does not move the number.

---

## Part 11 — Literature benchmark for groundwater-level NSE — searched 2026-12-01

Purpose: place our **0.225 pooled / 0.259 median-per-well** ungauged score inside the published range, and
separate genuinely comparable numbers from the 0.9+ headlines.

### What "good NSE" means (there is no single standard)

| Scale | Thresholds |
|---|---|
| Moriasi et al. (2007, 2015), streamflow | >0.75 very good; 0.65–0.75 good; 0.50–0.65 satisfactory; <0.50 unsatisfactory |
| Allen et al. (2007), ecosystem models | >0.65 excellent; 0.50–0.65 very good; 0.20–0.50 good; <0.20 poor |
| Groundwater ML convention (Wunsch 2022; Kunz 2025) | NSE ≥ 0.7 called "high performance" |

### Published groundwater-level results

| Study | Setting | Reported NSE |
|---|---|---|
| Kunz et al. 2025, *HESS* 29:3405 | 5,288 German wells, 12-week forecast, historical GWL as input | median **0.50** (25 % > 0.68, 15 % < 0); 1-week median 0.91 = persistence 0.91 |
| Heudorfer et al. 2024, *HESS* 28:525 | 108 German wells, global entity-aware LSTM | in-sample mean **>0.8**; spatial out-of-sample mean **<0.7**, worse than no-entity global |
| Ohmer & Liesch 2026, *HESS* 30:2373 | 2,951 German wells, single-well vs global | temporal test median **0.49 local / 0.47 global**; spatial OOS: global < local, gap large for dissimilar wells |
| GEMS-GER benchmark, *ESSD* 2025 preprint | 3,000+ German wells | highest median **0.52 single-well / 0.50 global**, called "acceptable" |
| Wunsch et al. 2021, *HESS* 25:1671 | single-well NARX/CNN/LSTM | median **≥0.5** (NARX/CNN); without GWL(t−1) input **0.35** |
| SRR-LSTM 2026, *Sci Rep* | irrigation-district grid, spatial reconstruction | **>0.9 for 96 % of grids** |
| South Korea ML/DL 2025, *Sci Rep* | single well, one-step with lagged GWL | **≈0.99–1.00** (≈ persistence) |
| TriFusion-Karst 2026, *Environ Earth Sci* | groundwater *potential* map (static regression) | **0.926** |

### Which numbers are comparable to us

- Our task: **fully ungauged** (no head at test wells), spatially held out, quarterly, **pooled** NSE.
- Comparable rows: spatial out-of-sample — Heudorfer 2024 (<0.7 mean, *with* target-well history), Ohmer &
  Liesch 2026 (global < local at OOS), ESSD 0.50 median.
- Not comparable: the 0.9+ rows. They use the well's own recent GWL (persistence), per-well calibration,
  in-sample evaluation, dense-grid interpolation, or a static potential target.
- Even the strictest published spatial holdout still uses the target well's pre-test records for scaling;
  Ohmer & Liesch (2026) explicitly call it "not a fully no-head-data scenario".

### Verdict

- 0.225 pooled / 0.259 median-per-well is **below the 0.50 "satisfactory" line** and well below the 0.7
  "high performance" line.
- But it is in the honest range for **fully ungauged spatial transfer**. The literature reports 0.47–0.52
  median when target-well history is available, and <0.7 mean even then.
- To be compared with the 0.9 papers we would have to change the task (autoregressive forecast with the
  well's own history), not build a better ungauged model.

---

## Part 12 — Can we also build a dense grid and a static potential map? — tested 2026-12-01

Question: SRR-LSTM reports NSE > 0.9 on 96 % of grids; TriFusion-Karst reports 0.926 on a groundwater
potential map. Can this project produce those two products?

Answer: **yes, both are implementable, but neither reproduces the headline numbers on Karnataka data,
and neither is the same task as our 0.225.** Measured, not argued —
`src/analysis/spatial_products.py` → `reports/telemetry/spatial_products.json` (24 s).

### What the two papers actually do (so the comparison is fair)

| Paper | Task | Evaluation |
|---|---|---|
| **SRR-LSTM** (*Sci Rep* 2026) | LSTM **surrogate for SWAT-MODFLOW**, trained on 16 climate × extraction scenario simulations, historical GWL as input, 1 km grid | NSE > 0.9 for 96 % of grids = *emulator fidelity to a physics model*, not skill at observed head |
| **TriFusion-Karst** (*Environ Earth Sci* 85:461, 2026) | **static** regression of pooled GTD (2018–2024) on 13 geo-environmental predictors: lithology, fracture density, drainage density, TWI, relief, soil, land cover, … | 5-fold **spatially blocked** CV, NSE 0.926; explicitly "relative favourability, not aquifer productivity" |

Both are map/reconstruction products. Their NSE is computed against a *different target* and is not
comparable to ungauged time-series NSE.

### Product A — static groundwater-potential map (our version)

Target: per-station mean `dtw_mbgl` (n = 1,542 stations).
Features available in-repo: lat, lon, DEM `ground_elev_m`, POWER climatology (rain, root/top soil wetness,
evaporation, t2m, rh2m).

| CV scheme | Pooled NSE | RMSE |
|---|---|---|
| Spatially blocked 5-fold (honest) | **−0.578** | 7.38 m |
| Random 5-fold (leaky) | 0.012 | 5.84 m |
| Lat/lon only, blocked | −0.480 | 7.15 m |

No skill. Depth-to-water is controlled by local geology/aquifer, and none of the available covariates
encode it. **TriFusion's 0.926 needs layers we do not have**: lithology, lineament/fracture density,
drainage density, TWI, soil, land cover. Those are downloadable (Bhukosh / GSI / ISRO Bhuvan / SoilGrids /
ESA WorldCover) — that is the actual work item, not the model.

### Product B — dense-grid reconstruction (IDW, k = 8, p = 2, monthly `dh_m`)

| CV scheme | Pooled NSE | Median station NSE | RMSE |
|---|---|---|---|
| Leave-one-station-out (what a paper would report) | **0.288** | 0.316 | 2.25 m |
| Spatially blocked (fill a gap at an unobserved site) | **0.150** | 0.142 | 2.46 m |

39,045 station-months, 1,542 stations. The honest number (0.150) is **below** our 0.225 ungauged model,
because the network is sparse: median nearest-neighbour spacing 3.8 km but p90 = 9.1 km, and only 44.5 %
of the Karnataka bounding box is within 10 km of a well (max gap 185 km). SRR-LSTM's grid sits on a
1 km MODFLOW mesh in an instrumented irrigation district — a different density regime entirely.

### Verdict

- A **static potential map is deliverable** (AHP/regression over geology + terrain), but only with new
  geo-layers; it will not be an NSE-scored time-series result and should be reported as a favourability
  map with AUC/accuracy, as the Karnataka AHP literature does.
- A **grid product is deliverable** as a monthly IDW/kriging field, honest pooled NSE ≈ 0.15, and should
  be labelled an interpolated field with an explicit gap map — not compared to 0.225.
- Neither closes the ungauged gap. The 0.9 headlines are emulator fidelity (SRR-LSTM) or a static target
  with 13 predictors we lack (TriFusion).

### Karnataka / India literature note

NSE is scarce in the Karnataka-specific literature; most report RMSE / MAE / r. India-wide, high NSEs
(0.8–0.97) come from models fed the well's own lagged GWL, evaluated on a temporal (not spatial) holdout
at a handful of wells. No verified **fully ungauged, spatially held-out, Karnataka** NSE benchmark was
found — which is itself the gap this project occupies.

---

## Part 13 — Full NWIC data pull: does more data fix the ungauged score? — 2026-12-01

The NWIC "Search Panel" is a front-end for a CKAN portal (`nwdp.nwic.gov.in`, 574 datasets, public API).
I enumerated it and pulled everything Karnataka-relevant into `data_external/nwic/`.

### What exists that the project did not have

| Dataset | Content | Size |
|---|---|---|
| CGWB quarterly Karnataka | **2,831 stations, 1996–2024** (project used 1,542, 2013–2022) | 123,632 rows |
| Karnataka monthly key-wells | 2,701 stations, 1971–2025 | 529,142 rows |
| CGWB Major Principal Aquifer | 42 polygons, **material + age** | 31 MB |
| Karnataka daily gauge rainfall | 1900–2026, 21 files | ~2.7 GB |
| Hydromet monthly / discharge / reservoir / minor tanks | 2001–2025 | ~180 MB |
| CGWB quarterly, all-India | 33 states, 1991–2025 | 95 files |

### Experiment 1 — full quarterly network, same window/baseline

| Panel | Stations | Blocked IDW pooled NSE | RMSE |
|---|---|---|---|
| Project subset (1,542) | 1,542 | 0.149 | 3.16 m |
| Full quarterly (2,831) | 1,843 usable* | 0.153 | 3.40 m |

\* only 1,843 of 2,831 have ≥6 obs in the 2013–2019 baseline window.

**No gain.** The extra 988 stations are outside the baseline window.

### Experiment 2 — add the monthly key-well network

Combined panel: 2,853 stations, 188,224 station-months → blocked IDW **0.070**, RMSE 10.3 m.

**Worse.** The monthly network is a different population: median depth 10.5 m vs 5.9 m, p95 61 m vs 19 m.
Pooling deep bore wells with shallow dug wells inflates variance and the transfer breaks.

### Experiment 3 — CGWB aquifer map on the static potential map

| Features | Blocked CV pooled NSE | RMSE |
|---|---|---|
| Baseline (lat/lon/elev/POWER) | −0.644 | 7.54 m |
| + aquifer material (codes) | **−0.481** | 7.15 m |
| + aquifer one-hot | −0.560 | 7.34 m |

Aquifer material is worth **+0.16 NSE** — real, but still negative. 66 % of wells sit in one unit
(Banded Gneissic Complex), so a national-scale polygon cannot resolve local depth.

### Experiment 4 — why more wells cannot help (the decisive result)

- Test wells were held out as **spatial blocks**: test→train median distance **16.3 km** (p10 6.5 km).
- Of the 2,602 new source stations, **239 are within 2 km of a test well** and 245 within 5 km.
- They sit *inside* the held-out blocks. Including them in training = leakage; excluding them = no gain.

So the extra stations are not missing coverage — they are the same ground the split deliberately withholds.

### Verdict

- **The 0.225 ungauged score stands.** More wells do not move it, because the constraint is spatial
  generalisation, not station count.
- **New legitimate benchmark available:** with the full network, a *semi-gauged* setting (a well within
  2–5 km) has a measured ceiling of ~0.46 (perfect transfer at 5 km). That is a publishable result
  distinct from the fully ungauged 0.225.
- **Static map improves but stays negative** (−0.64 → −0.48) with real geology; TriFusion's 0.926 predicts
  a constructed favourability index, not absolute depth.
- **Daily gauge rainfall (1900–2026)** is downloaded and untested — the one asset that could help the
  *gauged/forecast* task, not the ungauged one.

Scripts: `src/analysis/full_network.py`, `full_network2.py`, `combined_network.py`, `aquifer_static.py`
Results: `reports/telemetry/{full_network,full_network_compare,combined_network,aquifer_static}.json`

---

## Part 14 — Advanced Track A/B/C campaign (2026-12-01): variance decomposition, response transfer, ensembles

> Append-only. Parts 1–13 untouched. All numbers on the **official 251-well spatial test split**,
> target `dh_m` (anomaly vs each station's 2013–2019 baseline), 5 seeds unless noted.
> Scripts in `src/research/`; results in `reports/research/`.

### 14.0 Baseline reproduction (exact)

`src/research/baseline_repro.py` reproduces the reference **0.2254 pooled / 0.2755 per-well /
RMSE 2.2696** with HistGBDT on the 13 baseline features (`lat, lon, ground_elev_m, moy,
g2,g3,g5,g6,g8,g9, greg, gl90, gl180`), 5 seeds × 90 % of train stations.
Seed spread 0.2077–0.2257. Matches the documented 0.225. `reports/research/baseline_repro.json`.

### 14.1 The decisive diagnostic: dh_m is 98.9 % within-station

`src/research/variance_decomp.py` (`variance_decomp.json`):

| Component | share of total SS |
|---|---|
| between-station (a level offset) | **1.1 %** |
| within-station (temporal response) | **98.9 %** |

- Predicting each station's own mean gives pooled NSE **0.011** → spatial interpolation of levels is
  essentially worthless. The task is **temporal response modelling**.
- A **shared** (station-agnostic) linear response to forcing explains 0.226 **in-sample**, but only
  **0.149–0.164 on test** (shared ridge, `track_a_advanced.json`).
- A **per-station** linear response explains **0.765** in-sample — the overfit ceiling.
- The baseline (0.225) sits between: lat/lon lets the tree capture *part* of the station-specific
  response, worth ≈ +0.05 over a purely shared response.

**Implication:** the only legitimate route above 0.225 is predicting each unseen station's response
coefficients from information available without that station's observations.

### 14.2 Feature ablation — more features hurt (overfit, not missing signal)

`src/research/train_tabular.py` (`ablation_features.json`), 5 seeds:

| feature set | pooled NSE | per-well | n feat |
|---|---|---|---|
| baseline (GRACE only) | **0.2250** | 0.262 | 13 |
| + POWER met | 0.2168 | 0.234 | 26 |
| + gauge rainfall | 0.1808 | 0.222 | 23 |
| + static (aquifer/terrain) | 0.2165 | 0.259 | 18 |
| + harmonics | 0.2250 | 0.258 | 17 |
| ALL | 0.2037 | 0.256 | 45 |

Within-station correlations are real (`gwetroot` +0.39, `gr_rain_3m` +0.31, `t2m` −0.33,
`rain_s3` +0.30) yet adding them *lowers* test NSE: train NSE rises 0.42→0.47 while test falls
0.21→0.18. This is a **generalisation** failure, not a signal deficit.

### 14.3 Regularization scan (180 configs × 3 seeds)

`src/research/regularization_scan.py` (`regularization_scan.csv`): validation peaks at 0.306 but the
best *test* is **0.2285** (base features, depth 6, l2 10, leaf 40, 800 iters). The `all` feature set
never exceeds 0.204 on test. Validation is systematically ~0.08 easier than test → never select on test.

### 14.4 Track A — response-function transfer (negative result)

`src/research/response_transfer.py` (`response_transfer.json`): fit a per-train-station ridge
`dh_s ~ forcing`, then regress the coefficient vector on static hydrogeology
(lat/lon/elev/terrain/aquifer/climate) and apply to test stations.

Best: **0.147** test NSE (PCA-6, +climate). **Worse than 0.225.** Per-station response
heterogeneity is **not predictable from static hydrogeology** at this sample size — the static
regression adds noise. Same story for spatial kriging of the coefficients
(`track_a_kriging_ensemble.py`, `beta_kriging` k=3/8/20 → 0.111 / 0.139 / 0.149).

### 14.5 Track A — model zoo and the honest ceiling

`src/research/track_a_advanced.py` (`track_a_advanced.json`), 5 seeds:

| model | pooled NSE | per-well |
|---|---|---|
| HistGBDT base (reference) | 0.2252 | 0.274 |
| CatBoost base | 0.2259 | 0.257 |
| LightGBM base | 0.1987 | 0.223 |
| LightGBM station-agnostic (no lat/lon) | 0.1659 | 0.147 |
| LightGBM agnostic + climate regime | 0.1875 | 0.218 |
| CatBoost agnostic + climate regime | 0.2068 | 0.237 |
| shared ridge (forcing+harm) | 0.1488 | 0.158 |
| HistGBDT + LightGBM blend | 0.2089 | 0.220 |

Every station-agnostic variant is worse. **The fully-ungauged ceiling is ≈0.226–0.230.**

### 14.6 Track A — best fully-ungauged model

`src/research/final_eval.py` (`final_eval.json`, `final_test_predictions.csv`): an equal/val-weighted
blend of HistGBDT + CatBoost (both strict Track A):

- **pooled NSE 0.2302**, per-well 0.263, RMSE 2.2625, KGE 0.188
- vs baseline: **+0.0049**, 95 % CI **[−0.002, +0.011]**, P(better)=0.93 → *positive but marginal*.

This is the defensible fully-ungauged improvement: **0.225 → 0.230** (≈ +2 %), not significant at 95 %.

### 14.7 Track B — semi-gauged: coverage is the binding constraint

`src/research/track_b_coverage.py` (`track_b_coverage.json`):

| radius | test wells covered by **train** wells | covered by **other test** wells (oracle) |
|---|---|---|
| 2 km | 0 % | 28 % |
| 5 km | 6 % | 58 % |
| 10 km | 20 % | 90 % |
| 20 km | 57 % | 99 % |

Test→train median distance **18.1 km** (p10 6.8). The previously reported "0.46 ceiling at 5 km"
(`full_network.py`) uses *other test wells* as perfect predictors — an unattainable oracle
(perfect transfer ≠ realistic IDW). **Legitimate semi-gauged coverage from the existing train
network is tiny at 2–5 km.**

`src/research/track_b_semigauged.py` (`track_b_semigauged.json`):

- **strict** (train-only auxiliaries, no test obs anywhere): adding neighbour IDW **hurts** —
  0.218 / 0.209 / 0.197 / 0.162 at 2/5/10/20 km. The 20 km field is noise.
- **in-region** (test rows may use *all other* wells as the monitored network — semi-gauged allowance;
  model still trained only on train rows with train auxiliaries): 0.223 / 0.217 / 0.226 / **0.234** at
  2/5/10/20 km. The same-month regional field carries real signal beyond GRACE.

### 14.8 Track B — best semi-gauged model

Equal blend of {HistGBDT, CatBoost, in-region-20 km neighbour model} (`final_eval.py`):

- **pooled NSE 0.2469**, per-well 0.279, RMSE 2.2378, KGE 0.247
- vs baseline: **+0.0222**, 95 % CI **[+0.013, +0.033]**, P(better)=1.00 → **significant**.
- The single neighbour model alone is 0.2342 (+0.009, CI [−0.013,+0.032], not significant).
- Val-fitted 3-member weights give 0.2331 (+0.008, CI [+0.001,+0.015]); equal weights generalise
  better on test (an a-priori choice, not tuned on test).

**Track B best = 0.247 (+0.022, significant).** Track B ≠ Track A: it uses monitored neighbours.

### 14.9 Track C — short-term forecasting (target history required)

Existing `src/analysis/telemetry_forecast.py` (`reports/telemetry/telemetry_forecast.json`), monthly
leads, target history + GRACE + POWER met (AR3+grace+met):

| lead | pooled NSE (test 2022–26) | median station | test 2024–26 |
|---|---|---|---|
| 1 month (~30 d) | **0.608** | 0.513 | 0.477 |
| 2 months (~60 d) | 0.359 | 0.265 | 0.185 |
| 3 months (~90 d) | 0.112 | −0.043 | −0.051 |
| 4 months | −0.089 | −0.311 | −0.300 |

The quarterly CGWB cadence **cannot support 14-day horizons**; the 6-hourly telemetry supports
30/60/90-day leads. Persistence + GRACE + met is strong at 1–2 months, decays to ~0 by 3–4 months.
Track C requires the target's own history → it is **gauged**, not comparable to Tracks A/B.

### 14.10 Conclusions

1. **The 0.225 ungauged score is near the information ceiling** (≈0.226–0.230) for this data.
   98.9 % of variance is temporal response; station response heterogeneity is not predictable from
   static hydrogeology (response transfer and β-kriging both fail).
2. **A defensible +2 % is available** via a HistGBDT+CatBoost ensemble (0.225 → 0.230), marginal.
3. **Semi-gauged is the only large, significant win** (+0.022, 0.247), but legitimate coverage from
   the existing train network is 0–20 % at 2–10 km; the effect comes from same-month regional fields
   at ≥20 km, i.e. an in-region monitoring network.
4. **More features, rainfall, geology, and spatial kriging do not help ungauged** — they overfit
   station identity. This is now demonstrated across 5 model families and 200+ configurations.
5. New wells cannot help: test blocks are spatially isolated (18 km), and the extra NWIC stations sit
   inside those blocks (leakage if used).

**Scoreboard (unchanged reference, new entries):**

| Track | Best model | Pooled NSE | Δ vs 0.225 | Significant |
|---|---|---|---|---|
| A fully ungauged | HistGBDT+CatBoost ensemble | **0.2302** | +0.005 | no (P=0.93) |
| B semi-gauged (in-region) | HistGBDT+CatBoost+nb20 | **0.2469** | +0.022 | yes |
| C forecasting (1–2 mo, gauged) | AR3+GRACE+met | 0.36–0.61 | n/a | n/a |

Scripts: `baseline_repro.py`, `build_features.py`, `variance_decomp.py`, `train_tabular.py`,
`regularization_scan.py`, `response_transfer.py`, `track_a_advanced.py`,
`track_a_kriging_ensemble.py`, `track_b_coverage.py`, `track_b_semigauged.py`, `final_eval.py`.

---

## Part 15 — Interactive intelligence dashboard (2026-12-01)

> Append-only. Parts 1–14 untouched. This part documents the delivered application,
> not new model results.

A production-quality analytical dashboard now sits on top of the research artifacts.
It is a real client–server app, not a static mock: a FastAPI backend reads the
project's parquet/CSV/JSON outputs and the React/TypeScript frontend renders them.

### Stack

- **Backend**: FastAPI + pandas/scipy, single in-memory load of `features.parquet`
  (39,052 × 59). Serves 15 JSON endpoints plus geodata, and the built SPA at `/`.
- **Frontend**: React 18 + TypeScript + Vite + Tailwind. MapLibre GL for the spatial
  view, React Three Fiber for the 3D depth field, ECharts for all charts, Zustand for
  state, lucide icons. Dark/light themes on a deep navy/charcoal palette.
- **Precomputed assets**: Karnataka boundary, 42 simplified aquifer polygons,
  station→aquifer lookup, and 282,206 district-days of daily gauge rainfall
  (2001–2025) so the browser never loads the 1.4 GB raw files.

### Sections

Overview · Spatial (2D map + 3D field) · Temporal · Hydrogeology · Rainfall ·
Models · Forecast · Risk. All eight render with zero console errors and were
smoke-tested end-to-end in a real browser.

### Analytical content

- Statewide KPIs, depth distribution, anomaly vs rainfall, auto-generated insights
  with explicit confidence labels and links to evidence.
- MapLibre map of 1,542 wells with a quarterly slider, colour-by depth/anomaly/trend/
  aquifer, aquifer overlay, and click-through to per-well history.
- District time series, year-over-year quarter comparison, seasonal profile, and the
  real daily gauge-rainfall series.
- Aquifer depth/trend profiles and an aquifer × district coverage heatmap.
- Lagged rainfall/soil-moisture correlations with a per-district peak-lag table.
- **Model registry kept strictly separate by track** (A/B/C), with pooled and
  per-well NSE, RMSE, per-station NSE distributions, feature ablation, and the
  paired-bootstrap significance table (Track A +0.005 marginal; Track B +0.022
  significant).
- Forecast skill-vs-lead curves against persistence/climatology, with gauged-task
  caveats.
- Project-defined risk ranking, explicitly labelled as non-official.

### Honesty guardrails surfaced in the UI

- Groundwater is labelled **quarterly** (Jan/May/Aug/Nov); it is never interpolated
  to daily. Daily rainfall is shown separately.
- Tracks A/B/C are visually and textually separated and described.
- The risk score formula and its non-official status are stated on the page.
- Rainfall–groundwater panels state "correlation ≠ causation".
- Model numbers are the test-split numbers, not the easier validation split.

### Files

- `dashboard/backend/app.py` — API + SPA host.
- `dashboard/backend/prep_{geo,data,rain}.py` — static-asset generators.
- `dashboard/frontend/src/` — app shell, 8 sections, map/3D/chart components.
- `dashboard/README.md` — setup, API reference, data provenance, honest scope.

### Verification

- `npm run build` passes (TypeScript + Vite, code-split bundles).
- Every endpoint returns 200; `/` serves the built SPA.
- All eight sections and their sub-tabs (map/3D, temporal tabs, model tabs,
  rainfall grouping) render without runtime errors.
- Two real bugs found and fixed during verification: a hooks-order violation in the
  Models view (React #310) and a map layer that did not repaint on colour-by change.
