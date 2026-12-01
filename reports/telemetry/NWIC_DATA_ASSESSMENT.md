# NWIC Karnataka groundwater telemetry — is it fit for this project, and can the goals be met?

**Analyst note, 2026-12-01.** Data: 7 NWIC portal CSVs (`data_external/karnataka_tel_gw_wl_six_hourly_data_*.csv`),
5,635,222 rows, 2,072 station codes, 2018-01-01 → 2026-11-29. All numbers below were produced by the
scripts listed in §10 against the real files, not from the dataset landing page.

---

## 1. Bottom line

| Question | Answer | Decisive evidence |
|---|---|---|
| Is the NWIC data usable? | **Yes**, with cleaning. 721 usable stations / 786 segments / 27,927 station-months. | §2 |
| Does it match the project's target wells? | **Partly.** 35 % of CGWB wells (89/251 test wells) have a sensor < 5 km away over all years; only **24 % (61/251)** during 2018-2022 when the network was actually dense. | §3 |
| Does it contain real groundwater signal? | **Yes, strongly.** 74 co-located pairs: median oracle transfer NSE **0.52**, every pair positive, per-pair correlation median 0.72. | §4 |
| Does adding it improve the current model? | **No.** CGWB-only pooled NSE 0.177; + telemetry rows 0.133; + nearest-sensor features 0.175; regional field +0.011 (CI includes 0). **Perfect predictions on every covered well cap the score at 0.22.** | §5 |
| Can **NSE > 0.45** (ungauged) be reached? | **No.** Two CGWB wells < 1 km apart transfer at median NSE **0.32** (variance-weighted 0.36). Spatial skill is flat from 0 to 5 km, and the coverage cap is 0.22. | §4, §5.1 |
| Can **RMSE < 1.80 m** be reached? | **No.** Test-set std about each station's mean is 2.565 m, so RMSE 1.80 requires pooled NSE **0.507**. NSE 0.45 already implies RMSE 1.90 m: the two stated targets are mutually inconsistent on this label set. | §8 |
| Can **forecast NSE > 0.30** be reached? | **Yes, gauged/dense only, at 1-2 month leads.** Lead-1 0.43-0.61, lead-2 0.14-0.36; persistence alone 0.67-0.76. At the project's quarterly 4-month cadence: **−0.12 to +0.07**. | §6 |
| Is low NSE caused by quarterly sampling / impossible daily prediction? | **No.** Quarterly interpolation retains 90 % of the monthly signal (NSE 0.90, RMSE 0.69 m). Daily telemetry is pumping noise: diurnal range 0.05-0.10 m, daily rain correlation 0.08. | §7 |

**One-sentence verdict.** The telemetry is the best in-situ signal available and it proves the project's
ceiling is real, but it cannot lift an *ungauged* CGWB model to 0.45: the coverage cap is 0.22, the
co-located-well ceiling is 0.32, and the ungauged bottleneck is site-specific amplitude/level, not temporal
sampling. What it does unlock is honest 1-2 month forecasts for stations that are themselves observed.

---

## 2. What the dataset actually contains

Loaded with `src/data/telemetry.py` (`load_raw`, two date formats, then `clean_monthly3`).

| Check | Value |
|---|---|
| Rows / unique station codes | 5,635,222 / 2,072 |
| Time span | 2018-01-01 00:00 → 2026-11-29 12:11 |
| Missing level (NaN) | 409,156 (7.3 %) |
| Level ≤ 0 / > 300 m | 179 / 1,272 (0.02 %) |
| Duplicate station-time rows | 264,600 (4.7 %) |
| Truncated exports | `2025_1` and `2026_1` end at exactly 1,000,000 data rows |
| Date-format break | 2026 files use `DD-MM-YYYY HH:MM` |
| After cleaning | 721 stations, 786 segments, 27,927 station-months, anomaly std 3.32 m |
| Residual month-to-month jumps > 5 m | 1.8 % (was 8.8 % before cleaning) |
| Stations with ≥ 700 readings in a year, 2018-2024 | 146-314 per year (this is **not** a 6-hourly network for most wells) |
| Stations with ≥ 700 readings in 2025 | 1,467 (a large 2025 expansion, outside the project window) |
| 2018-2022 subset | 285 stations, 328 segments, 10,897 station-months, median 47 months/station |

Cleaning decisions (`clean_monthly3`): monthly **median** per station; drop months with < 60 readings;
remove single-month spikes; **split** (do not bridge) at datum jumps > 8 m; keep segments ≥ 18 months.
Each surviving segment is treated as a pseudo-station. This avoids inventing a junction where the logger
datum changed — a real hazard: 77 % of > 10 m month-to-month jumps are transient and 23 % are persistent
steps.

**Caveats.** The 2025/2026 exports are truncated and should not be used for coverage claims. The network
is sparse before 2025: only 348 stations had a dense year before 2025, and the median station covers 21 of
107 possible months.

---

## 3. Spatial fit with the project's label set

CGWB `dh_m` = head anomaly vs each station's 2013-01..2019-12 baseline (`src/data/loader.py`), 39,052
rows / 1,542 stations; the ungauged test split is 251 wells / 6,351 rows.

| Distance from CGWB well to nearest telemetry | All 1,542 CGWB wells | Test wells (2018-2022 active network) |
|---|---|---|
| < 2 km | 234 (15 %) | 24 / 251 |
| < 5 km | 540 (35 %) | **61 / 251 (24 %)** |
| < 10 km | 1,069 (69 %) | 139 / 251 |
| < 20 km | 1,479 (96 %) | — |

So a deployment that ingests NWIC today can quasi-gauge roughly a quarter of the test wells during the
project's actual window, not a third. Training wells are equally covered (202/1,034 = 20 % at < 5 km).

![coverage](fig_coverage_map.png)

---

## 4. How much signal is really in it? (and the hard ceiling)

### 4.1 Co-located pair validation

93 telemetry↔CGWB pairs within 2 km, 672 common station-months:

| Statistic | Value |
|---|---|
| Pooled anomaly correlation (raw, mixed sites) | 0.547 |
| Per-pair correlation, median (46 pairs with ≥ 8 months) | 0.72 |
| Best linear transfer at < 5 km (74 pairs, 667 months) | median **NSE 0.52**, variance-weighted 0.448, 100 % of pairs > 0 |

This is a *real* signal: a 1-2 km sensor sees the seasonal and inter-annual shape of a CGWB well.

### 4.2 The ceiling that matters: CGWB well ↔ CGWB well

If a perfect sensor at 1 km already reaches only ~0.52 with a *fitted per-site amplitude*, what does an
ungauged well permit? Use pairs of CGWB wells as the analogue:

| Separation | Pairs | Median oracle NSE | Variance-weighted |
|---|---|---|---|
| 0-1 km | 215 | **0.317** | 0.356 |
| 1-2 km | 471 | 0.318 | 0.355 |
| 2-3 km | 663 | 0.284 | 0.341 |
| 3-5 km | 1,937 | 0.293 | 0.343 |

Two independent wells 1 km apart — the best case any spatial model can face — share only ~1/3 of their
anomaly variance. **The transfer does not improve as you get closer than 5 km**, i.e. the decorrelation
length is sub-kilometre. Karnataka is 191,791 km²; 285 active stations cannot resolve a sub-km field, and
adding sensors will not change the ceiling because the limit is local well/pumping heterogeneity, not
network density.

![ceiling](fig_ceiling_hist.png)

**Consequence for the goals.** 0.45 is above the 0-1 km co-located-well ceiling (0.32). It is only
reachable if the target well itself has observations (semi-gauged calibration), which is a different
protocol. This is the same ~0.33 "reliability ceiling" already documented in `CurrentBest.md`, now
confirmed on 3,286 pairs instead of one.

---

## 5. What happens when the data is actually fed to the model

Protocol: same 251-well test split, same features and `HistGradientBoosting` hyper-parameters as
`src/analysis/telemetry_ungauged.py`; target `dh_m`; pooled NSE uses each station's own mean as the
denominator. GRACE features are reindexed to a complete monthly calendar before interpolation (otherwise
the 2017-07..2018-05 gap silently deletes rows — the earlier 5,877-row run was wrong for this reason).

| Training set | Train rows | Pooled NSE | Median well NSE | RMSE (m) |
|---|---|---|---|---|
| CGWB only (with met) | 26,144 | **0.177** | 0.185 | 2.33 |
| CGWB only (no met) | 26,144 | 0.198 | — | — |
| CGWB + telemetry, all | 35,021 | 0.133 | 0.159 | 2.39 |
| CGWB + telemetry ≥ 2 km from test wells | 34,419 | 0.125 | 0.159 | 2.40 |
| CGWB + telemetry ≥ 5 km | 33,798 | 0.180 | 0.185 | 2.32 |
| CGWB + telemetry ≥ 10 km | 33,116 | 0.166 | 0.139 | 2.34 |
| Telemetry only | 8,877 | −0.236 | −0.244 | 2.85 |

Pooling telemetry station-months as extra training rows **hurts** (−0.044). Dropping sensors that are
< 5 km from a test well recovers the baseline exactly (0.180 vs 0.177), which says the rows carry no
transferable information about unseen wells — only about their own location.

Feature route (same label set and split, only three features added: nearest telemetry anomaly, its
distance, local network density) — `src/analysis/telemetry_transfer.py`:

| Features | All 6,351 test rows | Covered < 5 km (402 rows) |
|---|---|---|
| Base | 0.1772 | −0.309 |
| + nearest telemetry anomaly | 0.1746 | −0.376 |
| + proximity interaction | 0.1768 | −0.361 |

No gain. The within-station correlation on covered rows is 0.42, so the signal exists, but the model
cannot recover the per-site amplitude from three covariates.

**Semi-gauged check** (`telemetry_semigauged.py`): calibrating each covered test well on its first 3-6
quarterly readings and transferring the rest gives pooled NSE between −16 and +0.04 with a per-site slope,
and −0.12 to +0.04 with a shared slope and a per-site level. A short warm-up is not enough to estimate a
site's amplitude; the oracle 0.52 needs a long overlap, not one year.

### 5.1 The hard cap is coverage, not the transfer function

Of the 6,351 test rows, only **402 (6.3 %)** have a sensor within 5 km, and they carry **4.3 % of the total
sum of squares** (they are low-variance wells). This makes the maximum possible telemetry gain arithmetic:

| Scenario on the 402 covered rows | Pooled NSE |
|---|---|
| Current model (all rows) | 0.177 |
| Per-well oracle linear transfer on covered rows | 0.198 |
| **Perfect predictions on every covered row** | **0.220** |

So *no* transfer function — not a better tree, not a PINN, not a per-site oracle — can push the pooled
ungauged score above **0.22** with this network's coverage. A per-well oracle slope fitted on the covered
test wells themselves reaches only NSE 0.079 on those rows; the covered wells are the hard ones, not the
easy ones.

### 5.2 Using the whole network as a regional field (all wells)

`src/analysis/telemetry_field.py` builds an IDW field (power 2, ≤ 12 stations, ≤ 250 km) from every
reporting station for each well-month, plus its 3-month change, distance, local density and spread — a
feature available at *uncovered* wells too. Evaluated on the 2,192 field-era rows with a paired station
bootstrap:

| | Base | + regional field | Δ (95 % CI) |
|---|---|---|---|
| Pooled NSE, 2018+ rows | 0.146 | 0.157 | **+0.011 [−0.013, +0.034]**, 85 % of draws > 0 |

Not significant — the same null result as the earlier CHIRPS/POWER climate test. The apparent
0.177 → 0.195 gain over *all* rows is an artefact: the field only exists from 2018, so its missingness acts
as an era indicator. GRACE + month + location already carry the regional signal.

**Temporal breakdown of the baseline** (same model, NSE denominator fixed to each station's full-period
mean):

| Year | 2013 | 2014 | 2015 | 2016 | 2017 | 2018 | 2019 | 2020 | 2021 |
|---|---|---|---|---|---|---|---|---|---|
| NSE | 0.19 | 0.22 | 0.16 | 0.25 | 0.25 | 0.07 | 0.25 | 0.07 | 0.11 |

Skill is stable-but-modest; it does not collapse recently, but 2020-2021 are the weakest years.

---

## 6. Forecast: what the dense network genuinely buys

Protocol (`telemetry_forecast.py`): cleaned monthly head anomaly per segment, complete monthly grid,
causal predictors only (own lags, month harmonics, GRACE lags, POWER met up to the origin), Ridge.
Two temporal holdouts. "Quarterly 1-step" subsamples Jan/May/Aug/Nov, so one step ≈ 4 months — the
project's actual forecast cadence.

| Lead | Persistence (2024-26 / 2022-26) | AR3+GRACE | AR3+GRACE+met | Quarterly 1-step |
|---|---|---|---|---|
| 1 month | **0.668 / 0.763** | 0.426 / 0.565 | 0.477 / 0.608 | — |
| 2 months | 0.159 / 0.388 | 0.144 / 0.335 | 0.185 / 0.359 | — |
| 3 months | −0.444 / −0.028 | −0.076 / 0.143 | −0.051 / 0.112 | — |
| 4 months | −1.150 / −0.426 | −0.305 / −0.034 | −0.300 / −0.089 | **−0.118 / +0.069** |
| 6 months | −2.63 / −1.01 | −0.69 / −0.34 | −0.68 / −0.30 | — |

Readings:

* **Lead 1-2 months is genuinely predictable** (0.43-0.61 at lead 1, 0.14-0.36 at lead 2), and met
  features add a consistent +0.03 to +0.05 at lead 1. But **persistence beats the regression** at lead 1:
  the monthly anomaly is simply very persistent (lag-1 autocorrelation 0.66).
* **At the quarterly 4-month cadence the target 0.30 is not met** (−0.12 to +0.07). This is the cadence
  the CGWB benchmark actually uses.
* Therefore "forecast NSE > 0.30" is achievable for **gauged/dense stations at 1-2 months**, and is not a
  property the ungauged CGWB network can deliver. The project's existing XGBoost forecast already scores
  0.410 on `forecast_gauged`; the PINN does not (0.037-0.054 in `reports/r6_forecast.json`). The gap is
  station memory, not the telemetry.

![forecast](fig_forecast_skill.png)

---

## 7. Testing the "quarterly sampling is the problem / daily is impossible" premise

**Quarterly sampling is not the bottleneck.** Take every gap-free 2018-2024 segment (n = 67), sample it at
the CGWB months (Jan/May/Aug/Nov), linearly interpolate back to monthly, and score against the true
monthly series:

* median interpolation NSE **0.896** (0.913 by the variance ratio),
* median RMSE **0.69 m** against a median series std of 2.34 m,
* only 21 % of months miss by more than 1 m.

So moving from quarterly to monthly observation would recover at most ~10 % of the variance the model is
missing, not the 3-4× needed to go from 0.18 to 0.45.

![quarterly](fig_quarterly_loss.png)

**Daily prediction is the wrong target, not an impossible one.** The 6-hourly data is dominated by
pumping and logger artefacts, not by a predictable water-table signal:

* median within-month 6-hourly range: 0.05 m in winter, **0.10 m in the monsoon**; 19 % of stations
  exceed 0.5 m, 10 % > 1 m, 6 % > 2 m;
* stations with a large diurnal range have 53 % higher monthly anomaly std (3.71 vs 2.43 m) — the
  variance is pumping, and it is not rainfall-driven;
* daily high-pass head vs 5-day rainfall: median maximum correlation **0.083**, median lag 3.5 days.

The 6-hourly cadence is valuable as a **pumping/abstraction proxy** (diurnal amplitude, night-time
recovery), not as a daily water-level prediction target.

---

## 8. Goal-by-goal verdict

| Goal (`context.md` §5) | Verdict | Why |
|---|---|---|
| NSE (ungauged) > 0.45 | **Not achievable** | Co-located CGWB ceiling 0.32 (median), 0.36 variance-weighted; flat 0-5 km. Only a calibrated target well reaches 0.52. |
| NSE_pooled > 0.40 | **Not achievable** | Same ceiling; current best 0.225, telemetry adds nothing. |
| RMSE < 1.80 m | **Not achievable** | Needs pooled NSE 0.507 given the 2.565 m test std. NSE 0.45 itself implies RMSE 1.90 m. |
| KGE > 0.30 | **Not achievable** at NSE 0.45; currently −0.65 to −0.72. | KGE tracks the same anomaly signal. |
| Forecast NSE > 0.30 | **Achievable, conditionally** | Lead 1-2 months for gauged/dense stations (0.43-0.61); not at 4-month quarterly cadence (−0.12 to +0.07). |
| GGDI skill > 0.40 | Not testable from telemetry alone | Needs the GGDI definition; dense stations could support a regional index, but not a per-well one. |
| GRACE GWS RMSE < 10 mm | Independent of telemetry | SMAP is second-order: corr(TWS, SM) = 0.79 but corr(GWS, SM) = 0.16. |

**What it would take to reach 0.45.** Not a better model and not a denser network: the *target wells
themselves* must be observed. Concretely:

* **Coverage is the first-order term.** The 402 covered rows carry 4.3 % of the test variance, so even a
  perfect transfer there gives 0.22. To move the pooled score you must instrument most of the 251 test
  wells, not add more sensors in already-covered districts.
* **Calibration is the second-order term.** With a sensor at the well, the oracle per-site transfer is
  0.52, which *would* clear 0.45 if applied to (nearly) all wells. A short warm-up is not enough — the
  per-site slope needs a multi-year overlap — so this is a monitoring-network investment, not a modelling
  trick.
* Alternatively change the target: a regional/monthly or low-pass anomaly has a lower noise floor and can
  support a 0.45-style score honestly.

---

## 9. What this data *is* good for — concrete recommendations

1. **Use it as the forecast benchmark.** The project's forecast target (> 0.30) is real and reachable at
   1-2 month leads; build the benchmark on dense telemetry stations rather than the 4-month CGWB cadence.
   Report persistence and climatology alongside, because persistence is hard to beat at lead 1.
2. **Use the 6-hourly cadence as a pumping covariate.** Diurnal amplitude, night-to-morning recovery and
   weekend/holiday drop are observable abstraction proxies at 19 % of stations. Add them as features to the
   CGWB model; they are the one thing the quarterly CGWB data cannot see.
3. **Use co-located telemetry for label QC.** Where a sensor is < 2 km away and the CGWB reading departs
   from the sensor by > 3σ of their historical difference, flag the CGWB observation. This is the cheapest
   way to raise label quality — and label noise is what bounds RMSE.
4. **Use it for gap-filling and regional indices, not per-well extrapolation.** First principal component of
   the cleaned anomaly field explains 60 % of variance, 3 PCs 88 %, 5 PCs 96 %; spatial correlation stays
   ~0.5 out to 50-80 km. A regional index is well constrained; a single ungauged well is not.
5. **Report the ceiling honestly.** Replace "NSE > 0.45" with a target that the labels can support
   (≈ 0.25-0.30 pooled, or a stated semi-gauged protocol), and report the co-located-pair ceiling beside
   every score.
6. **Do not use the truncated 2025/2026 exports** for coverage or trend claims until re-downloaded.

---

## 10. Reproduction

| Output | Script | Notes |
|---|---|---|
| `data_external/nwic/telemetry_6hourly.parquet` | `src/data/telemetry.py` (`load_cached`) | cleaned 6-hourly cache |
| `data_external/nwic/tel_clean_station_meta.csv` | `clean_monthly3` | 721 stations |
| `data_external/nwic/tel_to_cgwb_match.csv` | ad-hoc (see log) | nearest-CGWB distances |
| `data_external/power_cells/power_cells_daily_2011.parquet` | `src/data/download_power_cells.py` | 70 cells, 2011-2026, 406,910 rows |
| `reports/telemetry/telemetry_ungauged.json` | `src/analysis/telemetry_ungauged.py` | mixed-source training |
| `reports/telemetry/telemetry_transfer.json` | `src/analysis/telemetry_transfer.py` | nearest-sensor features |
| `reports/telemetry/telemetry_field.json` | `src/analysis/telemetry_field.py` | regional IDW field + bootstrap |
| `reports/telemetry/telemetry_semigauged.json` | `src/analysis/telemetry_semigauged.py` | per-year NSE, warm-up calibration |
| `reports/telemetry/telemetry_forecast.json` | `src/analysis/telemetry_forecast.py` | lead-time skill |
| `reports/telemetry/fig_*.png` | `src/analysis/telemetry_figures.py` | coverage, ceiling, forecast, quarterly |

All scripts are read-only w.r.t. `backend/data/`; external data lives in `data_external/`, results in
`reports/telemetry/`. Python: `/opt/homebrew/Caskroom/miniforge/base/bin/python3.13` (needs `pyarrow`).
