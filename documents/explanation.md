# Doubts Asked in This Session — Explained

This document collects every doubt/question raised during the dashboard work and answers each in plain language.

---

## Q1. "I am not getting so each page what it is — write a page explaining how to use all pages"

### What was done
A new **Guide** page was added as the landing page of the dashboard. It explains, page by page, what each page shows, what to try, and what to watch out for. It also contains a glossary, reading rules, and a control map.

### Pages and what each one is

| Page | What it is | What to try |
|---|---|---|
| **Guide** | How to use the whole dashboard; glossary; reading rules | Read first; use the "Open …" buttons to jump |
| **Overview** | Statewide summary: well count, depth, declining share, anomaly vs rainfall, auto-insights | Read the 4 KPI rows; hover the anomaly chart |
| **Spatial** | Interactive map of all 1,542 wells; colour by depth/anomaly/trend/aquifer; 3D view | Change colour-by; scrub/play the timeline; click a well |
| **Temporal** | One district over time, compared with its rainfall | Pick a district; use the 3 tabs (Time series / Year over year / Seasonal) |
| **Hydrogeology** | Groundwater by rock type (aquifer) and geological age | Compare aquifers; click a row to filter the map |
| **Rainfall** | How strongly rainfall/soil moisture couple to groundwater, and after how many months | Switch district vs aquifer; read the lag curve |
| **Models** | Every trained model scored on the same 251 held-out wells; Tracks A/B/C kept separate | Leaderboard → Predictions & errors → Ablation → Significance |
| **Forecast** | Short-term forecasting (1/2/3 months) using a well's own history + GRACE + climate | Choose a split; read skill-vs-lead; note skill drops after 1–2 months |
| **Risk** | Ranked districts by a project-defined composite score | Read the table top-to-bottom; hover the bubble chart |

### Reading rules
- **NSE is a skill score**: 1 = perfect, 0 = only as good as the average, below 0 = worse than the average. Small differences (0.005) are usually not meaningful.
- **Tracks are not comparable**: Track A (ungauged), B (neighbour wells), C (own history) use different information. Never rank a B model against an A model.
- **Positive dh means deeper**: an anomaly above zero means the water table is lower than its 2013–19 baseline.

### Glossary (short)
- **dh_m**: groundwater anomaly vs the well's own 2013–2019 baseline; positive = deeper than usual.
- **m bgl**: metres below ground level.
- **NSE**: Nash–Sutcliffe efficiency (see above).
- **Per-well NSE**: NSE computed inside each well, then median — stops a few large wells from dominating.
- **Track A / B / C**: ungauged / semi-gauged / forecasting.
- **Sen slope**: robust trend in m/yr; positive = deepening (declining).
- **GRACE**: satellite gravity mission used as a large-scale groundwater proxy.
- **Quarterly panel**: groundwater measured in Jan, May, Aug, Nov only — not monthly or daily.

---

## Q2. "What is decline, depth and sparse — explain clearly"

### The formula
```
risk = 0.5 × decline + 0.3 × depth + 0.2 × sparse monitoring
```
Each term is converted to a **z-score** first so the three are on one scale. The result is a **relative** score across the 30 districts, not an official government risk classification.

### Decline (weight 50%)
- **What it measures**: how fast the water table moves, in m/yr.
- **How**: per well, average depth by year (2013–2022), fit a Theil–Sen slope (robust median of pairwise slopes).
- **Sign convention**: depth is measured downward, so **positive = water table going deeper = declining**; negative = recovering.
- **District value**: median of its stations' slopes (robust to a couple of extreme wells).
- **Also shown**: "Declining %" = share of stations with a positive slope. Median trend = typical well's speed; Declining % = how widespread the decline is. Read both.
- Examples: Udupi +0.080 m/yr (82% declining); Ballari +0.025 (57%); Belagavi −0.132 (27%).
- Caveats: it is a fitted past trend, not a prediction; not attributed to any single cause.

### Depth (weight 30%)
- **What it measures**: how far below ground the water sits (m bgl), averaged over all quarterly observations of all stations in the district.
- **Why it matters**: deeper water = higher pumping cost, higher risk of a borewell drying, less drought buffer.
- It is a **state**, not a trend: deep but stable water is not "getting worse", just harder to reach. Depth is also strongly geological.
- Examples: Chikkaballapura 15.4 m (deepest); Belagavi 5.4 m (shallow).

### Sparse monitoring (weight 20%)
- **What it measures**: how few measuring stations the district has. Scored as z(−station count), so fewer stations → higher gap → higher risk.
- **Why it is in the score**: it is a **knowledge risk**, not a physical one — thin evidence, noisier averages, declines that can be missed, decisions made with less data.
- It does **not** mean the aquifer is stressed, and it ignores where the stations are located.
- Examples: Chikkaballapura 19 stations (z +1.28); Belagavi 99 stations (z −1.88). Average ≈ 51 stations.

### z-score primer
```
z = (district value − average across 30 districts) / standard deviation
```
z = 0 is average; +1 is one standard deviation above; about two-thirds of districts fall between −1 and +1. Z-scoring is needed because decline (m/yr), depth (m) and station count (count) have incompatible units.

### Worked examples (real values)
- **Chikkaballapura** (rank 1, risk 1.05): 0.5×(−0.39) + 0.3×(3.30) + 0.2×(1.28) = −0.195 + 0.990 + 0.256 = 1.05. Not ranked first because water is falling — its median trend is slightly negative. It is first because water is very deep and monitoring is thin.
- **Ballari** (rank 2, risk 0.66): 0.5×(0.97) + 0.3×(0.19) + 0.2×(0.57) = 0.485 + 0.057 + 0.114 = 0.66. Classic case: genuine widespread decline.
- **Belagavi** (rank 30, risk −1.05): 0.5×(−0.83) + 0.3×(−0.87) + 0.2×(−1.88) = −1.05. Lowest on all three terms.

### How to read the ranking honestly
1. It is **relative** to these 30 districts and this dataset — zero means "average district here", not "safe".
2. Read the **components**, not just the rank.
3. Rank order is not a priority list.
4. The colour bands (red > 0.6, warn > 0) are cosmetic, not statistical thresholds.
5. Single snapshot over 2013–2022, not a forecast.
6. No causal claim.

### What the score leaves out
Groundwater quality, demand (population, irrigation, industry), existing recharge interventions, aquifer storage/transmissivity, economic/social vulnerability.

### Why these weights?
0.5/0.3/0.2 is a judgement, not a fitted calibration: decline matters most (direct signal of unsustainable use), depth less (slow state, geological), sparse least (information quality, not physical). The formula is the whole model — change the weights and recompute.

### Downloadable version
The full explanation is also at `/explanation.md` in the dashboard (served file), downloadable from the Risk and Forecast page headers.

---

## Q3. "What is skill?" (Forecast page)

- **Skill** = how much better a forecast is than a naive reference. No skill = no better than the simple fallback.
- The score used is **NSE** (Nash–Sutcliffe efficiency):
  ```
  NSE = 1 − (sum of squared model errors) / (sum of squared errors of predicting the mean)
  ```
  1.0 = perfect; 0.0 = only as good as always predicting the average (climatology); <0 = worse than the average.
- The Forecast page compares three things at each lead time:
  - **The model** (AR3 + GRACE + meteorology)
  - **Persistence** ("next value = current value") — hard baseline for short leads
  - **Climatology** ("predict the long-run average for this season") — the zero-skill line
- **Lead time** = months ahead. Skill drops fast: strong at 1 month, weak by 3 months. Expected, because groundwater responds slowly and drivers (rainfall, pumping) are not known far ahead.
- The Forecast page is **Track C** and uses the target well's own history. It is a **gauged** task and is not comparable to the ungauged Track A models.

---

## Q4. "Remove guide from sidebar"

### What was done
The Guide entry was removed from the sidebar navigation (both desktop and mobile). Guide is still:
- the default landing page when you open the app,
- reachable via the book icon in the header on every page.

So the sidebar now shows only the 8 analytical pages (Overview, Spatial, Temporal, Hydrogeology, Rainfall, Models, Forecast, Risk), while Guide remains an on-demand help page.

---

## Q5. Other standing questions from the project (for context)

- **Baseline**: HistGBDT on 13 features → 0.2254 pooled / 0.2755 per-well / RMSE 2.2696.
- **Track A best**: 0.2302 (HistGBDT+CatBoost equal blend), +0.0049, CI [−0.002,+0.011], P=0.93 — marginal, not 95% significant.
- **Track B best**: 0.2469 (semi-gauged ensemble), +0.0222, CI [+0.013,+0.033], P=1.0 — significant.
- **Track C**: 1-month 0.608, 2-month 0.359, 3-month 0.112; requires the well's own history (gauged).
- **Variance decomposition**: dh_m is 98.9% within-station (temporal), 1.1% between-station; spatial interpolation of levels is worthless (station-mean NSE 0.011).
- **Panel is quarterly** (Jan/May/Aug/Nov), 37 months — never interpolate to daily.
- **Risk score is project-defined**, not an official government classification.

---

*Sources: CurrentBest.md (Parts 14–15), dashboard/README.md, dashboard/backend/app.py (/api/risk, /api/forecast), reports/research/final_eval.json.*
