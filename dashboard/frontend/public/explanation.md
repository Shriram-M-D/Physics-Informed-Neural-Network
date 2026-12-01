# How the Risk page works — decline, depth and sparse monitoring

**Short answer**

The Risk page ranks the 30 districts of Karnataka with a single number:

```
risk = 0.5 × decline  +  0.3 × depth  +  0.2 × sparse monitoring
```

Each of the three terms is converted to a **z-score** first, so the three are on the same scale. The result is a **relative** score: it says "this district is more of a concern than the average district in this dataset", not "this district has an official risk level".

The score is **project-defined**, not a government classification. It is transparent and reproducible: every input is shown in the table and the formula is fixed.

---

## 0. First, what a z-score means

A z-score answers: *how many standard deviations away from the average is this district?*

```
z = (district value − average across the 30 districts) / standard deviation across the 30 districts
```

- `z = 0` → exactly average
- `z = +1` → one standard deviation above average
- `z = −1` → one standard deviation below average
- About two-thirds of districts fall between −1 and +1

Why z-score? Because the raw units are incompatible: decline is in **m/yr**, depth is in **metres**, and station count is a **count**. Adding them directly would be meaningless. Z-scoring puts them on one common scale, then the weights say how much each matters.

> Important consequence: a z-score depends on the set of districts. If you added or removed districts, all z-scores would change. The ranking is relative to these 30 districts and this 2013–2022 dataset.

---

## 1. Decline — weight 50%

### What it measures

**How fast the water table is moving over time**, in metres per year.

For each well:

1. Take all quarterly depth-to-water measurements (`dtw_mbgl`).
2. Average them by year → one value per year, 2013–2022.
3. Fit a **Theil–Sen slope** through those yearly values.

Theil–Sen is a robust trend estimator: it takes the median of the slopes between all pairs of years, so one odd year cannot dominate the result.

```
decline (m/yr) = Theil–Sen slope of annual mean depth to water
```

### Sign convention (this is the part that confuses people)

Depth to water is measured **downward from the ground surface**.

| Slope | Meaning | Interpretation |
|---|---|---|
| **positive** (e.g. +0.08) | depth is increasing | water table is going **deeper** → **declining** |
| **zero** | depth is stable | roughly stable |
| **negative** (e.g. −0.13) | depth is decreasing | water table is coming **up** → **recovering** |

So on this dashboard **positive trend = bad = red**, negative trend = good = green. That is why the Risk table colours positive median trends red.

### How a district gets one number

The district value is the **median** of its stations' slopes, not the mean. The median ignores one or two extreme wells, which is important when a district has only 19 stations.

The table also shows **Declining %** — the share of that district's stations with a positive slope. This is a different statistic:

- **Median trend** = the typical well's speed and direction.
- **Declining %** = how widespread the decline is.

A district can have a small median trend but a high declining share (many wells drifting down slowly), or a large median trend with a low share (a few wells falling fast). Read both.

### Real examples from this dataset

| District | Median trend (m/yr) | Declining share | Plain reading |
|---|---|---|---|
| Udupi | **+0.080** | 82% | Most wells are deepening; clear, widespread decline |
| Ballari | **+0.025** | 57% | Mild typical decline, but more than half the wells are losing water |
| Belagavi | **−0.132** | 27% | Typical well is recovering; decline is a minority phenomenon |

### What decline does **not** mean

- It is not a prediction. It is a fitted past trend, 2013–2022.
- It is not caused by a single factor. Pumping, rainfall, geology and recharge all contribute; this page does not attribute cause.
- A negative slope is not proof of a healthy aquifer — it can reflect a wet period or reduced pumping, not a permanent recovery.

---

## 2. Depth — weight 30%

### What it measures

**How far below ground the water currently sits**, in metres below ground level (**m bgl**).

```
depth = mean depth to water across all quarterly observations of all stations in the district
```

This is a **state**, not a trend: it describes how deep the water is, not whether it is changing.

### Why deep water matters

Deeper water generally means:

- higher energy and cost to lift it,
- higher risk of a borewell drying in a bad year,
- less buffer before a well fails,
- greater sensitivity to a short drought.

It is a proxy for **access difficulty**, not for depletion by itself.

### Real examples

| District | Mean depth (m bgl) | Plain reading |
|---|---|---|
| Chikkaballapura | **15.4 m** | Very deep water — the deepest in the state in this panel |
| Chitradurga | **10.2 m** | Deep |
| Belagavi | **5.4 m** | Shallow by comparison |

### What depth does **not** mean

- Deep but stable water is not "getting worse" — it is simply harder to reach.
- Depth is strongly controlled by geology and elevation. A district can be deep because of its rock type, not because of overuse.
- It is a 2013–2022 average, not today's reading.

---

## 3. Sparse monitoring — weight 20%

This is the term people ask about most. "Sparse" means **few measuring stations**, so the evidence base is thin.

### What it measures

The dashboard counts how many monitoring stations each district has, then reverses the sign so that **fewer stations = higher gap**:

```
sparse = z-score of (−number of stations)
```

Because of the minus sign, a district with fewer stations gets a **higher** sparse value and therefore a **higher** risk score.

### Why sparse monitoring is treated as a risk

Sparse monitoring is not a physical threat to the aquifer. It is a **knowledge risk**:

- Fewer wells → a noisier district average and a less reliable trend.
- A decline can be missed entirely if the few wells happen to be in unaffected places.
- A single failing well has a large effect on the district's statistics.
- Decisions (allocation, recharge structures, crop advice) are being made with less evidence.

Including it in the score makes the ranking reward districts where we should **look harder**, not only districts where the water is already deep or falling.

### Real examples

| District | Stations | Sparse z-score | Plain reading |
|---|---|---|---|
| Chikkaballapura | **19** | **+1.28** | Thinnest network among the high-ranking districts |
| Ballari | 37 | +0.57 | Below-average coverage |
| Belagavi | **99** | **−1.88** | Dense network — strongest evidence base in the state |

Average across the 30 districts: about **51 stations**.

### What sparse does **not** mean

- It does not mean the aquifer is stressed. A dense network can sit over a stressed aquifer, and a sparse network can sit over a healthy one.
- It does not correct for **where** the stations are. A district with 60 wells clustered in one corner is effectively sparse for the rest of its area.
- It says nothing about data quality, only about count.

---

## 4. Putting the three together

```
risk = 0.5 × z(decline)  +  0.3 × z(depth)  +  0.2 × z(sparse)
```

### Worked examples (real values from `/api/risk`)

**Chikkaballapura — rank 1, risk 1.05**

```
0.5 × (−0.39)   decline: typical well is actually recovering slightly
0.3 × (+3.30)   depth: 15.4 m, extremely deep
0.2 × (+1.28)   sparse: only 19 stations
= −0.195 + 0.990 + 0.256
= 1.05
```

This is the clearest example of why you must read the components, not just the rank. Chikkaballapura is **not** ranked first because its water is falling — its median trend is slightly negative. It is ranked first because its water is **very deep** and its monitoring network is **thin**. The score is doing what the formula says; the label "risk" is broader than "declining".

**Ballari — rank 2, risk 0.66**

```
0.5 × (+0.97)   decline: median +0.025 m/yr, 57% of wells declining
0.3 × (+0.19)   depth: 8.0 m
0.2 × (+0.57)   sparse: 37 stations
= 0.485 + 0.057 + 0.114
= 0.66
```

Ballari is the more "classic" case: a genuine, widespread decline with moderately deep water and below-average coverage.

**Belagavi — rank 30, risk −1.05**

```
0.5 × (−0.83)   decline: median −0.132 m/yr (recovering)
0.3 × (−0.87)   depth: 5.4 m (shallow)
0.2 × (−1.88)   sparse: 99 stations (dense network)
= −0.415 − 0.261 − 0.376
= −1.05
```

Belagavi scores lowest on all three terms. It is the mirror image of Chikkaballapura: shallow, recovering, and very well monitored.

### Why these weights?

`0.5 / 0.3 / 0.2` is a **judgement**, not a fitted or validated calibration. The reasoning:

- **Decline gets the most weight** because a falling water table is the most direct signal of unsustainable use.
- **Depth gets less** because it is a state that changes slowly and is strongly geological.
- **Sparse gets least** because it is an information-quality term, not a physical one.

The weights are deliberately simple and visible so you can disagree with them. If you believe monitoring density matters more, change 0.2 to 0.3 and recompute — the formula is the whole model.

---

## 5. How to read the ranking honestly

1. **It is relative.** Scores are z-scores across these 30 districts. Zero means "average district here", not "safe".
2. **Read the components, not just the rank.** A high score can come from depth, from decline, or from sparsity — three very different stories. The table exposes all three.
3. **Rank order is not a priority list.** A district ranked 5th with a dense network may need less attention than a district ranked 8th with 20 wells.
4. **The bands are cosmetic.** The page colours scores above 0.6 red and above 0 warn. Those cut-offs are presentation choices, not statistical thresholds.
5. **One snapshot.** Everything is computed over 2013–2022. It is not updated with new observations and it is not a forecast.
6. **No causal claim.** Nothing here says pumping caused the decline, or that a deep district will run dry.

### What the score deliberately leaves out

- Groundwater **quality** (salinity, fluoride, nitrate, arsenic).
- **Demand**: population, irrigation area, cropping pattern, industry.
- **Recharge interventions** already built.
- **Aquifer storage** and transmissivity, beyond what depth happens to capture.
- **Economic** or **social** vulnerability.

Adding any of these would change the ranking. Their absence is a scope limit, not a hidden assumption.

---

## 6. "What is skill?" — the Forecast page

The Forecast page uses the word **skill**, which is a general forecast-quality concept.

**Skill = how much better a forecast is than a naive reference.** A model with no skill is no better than the simple fallback.

The score used is **NSE** (Nash–Sutcliffe efficiency):

```
NSE = 1 − (sum of squared model errors) / (sum of squared errors of predicting the mean)
```

| NSE | Meaning |
|---|---|
| **1.0** | perfect forecast |
| **0.0** | only as good as always predicting the average (climatology) |
| **< 0** | worse than the average — the model is actively harmful |
| **0.2–0.5** | modest but real skill in noisy environmental data |

The Forecast page compares three things at each lead time:

- **The model** — AR3 + GRACE + meteorology.
- **Persistence** — "next value = current value". A hard baseline for short leads.
- **Climatology** — "predict the long-run average for this season". The zero-skill line.

**Lead time** is how far ahead the forecast reaches: 1 month, 2 months, 3 months. Skill drops fast — strong at 1 month, weak by 3 months. That is expected: groundwater responds slowly and the drivers (rainfall, pumping) are not known far ahead.

The Forecast page is **Track C** and uses the target well's own history. It is a **gauged** task and is not comparable to the ungauged Track A models on the Models page.

---

## 7. Quick glossary

| Term | Meaning |
|---|---|
| **dtw / m bgl** | Depth to water, metres below ground level. Larger = deeper water. |
| **dh_m** | Anomaly: depth minus that well's own 2013–2019 baseline. Positive = deeper than usual. |
| **Sen / Theil–Sen slope** | Robust trend in m/yr. Positive = deepening = declining. |
| **Median trend** | District median of station slopes. The typical well. |
| **Declining %** | Share of a district's stations with a positive slope. How widespread decline is. |
| **Mean depth** | District average depth to water, m bgl. How hard water is to reach. |
| **Sparse / monitoring gap** | Few stations → thin evidence. Scored as z(−station count). |
| **z-score** | Distance from the 30-district average, in standard deviations. |
| **NSE** | Skill score: 1 perfect, 0 = climatology, <0 worse than average. |
| **KGE** | Kling–Gupta efficiency: balances correlation, bias and variability. |
| **Persistence** | Baseline forecast that repeats the current value. |
| **Climatology** | Baseline forecast that predicts the seasonal average. |
| **Lead time** | How many months ahead a forecast is made. |
| **Track A** | Fully ungauged: target well never observed. |
| **Track B** | Semi-gauged: nearby monitored wells are allowed. |
| **Track C** | Forecasting: target well's own history is required. |

---

## 8. Reproduce it yourself

The Risk page is computed live by the backend endpoint:

```
GET /api/risk
```

For each of the 30 districts it returns:

```
district, n_stations, mean_dtw, median_sen, frac_declining,
risk_score, z_decline, z_depth, z_gap
```

You can verify any row by hand:

```
risk_score = 0.5*z_decline + 0.3*z_depth + 0.2*z_gap
```

The same numbers drive the chart, the bubble plot and the table on the Risk page.

---

*Scope: 1,542 wells, 39,052 quarterly observations, 30 districts, 2013–2022. The risk score is a project-defined analytical composite, not an official government risk classification.*
