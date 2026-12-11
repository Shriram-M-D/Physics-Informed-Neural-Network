# Project Demo Guide (`demo.md`)
**Presenter Flow for Dr. Chethana R Murthy (Mentor)**  
**Project:** Physics-Informed Groundwater Modeling and Spatial-Temporal Intelligence for Karnataka  
**Duration:** ~8–10 minutes (live dashboard + 1 optional terminal check)

---

## 0. Pre-Demo Checklist (2 minutes before)

Run this from the project root to start the dashboard server:

```bash
cd "/Users/raghottamgirishnadgoudar/RVCE/AA EL"
/opt/homebrew/Caskroom/miniforge/base/bin/python3.13 -m uvicorn dashboard.backend.app:app --host 127.0.0.1 --port 8010
```

Open in browser: **`http://127.0.0.1:8010/`**

Have these two tabs/files ready in the background:
1. Browser tab: `http://127.0.0.1:8010/` (lands on **Guide** page).
2. Report PDF open as visual backup: `documents/Karnataka_Groundwater_PINN_Report.pdf`.
3. One terminal window in `/Users/raghottamgirishnadgoudar/RVCE/AA EL` (for optional live `pytest` verification if Ma'am asks about physics tests).

> **Important Tip for `Spatial` page:** The 2D map uses external Carto basemap tiles that show `"API KEY REQUIRED"` if tiles are blocked/offline. Either switch right to the **`3D`** view inside `Spatial` (renders Three.js depth bars cleanly offline) or spend most of your time on `Overview`, `Temporal`, `Rainfall`, `Models`, `Forecast`, and `Risk`.

---

## 1. Opening Pitch (30 seconds — set the framing)

> *"Ma'am, we built an end-to-end groundwater intelligence system for Karnataka using real Central Ground Water Board (CGWB) quarterly well data, GRACE satellite storage, NWIC telemetry, and daily rainfall. Our core ML task is predicting **`dh_m`** — how many metres higher or lower the groundwater sits relative to each well's 2013–2019 baseline — across 251 unseen test wells. Along the way, we also built a physics-informed PirateNet-PINN (R6) obeying the 2D Boussinesq groundwater equation, audited why ungauged prediction hits a natural ceiling around 0.23–0.33 NSE, and wrapped every verified output in this FastAPI + React dashboard."*

---

## 2. Step-by-Step Live Walkthrough

### Step 1: `Guide` → `Overview` (1.5 min)
1. Start briefly on **`Guide`** (or click the book icon in the top-right anytime) and point out: *"This explains every page, the glossary (`dh_m`, `NSE`, Tracks A/B/C), and reading rules for non-technical users."*
2. Click **`Overview`** in the left sidebar.
3. Point to the top KPI cards:
   - **`1,542` monitoring stations**, **`39,052` quarterly records** (Jan / May / Aug / Nov, 2013–2022), **`251` spatially held-out test wells** (median distance `18.1 km` from training wells).
   - **Best Ungauged NSE (`0.230`)** vs **Best Semi-Gauged NSE (`0.247`)**.
4. Hover over **Statewide groundwater anomaly vs rainfall** and scroll briefly to **Data coverage & quality** at the bottom.
   - **What to say:** *"Notice the honest guardrail at the bottom: groundwater is strictly quarterly, so we never fake daily interpolation; daily KSNDMC rainfall is plotted as a separate series."*

---

### Step 2: `Spatial` (3D View + Well History) (1 min)
1. Click **`Spatial`** in the left sidebar.
2. Click the **`3D`** pill button at the top (so it shows the React-Three-Fiber 3D depth field cleanly without depending on Carto basemap tiles), drag to rotate slightly, and move the **quarterly time slider** at the bottom.
3. Switch back to **`Map`** only if basemap tiles load cleanly, or click a station dot to show its **quarterly history panel** on the right.
   - **What to say:** *"Every dot or 3D bar is a real well measurement at that quarter — we never show interpolated surface values as actual well observations."*

---

### Step 3: `Temporal` & `Rainfall` (1 min)
1. Click **`Temporal`** in the left sidebar → pick **`Ballari`** or **`Chikkaballapura`** from the district dropdown.
   - Show the **Time series** and **Seasonal** tabs to highlight monsoon recharge vs pre-monsoon depletion.
2. Click **`Hydrogeology`** briefly (show depth/trend across the 42 CGWB aquifer units; 66% of wells sit in Banded Gneissic Complex).
3. Click **`Rainfall`** → show the **lagged correlation curve** (soil moisture / 3-month rainfall correlates around `+0.3` to `+0.39` within stations, while the UI explicitly warns `correlation ≠ causation`).

---

### Step 4: `Models` — The Core Technical Story (3 min)
Click **`Models`** in the left sidebar. Walk through all **4 tabs** carefully:

1. **`Leaderboard` tab:**
   - Point out the badges at top: **`Spatial CV · 251 wells`**, **`target dh_m`**, **`Track A/B/C separated`**.
   - Explain the 3 tracks clearly:
     - **Track A (Fully ungauged):** Zero past readings at test wells. Best tabular ensemble (**HistGBDT + CatBoost**) reaches **`0.2302` pooled NSE** (`0.263` per-well median, `2.263 m` RMSE) vs stored LSTM baseline (`0.1853`).
     - **Track B (Semi-gauged):** Uses same-month neighboring wells within 20 km. Reaches **`0.2469` pooled NSE** (`0.279` per-well median, `2.238 m` RMSE).
     - **Track C (Forecasting):** Uses the target well's own history; reaches **`0.6083`** at 1-month lead.
   - **Mention the PINN story (critical for our EL):**
     - *"Earlier, our DeepONet-PINN (R5a) looked like `0.930` NSE because it predicted absolute head (`head_m`), which is 99% terrain elevation (`264 m` std vs `2 m` water change). When audited on true groundwater anomaly `dh_m`, it scored `-12.41`."*
     - *"We fixed that in **R6 PirateNet-PINN**: switched target to `dh_m`, scaled derivatives in physical metres and days, removed PDE clamping, used C2 quintic DEM/GRACE interpolation, and decomposed recharge vs pumping pulses. Across 5 seeds, R6 achieves **`0.207 ± 0.004` pooled NSE (`0.258` per-well median)** — significantly beating the LSTM baseline (`0.185 / 0.195`) while keeping PDE residual **`0.69 < 1.0`** and realistic `6.85×` monsoon recharge."*

2. **`Predictions & errors` tab:** *(Show Ma'am where actual predictions live!)*
   - Point to **`Prediction vs observation`** scatter plot (each dot is one held-out test well-quarter against the dashed 1:1 line).
   - Switch the model dropdown (`histgbt`, `trackA_equal`, `trackB_equal`) to show residuals (`obs - pred`) and **Per-station NSE distribution** (green = positive NSE wells, red = negative).

3. **`Ablation` tab:**
   - **What to say:** *"Adding extra rainfall, weather, and geology features actually lowered test NSE (`0.225 → 0.181–0.217`) because models overfit station identity. We kept the ablation visible rather than hiding it."*

4. **`Significance` tab:**
   - Point to the 2,000-resample paired bootstrap:
     - **Track A ensemble:** `+0.0049` (`P = 0.929` — marginal).
     - **Track B semi-gauged ensemble:** `+0.0222` (`95% CI [+0.013, +0.033]`, `P = 1.000` — statistically significant).

---

### Step 5: `Forecast` (Track C) (1 min)
1. Click **`Forecast`** in the left sidebar.
2. Show the **Forecast skill vs lead time** chart and **Lead-time table**:
   - **1m (~30d):** `0.763` best / `0.608` AR3+GRACE+met (2022–2026 telemetry split).
   - **2m (~60d):** `0.388` / `0.359`.
   - **3m–4m+:** Decays rapidly toward `0` and negative values.
   - **What to say:** *"This shows why 1–2 month forecasts work when we have a well's own high-frequency NWIC history (cleaned from 5.64M rows), whereas CGWB quarterly data cannot support short-term forecasting."*

---

### Step 6: `Risk` (1 min)
1. Click **`Risk`** in the left sidebar.
2. Point out the amber banner: **`Project-defined composite risk = 0.5*decline + 0.3*depth + 0.2*monitoring-gap (z-scored). NOT an official government classification.`**
3. Highlight top-ranked districts (`Chikkaballapura +1.05` driven by deep mean depth `15.4 m` and sparse `19` stations; `Ballari +0.65` driven by real widespread declining trend `+0.02 m/yr`, `57%` declining).
4. Point to **`Explain these terms (.md)`** download button (`documents/explanation.md`).

---

## 3. Optional Technical Proof (If Ma'am Asks About PINN / Testing)

Run in terminal to show zero-leakage & physics verification passes live (~8–10 seconds):

```bash
cd "/Users/raghottamgirishnadgoudar/RVCE/AA EL"
/opt/homebrew/Caskroom/miniforge/base/bin/python3.13 -m pytest tests --latest --fast
```
- Expected result on pinned R6 run (`20261201-013717_r6_final_s2`): **`51 passed, 5 skipped, 0 failed`** (`54 passed, 2 skipped` on full `run_full_validation.py`).
- Also point to `reports/physics_metrics.json`:
  - `P1_pde_rmse_nd`: `0.707` (`< 1.0` pass)
  - `P6_sy_mean`: `0.014` (within physical `[0.005, 0.05]`)
  - `P5_monsoon_over_dry_ratio`: `6.85` (`> 1.5` pass)

---

## 4. Expected Questions from Ma'am & Crisp Answers

### Q1. "Why is Track A NSE ~0.23 instead of 0.80–0.90 like some papers?"
- **Answer:** Two reasons verified directly on our data:
  1. **Target & Split:** Many 0.90+ papers either forecast using the well's own lagged history (`Track C` here reaches `0.61–0.76` at 1 month), emulate a MODFLOW physics grid, or fit static topography. Our Track A tests **completely unseen wells** with zero history.
  2. **Empirical ceiling:** Variance decomposition shows **`98.9%`** of `dh_m` variance is temporal within wells, and two independent CGWB wells at the **same coordinates** correlate at only **`r = 0.331`** (`~0.33` empirical ceiling) due to sub-kilometre pumping noise. Reaching `0.230` (`~70%` of the theoretical ceiling) with HistGBDT+CatBoost is near the data limit.

### Q2. "If HistGBDT+CatBoost gets 0.230 and R6 PirateNet-PINN gets 0.207, why use PINN?"
- **Answer:** On **physics consistency + deep learning improvement**:
  1. R6 PirateNet-PINN beats the prior deep-learning baseline (**LSTM `0.185` → R6 `0.207` pooled, `0.195` → `0.258` per-well median**) with 95% bootstrap CIs excluding zero across 5 seeds.
  2. Unlike tree models (which violate conservation laws and can predict arbitrary jumps), R6 satisfies the metric-scaled 2D Boussinesq PDE (`PDE RMSE = 0.69 < 1.0`), recovers realistic specific yield (`Sy = 0.0076–0.0217`), and separates monsoon recharge (`6.85×` dry season) from dry-season pumping.

### Q3. "Did the extra 5.64 million NWIC telemetry rows improve Track A?"
- **Answer:** No, and we proved why quantitatively: after strict cleaning (`27,927` usable station-months), only **24% (`61/251`)** of held-out CGWB test wells lie within `5 km` of an active 2018–2022 telemetry sensor, carrying just **4.3%** of test variance. Even a hypothetical perfect transfer on covered rows caps pooled NSE at **`0.220`**. Instead, telemetry unlocked honest **1–2 month Track C forecasts** (`0.608` NSE at 1 month).

### Q4. "What would actually raise ungauged accuracy in Karnataka?"
- **Answer:** Better models or extra regional weather features cannot overcome sub-kilometre pumping noise. Real gains require **instrumenting currently unmonitored wells** (converting Track A sites into Track B/C) and collecting **station-level lithology and local abstraction logs**.

### Q5. "Can we see the code, synopsis report, and tests?"
- **Report PDF & Editable DOCX:** `documents/Karnataka_Groundwater_PINN_Report.pdf` & `.docx` (12-page RVCE template, APA references > 2023, Times New Roman).
- **GitHub Repository (QR on Page 12):** `https://github.com/Shriram-M-D/Physics-Informed-Neural-Network`
- **Model & Pipeline Code:** `src/models/pirate_pinn.py`, `src/training/train_r6.py`, `src/training/protocol_eval.py`, `dashboard/`, `tests/`.
