# Result G1: Can GRACE + wells separate recharge from unmetered pumping? (synthetic-twin identifiability study)

**Status:** first pass complete (30 Nov 2026) · **Branch:** `be/g1-twin-integral` · **Code:** `backend/src/aquifer_pinn/data/twin.py`, `backend/src/aquifer_pinn/physics/water_balance.py`, `backend/scripts/{make_twin,identifiability_study,twin_integral_check,summarize_twin,rescore_twin}.py` · **Raw results:** `backend/results/identifiability_deg{4,8}.json`, `backend/results/twin_g1.json`, `backend/runs/*_twin_n*` (gitignored; regenerate with the scripts)

## 1. Question

Research gap G1 (KB addendum §3) proposes an inverse PINN that splits GRACE groundwater-storage change in hard-rock Karnataka into **recharge** and **unmetered pumping**, constrained by CGWB well levels. Before trusting any real-data estimate we asked:

1. With the real data's coverage, can the split be recovered **when the truth is known**?
2. If not, is the limit the **data** or the **method**?

## 2. Synthetic twin

| Item | Choice |
|---|---|
| Truth model | The PINN's own anomaly-form equation, S_y ∂Δh/∂t = ∇·(T∇Δh) + c_R f_R′ − c_P (g/ḡ − 1), so this tests identifiability, not model error |
| Solver | Explicit finite differences, daily, ERA5-Land 0.1° land grid (3,786 cells), no-flow coast, T = 50 m²/day. Water-balance check: storage change = ∫N/S_y to 2.5% (lateral flow) |
| Forcing | **Real** ERA5-Land recharge driver f_R = max(P − ET, 0), 2013-01…2022-04 |
| Known fields | S_y 0.013–0.037 (smooth); c_R 0.08–0.18 (east-west gradient + bump); pumping 50 mm/yr + hot spots to ~300 mm/yr (mean 95); pumping timing peaks ~1 March, low in JJAS |
| Sampling | Exactly the real data: 1,542 CGWB wells at their observed (quarterly) months; GRACE ΔGWS for the 6 inland mascons at the real 85 months through the real mascon operator |
| Amplitude | Truth well std 1.8 m (2 m noise reproduces the real 2.7 m spread). GRACE std 38 mm vs real σ 33 mm: **lower SNR than real data (≈1.1 vs ≈2.8)**, so GRACE results here are pessimistic |
| Noise | Wells: Gaussian 0 / 0.25 / 0.5 / 1 / 2 m. GRACE: real σ when noisy |

## 3. What the data can identify (network-free estimators)

Between consecutive readings of a well (lateral flow ignored, ≈2.5%):

  Δh = a(x) ∫ f_R′ dt − b(x) ∫ (g/ḡ − 1) dt,   a = c_R/S_y, b = c_P/S_y

**Structural limits (exact, not numerical):**
- S_y Δh = ∫N is unchanged if S_y, c_R and c_P are all multiplied by the same λ(x). **Wells identify only source/S_y ratios.** Absolute amounts need GRACE, which sees only **mascon means** (~300 km).
- Recharge forcing is 83% one space × time mode (the monsoon). In anomaly form the pumping term −c_P(g/ḡ − 1) is *positive* in the monsoon, like recharge: correlation +0.63 between the two time shapes. **Only the 29% year-to-year part of recharge separates them.**

**Recovery of the identifiable ratios** (relative L2 error at the well locations, mean of 3 noise seeds; pooled = smooth 2-D polynomial fields fitted across all wells; `identifiability_deg{4,8}.json`):

| Well noise | E1 per well, known timing: c_R/S_y · c_P/S_y | E2 pooled, known timing (deg 4 · 8) | E3 pooled, **timing unknown** (deg 4 · 8) |
|---|---|---|---|
| 0 m | 0.01 · 0.02 | 0.09/0.04 · 0.26/0.25 | 0.12/0.11 · 0.34/0.34 |
| 0.5 m | 0.29 · 0.21 | 0.09/0.06 · 0.26/0.25 | 0.13/0.11 · 0.35/0.34 |
| 1 m | 0.59 · 0.42 | 0.10/0.10 · 0.26/0.26 | 0.14/0.14 · 0.36/0.36 |
| **2 m (≈ real)** | 1.17 · 0.83 | 0.13/0.18 · 0.27/0.28 | **0.16/0.20 · 0.38/0.40** |

E3 also recovers the pumping **timing** (correlation 0.96–0.98 with the truth). Pooled pumping/S_y has a ~25% error floor even without noise, although the basis represents the truth to 1.4% (deg 8). The likely cause is the ignored lateral flow leaking through the recharge–pumping collinearity. **Open.**

**Absolute mascon means from GRACE alone** (known timing): recharge coefficient 6% and pumping 3% error without noise; **69% and 76% with the twin's GRACE noise** (pumping bias −9%). Real GRACE has ~2.5× the twin's SNR, so this bounds the real case from below.

**Answer to Q1/Q2 (data):** the data carry the split. A simple pooled estimator gets recharge/S_y to ~20% and pumping/S_y to ~40% at realistic noise, without knowing the pumping timing. Absolute pumping at mascon scale is the weak link and depends on GRACE SNR.

## 4. The inverse PINN on the same twin

Scores: c_P/S_y and c_R/S_y relative L2 at all land cells, mascon-mean pumping, noise-free unless stated (`twin_g1.json`).

| Variant | Residual | c_P/S_y relL2 | c_R/S_y relL2 | Mascon pumping bias | Recharge coef (true 0.13) | PDE loss |
|---|---|---|---|---|---|---|
| v3 (priors on) | pointwise ∂h/∂t | 0.58 | 0.58 | −19% | 0.05 (= prior) | 0.59 |
| v3, no priors | pointwise | 3.18 | 0.71 | +331% | — | 0.51 |
| v4 | **monthly integral** | 2.63 | 0.99 | +291% | 0.002 | 0.004 |
| v4, PDE ×10 | integral | 1.08 | 0.98 | +106% | 0.003 | 0.002 |
| v4 + oracle true timing | integral | 0.65 | 0.96 | −52% | 0.005 | 0.004 |
| v4 + oracle true recharge | integral | 0.91 (corr −0.42) | 0.32 | −20% | (given) | 0.014 |
| v4, Fourier σ = 3 | integral | 0.58 | 0.99 | +81% | 0.0003 | 2.4 (did not train) |

Findings:
1. **v3 returns its priors.** Its real-data pumping (93 mm/yr) is prior-driven and must not be reported.
2. **The integral residual fixes the physics, not the split.** The pointwise ∂h/∂t residual cannot be satisfied by a smooth head network under monthly forcing (PDE loss stuck at 0.5–0.6). The monthly integral form (`physics/water_balance.py`, exact on the twin truth to 0.1%) drives it to 0.002–0.004.
3. **Recharge collapses to ≈0 in every v4 run**, and pumping absorbs its role, even when the true timing is given.
4. **Even with recharge given, the PINN mis-places pumping** (anti-correlated timing, −0.65), while the pooled regression (E3) gets timing and pattern right. The difference: the regression applies the balance to **observed** head changes; the PINN applies it to **its own interpolated heads** at random points, which it can bend between quarterly readings. **Answer to Q2: the limit is the method.**

## 5. Observation-anchored balance (C)

Section 4 suggests anchoring the physics on the data. New loss `weights.well_balance` (`ObservedIncrements` in `physics/water_balance.py`): for every pair of consecutive readings at a **training** well,
S_y(x) Δh_obs = c_R(x) F − c_P(x) ∫(g/ḡ − 1) dt, with F the exact monthly-forcing integral over the interval. That is 25,110 increments. Validation and test wells stay held out. This embeds estimator E3 in the PINN.

| Variant (v4 + balance) | Noise | c_P/S_y relL2 (corr) | c_R/S_y relL2 (corr) | Timing corr | Mascon pumping bias | Recharge coef / S_y (true 0.13 / 0.025) |
|---|---|---|---|---|---|---|
| v4, no balance | 0 | 2.63 (+0.55) | 0.99 (+0.48) | +0.26 | +291% | 0.002 / 0.021 |
| balance ×1 | 0 | 1.21 (+0.86) | 0.59 (+0.29) | +0.64 | +47% | 0.039 / 0.016 |
| **balance ×10** | 0 | **0.25 (+0.91)** | 0.45 (+0.62) | **+0.90** | −50% | 0.037 / 0.012 |
| balance ×1 | 2 m | 1.36 (+0.71) | 0.74 (+0.05) | +0.77 | +36% | 0.021 / 0.013 |
| **balance ×10** | **2 m** | 2.86 (**+0.86**) | 0.44 (+0.35) | **+0.91** | **+6%** | 0.025 / 0.007 |
| *Pooled regression E2 / E3 (reference)* | *0 · 2 m* | *0.25 · 0.27–0.40* | *0.04–0.12 · 0.13–0.20* | *0.97* | — | — |

Findings:
1. **Anchoring the balance on observed head changes is what makes the PINN learn the pumping pattern and timing.** Noise-free it matches the pooled regression on c_P/S_y (0.25). At realistic noise the pattern (corr 0.86) and timing (0.91) survive, and mascon-mean pumping is within +6%.
2. **Levels are still wrong.** Recharge stays 3–5× too low and S_y drifts low (0.007 at 2 m noise), so the ratio *magnitudes* are off even when the patterns are right. Absolute pumping happens to land close at 2 m noise (+6%) but is −50% noise-free, so that agreement is not yet reliable.
3. Remaining suspects: GRACE is fitted through heads in cells **without** wells, where the network is free, so GRACE does not pin S_y as intended; recharge is still partly traded against pumping (collinearity, §3).

## 6. Implications

- The real-data PINN source fields (v1–v3) are not results. The API's `pumping` and `specific_yield` layers are marked experimental (`docs/FRONTEND_HANDOFF.md`).
- Claims must be limited to what is identifiable: source/S_y patterns from wells, absolute amounts only as mascon means from GRACE, with GRACE SNR as the binding constraint.
- Any inverse method for this problem must beat the pooled estimator E3 on the twin before real-data use. It is the reference.
- **Method recommendation:** keep the integral residual *and* the observation-anchored balance (both needed). Next: pin S_y through GRACE more directly (GRACE operator on heads only where wells constrain them, or a GRACE increment balance like the well one), then re-run the full noise sweep. Real data only after recharge level and S_y are recovered on the twin.

## 7. Reproduce

```bash
cd backend
python scripts/make_twin.py                       # truth + synthetic observations (seconds)
python scripts/identifiability_study.py           # E1–E3 + GRACE-only (≈2 min CPU); ID_DEG=8 for degree 8
python scripts/train_aquifer.py --config configs/pinn_inverse_v4.yaml --twin [--well-noise 2] [--set weights.well_balance=1] [--tag name]
python scripts/summarize_twin.py                  # table of all twin runs
```
