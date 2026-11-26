# KB Addendum: Literature Update, Technical Review & Research Gaps

**Companion to:** `project_overview_and_knowledge_base_document.md`
**Prepared:** 26 Nov 2026
**Scope:** Recent work on PINNs and physics-informed ML (2023–2026), measured against the current project design. Covers: (1) technical corrections, (2) a literature update, (3) ranked research gaps, (4) published results we can replicate, (5) a revised evaluation protocol.

> **Verification tags used throughout**
> - **[V]**: confirmed in this review against the publisher page, arXiv, or the dataset record.
> - **[M]**: well-known result cited from memory. Check the exact numbers or venue before putting it in a report or paper.
> - **[?]**: could not be confirmed. Do not cite until it has been traced to a source.

---

## 1. Technical Review of the Current KB (Issues & Fixes)

Ranked by impact on the validity of the results. Each fix is a proposed replacement, not yet applied to the main document.

### 1.1 Critical: GRACE resolution and units

| # | Issue in current KB | Why it matters | Proposed fix |
|---|---|---|---|
| C1 | GRACE JPL Mascon listed as "0.5° (~50 km) native resolution". | The JPL RL06.3 solution is **4,551 equal-area 3° spherical-cap mascons**. They are *delivered* on a 0.5° grid, but neighbouring 0.5° cells are not independent. The 1-σ uncertainty applies to each 3° mascon, and JPL notes that per-pixel uncertainty would be much higher **[V]**. | Record the native resolution as ~3° (~300 km). Treat 0.5° values as samples of a 3° footprint. Use the **CRI-filtered** RL06.3Mv04 version, which JPL recommends for land hydrology **[V]**. |
| C2 | Kriging/bilinear interpolation of all rasters to 0.05°. | Interpolating GRACE roughly 60× below its effective resolution creates fake spatial detail. Training on it teaches the PINN interpolation artefacts. | Keep GRACE at mascon scale and compare it to the model through an **observation operator** (§6.3). Regrid only the higher-resolution streams (ERA5-Land, SMAP). |
| C3 | `L_data` compares predicted hydraulic head *h* (m a.s.l.) directly with GRACE LWE anomaly (`‖h_pred − h_GRACE‖²`). | These are different quantities. GRACE measures the **anomaly of vertically integrated total water storage** (soil moisture + groundwater + surface water + snow), relative to a baseline period. Hydraulic head is an absolute elevation. | Derive the groundwater-storage anomaly: ΔGWS = ΔTWS − ΔSM − ΔSW (− ΔSWE). Link it to head through specific yield: ΔGWS ≈ S_y·Δh for unconfined aquifers. Compare **anomalies**, averaged over the mascon footprint (§6.3). |
| C4 | Metric targets are in "mm LWE" while the model output is head in metres. | The units are inconsistent, and the RMSE target is not clearly defined. | Report head metrics (m) at wells and storage metrics (mm LWE) at mascons separately (§5). |

### 1.2 Critical: Physics formulation

| # | Issue | Fix |
|---|---|---|
| P1 | The equation is written as `S_s ∂h/∂t = ∇·(K(h)∇h) + q` and called "Richards' equation". That is the **saturated** groundwater-flow equation with a head-dependent K. Richards' equation for unsaturated flow needs the moisture-capacity term C(ψ) = dθ/dψ and the gravity term. | Use the **mixed / generalized Richards form** (§6.1) and state the van Genuchten retention curve θ(ψ). The KB currently defines S_e from θ but never gives θ(ψ). |
| P2 | A single 3D (x,y,z,t) domain at regional scale. Horizontal extent is ~10²–10³ km while vertical extent is ~10–100 m. | The extreme aspect ratio makes the PDE stiff in normalised coordinates (each axis min-max scaled to [−1,1] inflates ∂/∂z terms by orders of magnitude). Standard practice, as in MODFLOW-UZF, is a **2D depth-integrated aquifer (Boussinesq/Dupuit) coupled to 1D vertical Richards columns** (§6.2). At minimum, non-dimensionalise each axis with its physical scale and rescale K accordingly. |
| P3 | `q` (recharge − extraction) is treated as a known input. | Groundwater **abstraction (pumping) in India is largely unmetered**. Treating it as known hides the largest uncertainty in the water balance. See research gap **G1**. |
| P4 | The BC loss mentions "zero-flux Dirichlet/Neumann" at bedrock, but `L_BC` contains only the top-surface term. There are no lateral boundary conditions and no **initial condition**. | Zero-flux is a Neumann condition. Add bottom and lateral terms, plus an `L_IC` term (initial head field from well kriging at t₀). Time-dependent PINNs without an initial condition are under-determined. |
| P5 | Peninsular India (Karnataka) is mostly **weathered and fractured hard-rock aquifer** (granite/gneiss). | The Darcy continuum with a smooth K field is questionable at local scale. Treat it as an explicit modelling assumption, and see **G5**. |

### 1.3 Major: Claims and training details

| # | Issue | Fix |
|---|---|---|
| M1 | "Guarantees that model outputs adhere to mass conservation" and "Zero-Hallucination Mass Balance Verification". | A soft PDE penalty does **not** guarantee conservation. Mamud et al. (2024, *Sci. Rep.*) show that PINN local and global mass-balance errors for 1D saturated groundwater flow are **significant compared with finite-volume solutions**, and hyperparameter tuning did not remove them **[V]**. Replace with "penalises" or "encourages", and *measure* conservation (§5). |
| M2 | ε_mass is defined as a **signed** integral of the residual. | Positive and negative errors cancel, so a model can score ~0 while being locally wrong everywhere. Use the local and global norms in §6.5. |
| M3 | "> 85% reduction vs standard LSTM" in mass-conservation error. | An LSTM has no K or S field and no spatial derivatives, so this residual is undefined for it unless a protocol is given. Define the protocol: evaluate the residual with finite differences on the LSTM's gridded output, using the *same* K, S_y, and forcing fields. Otherwise drop the comparison. |
| M4 | The learning-rate-annealing formula updates λ_PDE using ∇L_data / ∇L_PDE, and the hat/bar symbols are undefined. | In Wang, Teng & Perdikaris (2021, *SIAM J. Sci. Comput.*) **[M]**, the weights are applied to the *non-residual* terms: λ̂_i = max\|∇_θ L_PDE\| / mean\|∇_θ L_i\|, then λ_i ← (1−α)λ_i + αλ̂_i. Use that form (§6.4), or adopt the newer methods in §2.1. |
| M5 | 14–90-day forecasting from a coordinate network `h(x,y,z,t)`. | (a) Coordinate PINNs are interpolators in *t*, and extrapolating past the training window is a known failure mode. (b) The forecast needs **future forcing** (P − ET), which the KB does not source. (c) GRACE is monthly and released with latency, so a 14-day GRACE target cannot be evaluated. See **G3**. |
| M6 | Architecture inconsistencies: §4.1 lists only (x,y,z,t) as input and a scalar h as output, while the diagram adds ERA5/SMAP inputs and a θ output. | Choose one design. If forcing enters as input, it is no longer a pure coordinate PINN. It becomes a conditioned / operator model, which is actually preferable for forecasting (G3). |
| M7 | Latin Hypercube collocation is non-adaptive. | Residual-based adaptive sampling (RAR-D, R3) consistently helps on stiff problems (§2.1). |
| M8 | SMAP L4 is treated as an observation. | SPL4SMGP is a **model-assimilation product**, not a direct retrieval. Note the circularity if it is also used to remove ΔSM from GRACE. |

### 1.4 Reference-list audit

| Ref | Status | Action |
|---|---|---|
| [1] Entekhabi 2010; [2] Karpatne 2017; [3] Raissi 2019; [4] Rodell 2009; [5] Tartakovsky 2020; [6] Tapley 2004; [8] Karniadakis 2021 | Well-known, real papers **[M]** | Keep |
| [7] Zou, Long & Zhao (2020), "Neural network solution of Richards' equation", *WRR* 56(7) | **[?] Not found** | Replace with Bandai & Ghezzehei (2021) *WRR* 57, e2020WR027642 **[V]** and Bandai & Ghezzehei (2022) *HESS* 26, 4469 **[V]** |
| [9] Chen, Li, Zhang & Ni (2016), *J. Hydrol. Eng.* 21(4) | **[?] Not found** | Replace with a verified GRACE−GLDAS groundwater-separation study, e.g. Mo et al. (2016) *NHESS* 16, 469 **[V]** |
| [10] Kolluru, Sharma & Kumar (2024), *J. Hydrol.* 628, 130500 | **[?] Not found** | Replace with Wunsch, Liesch & Broda (2021) *HESS* 25, 1671 **[V]**, or Chidepudi et al. (2025) *HESS* 29, 841 **[V]** |

> References that cannot be traced are a serious problem in a submitted report. Look up each DOI before submission.

### 1.5 Data-continuity risk

SMAP and GRACE-FO are both listed among the missions under NASA's **2026 Earth Science Senior Review** for FY2027–2029 extension **[V]**, in a period of proposed Earth-science mission terminations. Plan fallbacks now: ERA5-Land or ESA-CCI soil moisture in place of SMAP, and an ML-reconstructed TWS product (e.g. GRAiCE, §2.4) to fill any GRACE-FO gap.

---

## 2. Literature Update (2023–2026)

### 2.1 PINN training, optimisation and architecture

| Development | Key result | Relevance to us |
|---|---|---|
| **Gradient alignment & SOAP**: Wang, Bhartari, Li & Perdikaris, *NeurIPS 2025* (arXiv 2502.00604) **[V]** | Gradient conflicts between loss terms are a main bottleneck. Quasi-second-order optimisers reduce them. **SOAP** gives state-of-the-art results on 10 PDE benchmarks, with 2–10× accuracy gains over prior methods (authors' own claim). Code is in `jaxpi` (branch `pirate`). | Our model has four competing loss terms (data, PDE, BC, IC). Test SOAP against Adam → L-BFGS as an ablation. |
| **PirateNets**: Wang, Li, Chen & Perdikaris, *JMLR* 25(402), 2024 **[V]** | Adaptive residual connections let deep PINNs start shallow and deepen as they train. This fixes poor trainability of deep-MLP derivatives. | Our 8×128 MLP is exactly the "deep MLP" regime PirateNets targets. Use it as a drop-in backbone. |
| **Separable PINNs (SPINN)**: Cho et al., *NeurIPS 2023* **[V]** | Per-axis sub-networks. Up to **62× wall-clock** and 1,394× FLOP savings on (3+1)-d PDEs. | Our problem is (3+1)-d, so this is the most direct compute fix. |
| **Causal training**: Wang, Sankaran & Perdikaris, *CMAME* 2024 **[M]** | Weights residuals by time so the early-time solution is learned first. | Needed for long transient simulations. |
| **Adaptive sampling (RAR-D)**: Wu et al., *CMAME* 2023; **R3**: Daw et al., *ICML* 2023 **[M]** | Residual-driven collocation beats uniform/LHS sampling on stiff problems. | Replace LHS (M7). |
| **Loss-landscape study**: Rathore et al., *ICML* 2024 **[M]** | Adam → L-BFGS works better than either alone. Proposes NysNewton-CG for a further refinement step. | Supports our two-stage strategy, with an upgrade available. |
| **Benchmarks**: PINNacle (Hao et al., *NeurIPS* 2024 D&B) **[M]** | Standardised PINN benchmark suite. | Gives reference numbers for sanity checks. |
| **PIKAN** (Kolmogorov–Arnold networks): Shukla et al., *CMAME* 2024; review arXiv 2410.13228 **[V]** | KAN backbones are competitive on some PDEs but have no clear general advantage. | Optional ablation only. |

### 2.2 Groundwater and soil-water PINNs

| Work | Key result | Relevance |
|---|---|---|
| **Review: PINNs in groundwater science**, *Environ. Earth Sci.* 2026, DOI 10.1007/s12665-026-12866-9 **[V]** | Bibliometric review of 2019–2025 work. Hotspots: flow and seepage simulation, multi-physics coupling, **parameter inversion**. Bottlenecks: training stability, compute cost, **boundary-condition enforcement**. Roadmap: weak forms, neural operators, hybrid solvers, UQ. | Our gaps (§3) line up with its stated bottlenecks. Cite it as the field's own statement of the problems. |
| **Mamud et al. 2024**, *Sci. Rep.*, DOI 10.1038/s41598-024-65472-9 **[V]** | PINN mass-balance errors are significant compared with finite volume, and tuning does not fix them. | Directly undermines the KB's "guaranteed conservation" claim. We can replicate and improve on it (R2). |
| **Bandai & Ghezzehei 2021** (*WRR*) and **2022** (*HESS*, domain decomposition for layered soils) **[V]**; **Bandai et al. 2024** (*WRR* 60(7), learning constitutive relations) **[V]** | Monotonicity-constrained PINNs recover the retention curve and K(ψ) from θ data. | Template for inverse estimation of van Genuchten parameters. |
| **Đepina et al. 2022**, *Georisk* **[V]** | A single-network PINN for Richards' equation, with inverse van Genuchten estimation. | Simple baseline for the inverse problem. |
| **Li et al. 2025**, *Sci. Rep.* **[V]** | Data-fusion PINN coupled with HYDRUS-1D for infiltration. | HYDRUS-1D as the reference solver. |
| **Salis et al. 2026**, arXiv 2603.25779 (STAINet) **[V]** | Attention model for **weekly groundwater levels at arbitrary locations**. Physics-guided variants inject the groundwater-flow equation and estimate its components. | The closest recent competitor to our forecasting goal. Use as a baseline or design reference. |
| **EGU26 abstracts from Indian groups** (IIT BHU: derivative-enhanced PINNs with unknown aquifer properties; IIT Hyderabad: PI-XNET hydraulic tomography in fractured aquifers) **[V]** | Indian groups are working on parameter inversion in data-sparse and fractured aquifers. | Related work. Neither paper inverts for **pumping volumes**. |

### 2.3 Operator learning and forecasting

| Work | Relevance |
|---|---|
| Physics-informed DeepONet (Wang, Wang & Perdikaris, *Sci. Adv.* 2021) **[M]**; FNO (Li et al., *ICLR* 2021) **[M]** | Maps forcing fields to the solution. Avoids retraining for every new forcing scenario, which is what forecasting needs. |
| **TI-DeepONet** (learnable time integration for long-term extrapolation) **[V]** | Reports large reductions in extrapolation error compared with autoregressive and fixed-horizon operators. |
| Zhu, Zhang, Jiao, Karniadakis & Lu: DeepONet extrapolation study **[V]** | Extrapolation error grows outside the training distribution. Fine-tuning with physics and sparse data helps. This is the strategy G3 uses. |
| Physics-informed DeepONet for shallow-water hydraulics, arXiv 2601.08086 **[V]** | Physics constraints slow error growth out of distribution, at a small in-distribution cost. This is the trade-off we should measure. |

### 2.4 GRACE reconstruction, downscaling and drought indices

| Work | Relevance |
|---|---|
| **GRAiCE**, *Sci. Data* 2025 **[V]** | LSTM reconstruction of TWS anomalies. A gap-filler and a baseline. |
| **ST-GNN with water-balance physics loss** (South America, arXiv 2606.23833) **[V]**: check the version date before citing | A physics loss from the terrestrial water balance improves plausibility where data are sparse. This is the closest work to our GRACE side, but it reconstructs **TWS**, not groundwater head. |
| Mo et al. 2025, *GRL*: near-real-time TWS and drought monitoring **[V]** | Addresses GRACE latency, which matters for M5. |
| **GGDI**: Thomas et al. 2017, *Remote Sens. Environ.* **[V]**; **Akl, Thomas & Clarke 2025** re-evaluation **[V]** | The standard GRACE groundwater-drought index. The 2025 paper shows many applications ignore the **surface-water** contribution, which directly supports the C3 fix. |
| GRACE-DSI: Zhao et al. 2017, *J. Hydrometeorol.* **[V]** | An alternative drought-severity index. |

### 2.5 Indian groundwater context

| Work | Relevance |
|---|---|
| **Bhattarai et al. 2023**, *Sci. Adv.*, DOI 10.1126/sciadv.adi1401 **[V]** | Farmers respond to warming by **pumping more**. Depletion could roughly triple by 2041–2080 under business as usual. Abstraction is the climate-sensitive term we are missing (P3). |
| University of Waterloo, "groundwater recovery paradox in South India" **[V]** | In hard-rock systems, **water-level trends are inadequate stress metrics**. Proposes **defunct-well and dry-well counts**. GRACE captures the regional trend but misses local hotspots. Motivates G5. |
| Krishna and Cauvery basin GRACE studies **[V]** | Regional precedent covering Karnataka. |

### 2.6 Differentiable hydrology (the competing paradigm)

Shen et al. 2023 (*Nat. Rev. Earth Environ.*) and Feng et al. 2023 (*HESS*) **[V]**: "δ models" embed a process model (HBV) and learn its parameters with neural networks. They approach LSTM accuracy and extrapolate better to ungauged regions. A **differentiable Boussinesq/bucket groundwater model** is a strong, cheaper alternative to a full PINN and should be in the comparison table.

---

## 3. Research Gaps (ranked)

Ranking = novelty (from the searches in this review) × feasibility for a 4-person UG team over 1 year.

### G1 (primary recommendation): Inverse PINN for unmetered groundwater abstraction, constrained by a footprint-aware GRACE operator

- **Gap.** Groundwater PINN work focuses on forward simulation and *hydraulic-parameter* inversion (K, S). Our searches found **no PINN that infers spatially distributed pumping** from GRACE and well data in India. The Indian EGU26 work inverts aquifer properties, not abstraction. Meanwhile, abstraction is the dominant and climate-sensitive term (Bhattarai 2023).
- **Contribution.** Learn a second network P_θ(x,y,t) ≥ 0 (softplus output) for pumping and a field S_y(x,y) alongside h. Constraints:
  1. Well heads (point data).
  2. A **mascon-averaged GRACE ΔGWS observation operator** weighted by GRACE 1-σ (§6.3), which fixes C1–C3.
  3. A 2D Boussinesq PDE residual (§6.2).
  4. Priors: pumping concentrated in the dry/rabi season and correlated with irrigated cropland.
- **Validation.**
  1. Synthetic twin first: generate data with MODFLOW or FloPy using a known pumping field, then measure how well it is recovered.
  2. Real case: compare the inferred annual draft with the district or taluk-level **groundwater draft estimates in CGWB's Dynamic Ground Water Resources assessments**.
  3. Held-out-well NSE.
- **Metrics.** Pumping-field recovery on the synthetic twin (relative L2, correlation). District draft correlation and bias on real data. Improvement in head NSE at held-out wells compared with a model that treats q as known.

### G2: Measuring and enforcing mass conservation

- **Gap.** Mamud et al. (2024) show the problem in **1D saturated flow** only. No one has quantified it for 2D/3D *variably saturated* regional PINNs, or compared fixes on the same benchmark.
- **Contribution.** Replicate Mamud et al. (R2). Then compare four variants on their benchmark and on ours:
  1. Vanilla soft-constraint PINN.
  2. A **finite-volume / integral (weak-form) residual** over control volumes.
  3. A flux-form, conservative-by-construction output (e.g. cPINN-style flux continuity, or predicting flux and storage jointly).
  4. SOAP optimiser plus RAR-D sampling.
- **Metrics.** Local and global mass-balance error (§6.5) as a headline number, next to accuracy. This *replaces* the ill-defined ">85% vs LSTM" target.

### G3: Honest forecasting with forcing-conditioned physics models

- **Gap.** Coordinate PINNs cannot forecast past the training window. Recent operator work (TI-DeepONet, PI-DeepONet) addresses extrapolation in hydraulics and generic PDEs, but rarely for **groundwater with monthly GRACE plus sparse wells**. Groundwater ML papers seldom report skill against **persistence**, which is a strong baseline because groundwater is highly autocorrelated.
- **Contribution.** A physics-informed operator (DeepONet/FNO) conditioned on the forcing history (P, ET, and optionally a pumping proxy), trained with the PDE residual. Feed it seasonal forecast forcing (e.g. ECMWF seasonal products) for 1–3-month horizons. Compare against persistence, climatology, LSTM, STAINet-style models, and a differentiable bucket model.
- **Metrics.** Skill score relative to persistence and to climatology, by lead time (§5.2).

### G4: Probabilistic drought early warning

- **Gap.** The KB produces single deterministic maps. Drought management needs calibrated *probabilities* of crossing a GGDI threshold.
- **Contribution.** A deep ensemble (cheapest option) or B-PINN. Convert outputs to GGDI and fix the surface-water contribution (Akl et al. 2025). Issue exceedance probabilities.
- **Metrics.** CRPS, prediction-interval coverage, reliability diagram. POD, FAR and CSI for drought-onset events.

### G5 (exploratory): Hard-rock aquifer stress indicators

- **Gap.** In South-Indian hard rock, water-level trends are poor stress metrics. Dry- and defunct-well fractions have been proposed instead (Waterloo study). No physics-ML model predicts those indicators.
- **Contribution.** Add a classification head that predicts P(well dry | h, local aquifer thickness). Validate against well-failure data where it is available.

### G6 (engineering): Making (3+1)-d tractable

- **Contribution.** Benchmark SPINN and PirateNet backbones against the 8×128 MLP on our domain. Report wall-clock time, GPU memory, and accuracy. This is low novelty but a useful, publishable systems result.

---

## 4. Replication Plan (published results to reproduce)

Do these **before** the real-data case study, in order. Each one tests a part of the pipeline.

| ID | Target | Published reference | What we replicate | Pass criterion |
|---|---|---|---|---|
| **R0** | Viscous Burgers' equation (forward) | Raissi et al. 2019, *JCP* **[M]**: relative L2 ≈ 6.7×10⁻⁴ | Basic PINN, autograd, Adam → L-BFGS | Same order of magnitude (≤ ~10⁻³) |
| **R1** | 3D transient Richards, analytic solution | Tracy 2006, *WRR*, DOI 10.1029/2005WR004638 **[V]**. Exact solutions use Gardner exponential K. Python implementation: `gwassess` (PyPI) **[V]** | Our Richards residual, BCs and IC on a known exact solution | Relative L2 < 10⁻²; mass-balance error reported |
| **R2** | 1D saturated groundwater mass balance | Mamud et al. 2024, *Sci. Rep.* **[V]** | Their finding that PINN mass-balance error ≫ finite volume. Then **improve on it** with G2 variants. | Reproduce the gap, then show a measured reduction. This is a direct "replicate the metric, then beat it" result. |
| **R3** | Inverse van Genuchten / constitutive relations from θ | Bandai & Ghezzehei 2021 (*WRR*) **[V]** | Recover θ(ψ) and K(ψ) from synthetic θ profiles | Parameter error within the ranges they report |
| **R4** | Theis pumping-test inversion | Theis (1935) analytic solution **[M]** | Recover transmissivity T and storativity S from drawdown, the core of G1 | < 5% parameter error on noise-free data; degradation curve with noise |
| **R5** | Groundwater-level forecasting baselines | Wunsch, Liesch & Broda 2021, *HESS* 25, 1671 **[V]**. Code and data on Zenodo: 17 wells, Upper Rhine Graben | Their LSTM, CNN and NARX NSE values, as a verified baseline harness | Match their reported NSE within run-to-run spread, then reuse the harness on Karnataka wells |
| **R6** | GRACE groundwater drought index | Thomas et al. 2017 (*RSE*) **[V]**, with the Akl et al. 2025 correction **[V]** | Compute GGDI over the study basin, with and without surface-water removal | Drought years match documented events |

---

## 5. Revised Evaluation Protocol (proposed replacement for KB §5)

### 5.1 Data splits

1. **Temporal hold-out:** the last 24 months.
2. **Spatial hold-out:** leave-wells-out by spatial blocks, not random wells, which leak information.
3. **Extreme-event hold-out:** hold out at least one documented drought year in the study region to test out-of-distribution behaviour. This is the main claim against pure ML, so test it directly.

### 5.2 Metrics

| Category | Metric | Where | Notes |
|---|---|---|---|
| Accuracy (head) | RMSE (m), **NSE**, **KGE** | Held-out wells, anomalies | NSE and KGE are the hydrology standard, so reviewers will expect them |
| Accuracy (storage) | RMSE (mm LWE) **and** RMSE / σ_GRACE | Mascon scale, *after* the observation operator | A ratio of ~1 means the model is at GRACE noise. Targets below GRACE's 1-σ (check the RL06.3 uncertainty field for our mascons) are not meaningful |
| Forecast skill | SS = 1 − MSE_model / MSE_ref, with ref = persistence and climatology | By lead time (1, 2, 3 months) | SS > 0 against persistence is the minimum bar |
| Physics: local | e_loc, the control-volume flux imbalance (§6.5) | Collocation grid | Absolute-value norm, no cancellation |
| Physics: global | e_glob, domain water-balance closure (§6.5) | Whole basin, per year | Compare against MODFLOW or FloPy on the same grid |
| Physical plausibility | Violation rate: θ ∉ [θ_r, θ_s], S_y ∉ prior range, pumping < 0 | All outputs | Should be 0% by construction for bounded outputs |
| Probabilistic | CRPS; 90% interval coverage | Wells and mascons | G4 |
| Drought events | POD, FAR, CSI for GGDI threshold crossings | Basin, monthly | G4 |
| Inverse (G1) | Relative L2 of the recovered pumping field (synthetic); correlation and bias against CGWB district draft (real) | — | — |
| Cost | GPU-hours to train; inference time; compared with a MODFLOW run | — | G6 |

### 5.3 Required baselines

Persistence · Climatology · LSTM · ConvLSTM · XGBoost · MODFLOW (or FloPy) · differentiable bucket / Boussinesq δ-model · STAINet-style physics-guided model (if code is available).

---

## 6. Corrected Equations (proposed replacements)

### 6.1 Generalized (mixed-form) Richards' equation, vadose zone

With pressure head ψ, elevation z, hydraulic head h = ψ + z:

$$\frac{\partial \theta(\psi)}{\partial t} + S_w S_s \frac{\partial \psi}{\partial t} = \nabla\cdot\big[K(\psi)\,\nabla(\psi + z)\big] + q$$

Van Genuchten retention (ψ < 0), with m = 1 − 1/n:

$$\theta(\psi) = \theta_r + (\theta_s - \theta_r)\,\big[1 + (\alpha|\psi|)^n\big]^{-m}, \qquad S_e = \frac{\theta-\theta_r}{\theta_s-\theta_r}$$

and θ = θ_s for ψ ≥ 0. The Mualem K(S_e) already in the KB is correct.

### 6.2 Recommended reduced model: 2D unconfined aquifer (Boussinesq) + 1D vadose columns

$$S_y(x,y)\,\frac{\partial h}{\partial t} = \nabla_{xy}\cdot\big[K(x,y)\,(h - z_b)\,\nabla_{xy} h\big] + R(x,y,t) - P(x,y,t)$$

R is recharge, the bottom flux of the 1D Richards columns or a simpler recharge model. P ≥ 0 is pumping, unknown in G1. z_b is the aquifer base.

### 6.3 Footprint-aware GRACE observation operator

Observed groundwater-storage anomaly for mascon M:

$$\Delta GWS^{obs}_M(t) = \Delta TWS_M(t) - \Delta SM_M(t) - \Delta SW_M(t)\;[-\,\Delta SWE_M(t)]$$

Model-predicted value, averaged over the mascon's area A_M, with h̄ the baseline-period mean:

$$\Delta GWS^{pred}_M(t) = \frac{1}{|A_M|}\int_{A_M} S_y(x,y)\,\big[h(x,y,t) - \bar h(x,y)\big]\,dA$$

Loss weighted by GRACE uncertainty:

$$\mathcal{L}_{GRACE} = \frac{1}{N_M N_t}\sum_{M,t}\frac{\big(\Delta GWS^{pred}_M - \Delta GWS^{obs}_M\big)^2}{\sigma_M^2}$$

### 6.4 Full loss with initial condition and correct annealing

$$\mathcal{L} = \lambda_{w}\mathcal{L}_{wells} + \lambda_{G}\mathcal{L}_{GRACE} + \mathcal{L}_{PDE} + \lambda_{BC}\mathcal{L}_{BC} + \lambda_{IC}\mathcal{L}_{IC}$$

Annealing per Wang et al. 2021, for each non-residual term i ∈ {w, G, BC, IC}:

$$\hat\lambda_i = \frac{\max_\theta |\nabla_\theta \mathcal{L}_{PDE}|}{\overline{|\nabla_\theta \mathcal{L}_i|}}, \qquad \lambda_i \leftarrow (1-\alpha)\lambda_i + \alpha\hat\lambda_i,\quad \alpha \approx 0.9$$

Or replace this with the NTK-based or SOAP approaches in §2.1.

### 6.5 Mass-balance error definitions (replace signed ε_mass)

Local, over N_cv control volumes V_k with outward normal **n**:

$$e_{loc} = \frac{1}{N_{cv}}\sum_{k}\frac{\Big|\int_{V_k} S_y \partial_t h\,dV - \oint_{\partial V_k} K\nabla h\cdot\mathbf n\,dS - \int_{V_k}(R-P)\,dV\Big|}{\int_{V_k}|R - P|\,dV + \epsilon}$$

Global, for the basin Ω over period [t₀, t₁]:

$$e_{glob} = \frac{\big|\Delta S_\Omega - \int_{t_0}^{t_1}\!\big(Q_{in} - Q_{out} + R_\Omega - P_\Omega\big)\,dt\big|}{\int_{t_0}^{t_1}\!\big(|Q_{in}| + |R_\Omega|\big)\,dt}$$

---

## 7. Suggested Revised Project Roadmap

| Phase | Work | Output |
|---|---|---|
| 1. Verification | R0, R1, R4 | Pipeline validated on known solutions |
| 2. Replicate & improve | R2 → G2 variants; R3 | **First paper-quality result:** a measured mass-balance improvement over Mamud et al. (2024) |
| 3. Synthetic inverse | G1 on a FloPy twin with a known pumping field, using a synthetic GRACE operator | Recovery metrics for pumping |
| 4. Real case study | One Karnataka basin or sub-basin: wells + GRACE + ERA5-Land; R5 baselines; R6 GGDI | G1 on real data, compared with CGWB draft estimates |
| 5. Forecast & UQ (stretch) | G3 operator model + G4 ensembles | Skill vs persistence; CRPS; drought CSI |

**Recommended thesis framing.** Lead with **G1 + G2**: *"A mass-conservation-audited, physics-informed inverse model that separates GRACE groundwater depletion into recharge and unmetered abstraction in hard-rock South India."* The searches suggest it is novel, it fixes the KB's main technical flaws, and it rests on replications (R2, R4) that guarantee publishable intermediate results even if the real-data phase is hard.

---

## 8. Sources Consulted in This Review

- JPL GRACE mascons overview: https://grace.jpl.nasa.gov/data/get-data/jpl_global_mascons/
- PO.DAAC RL06.3Mv04 dataset: https://podaac.jpl.nasa.gov/dataset/TELLUS_GRAC-GRFO_MASCON_GRID_RL06.3_V4
- Wang et al. 2025, Gradient alignment / SOAP: https://arxiv.org/abs/2502.00604
- PirateNets (JMLR 2024): https://jmlr.org/papers/v25/24-0313.html
- Separable PINNs (NeurIPS 2023): https://arxiv.org/abs/2306.15969
- From PINNs to PIKANs (review): https://arxiv.org/html/2410.13228v1
- PINNs in groundwater science review (Environ. Earth Sci. 2026): https://link.springer.com/article/10.1007/s12665-026-12866-9
- Mamud et al. 2024, mass-balance errors: https://www.ncbi.nlm.nih.gov/pmc/articles/PMC11229513/
- Bandai & Ghezzehei 2022 (HESS): https://hess.copernicus.org/articles/26/4469/2022/
- Bandai et al. 2024 (WRR), constitutive relations: https://www.pnnl.gov/publications/learning-constitutive-relations-soil-moisture-data-physically-constrained-neural
- Li et al. 2025 (Sci. Rep.), PINN + HYDRUS-1D: https://doaj.org/article/1e22c8ce558c46739a76112eadb478be
- Salis et al. 2026, STAINet: https://arxiv.org/abs/2603.25779
- EGU26-896: https://meetingorganizer.copernicus.org/EGU26/EGU26-896.html · EGU26-105: https://meetingorganizer.copernicus.org/EGU26/EGU26-105.html
- PI-DeepONet for hydraulics: https://arxiv.org/abs/2601.08086
- TI-DeepONet: https://par.nsf.gov/biblio/10712391-ti-deeponet-learnable-time-integration-stable-long-term-extrapolation
- GRAiCE (Sci. Data 2025): https://www.nature.com/articles/s41597-025-04403-3
- ST-GNN GRACE reconstruction: https://arxiv.org/abs/2606.23833
- Mo et al. 2025 (GRL): https://agupubs.onlinelibrary.wiley.com/doi/10.1029/2024GL112677
- GGDI (Thomas et al. 2017): https://vivo.colorado.edu/display/pubid_235364 · GGDI revisited: https://discovery.ucl.ac.uk/id/eprint/10219724/
- Bhattarai et al. 2023 (Sci. Adv.): https://eos.org/articles/rates-of-groundwater-depletion-in-india-could-triple-by-midcentury
- Groundwater recovery paradox, South India: https://uwaterloo.ca/water-institute-research/node/78
- Tracy 2006 analytic Richards solutions: https://zendy.io/title/10.1029/2005wr004638 · gwassess: https://pypi.org/project/gwassess/
- Wunsch et al. 2021 (HESS): https://hess.copernicus.org/articles/25/1671/2021/
- Chidepudi et al. 2025 (HESS): https://hess.copernicus.org/articles/29/841/2025/
- Differentiable modelling (Shen et al. 2023): https://par.nsf.gov/servlets/purl/10431432 · Feng et al. 2023: https://hess.copernicus.org/articles/27/2357/2023/
- NASA 2026 ESD Senior Review call: https://assets.science.nasa.gov/content/dam/science/esd/earth-science-division/senior-reviews/2026/2026%20ESD%20Senior%20Review%20Call%20for%20Proposals_DRAFT20251219.pdf
