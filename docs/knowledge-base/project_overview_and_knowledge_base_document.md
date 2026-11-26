# Project Knowledge Base (KB) & Technical Architecture Document

**Project Title:** Physics-Informed Neural Networks (PINNs) for Regional Aquifer & Drought Forecasting  
**Institution:** RV College of Engineering®  
**Department:** Department of Computer Science & Engineering / AI & ML  
**Academic Year:** 2025-26  
**Team Identification:** Team 44  
* **Team Members:** Shriram M Dasappanavar (1RV24CS270), Skanda S (1RV24CS275), Tushar P (1RV24CS305), Vishwaradhya S Aiholli (1RV24CS321)  
* **Faculty Mentor:** Prof. Manasa M, Assistant Professor  

---

## 1. Executive Project Overview

### 1.1 Context & Motivation
Macro-scale environmental modeling requires accurate forecasting of deep groundwater depletion, aquifer recharge dynamics, and severe regional drought events months in advance. Environmental protection agencies and regional water resource management bodies have traditionally relied on two contrasting paradigms:

1. **Numerical Hydrogeological Solvers (e.g., MODFLOW):** These enforce physical mass conservation using spatial grid discretizations of partial differential equations (PDEs). However, they demand dense spatial parameterization (e.g., hydraulic conductivity maps), high computational overhead, and struggle to dynamically ingest high-dimensional multi-spectral satellite streams.
2. **Standard Machine Learning Models (e.g., LSTMs, Random Forests, CNNs):** Purely data-driven approaches excel at processing satellite imagery and temporal reanalysis grids. However, because they lack physical domain knowledge, they act as black-box interpolators. Under novel climate extremes (out-of-distribution events), they generate unphysical predictions—such as mass creation/destruction or violation of non-negative pressure head constraints.

### 1.2 Proposed Solution: PINN-Based Subsurface Framework
This project implements a **Physics-Informed Neural Network (PINN)** framework that unifies deep learning pattern recognition with physical conservation laws. By parameterizing space-time coordinates $(x, y, z, t)$ as continuous inputs to a deep neural network, the system outputs scalar fields for hydraulic head $h(x, y, z, t)$ and root-zone soil moisture $\theta(x, y, z, t)$.

Using **PyTorch Automatic Differentiation (`autograd`)**, exact analytical partial derivatives ($\frac{\partial h}{\partial t}$, $\nabla h$, $\nabla^2 h$) are computed directly from the neural network representation. The residual of 3D Richards' Equation and Darcy's Law is evaluated at thousands of domain collocation points and embedded directly into the neural network's loss function:

$$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{data}} + \lambda_{\text{PDE}} \mathcal{L}_{\text{PDE}} + \lambda_{\text{BC}} \mathcal{L}_{\text{BC}}$$

This multi-objective loss optimization guarantees that model outputs adhere to mass conservation principles while remaining aligned with empirical satellite observations and piezometric borehole data.

---

## 2. Multi-Modal Data Ingestion & Feature Engineering

The system ingests four primary heterogeneous dataset streams across diverse spatial and temporal resolutions:

### 2.1 Dataset Specifications

| Data Stream | Source / Mission | Primary Metric | Native Spatial Resolution | Temporal Frequency | Function in PINN Pipeline |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Terrestrial Water Storage (TWS)** | NASA GRACE / GRACE-FO (JPL Mascon RL06.3) | Liquid Water Equivalent (LWE) thickness anomaly ($m$) | $0.5^\circ \times 0.5^\circ$ (~50 km) | Monthly | Deep regional mass anomaly supervision ($\mathcal{L}_{\text{data}}$) |
| **Root-Zone Soil Moisture** | NASA SMAP (Level-4 SPL4SMGP) | Volumetric Soil Moisture ($\text{m}^3/\text{m}^3$) | $9\text{ km} \times 9\text{ km}$ grid | 3-Hourly | Upper surface boundary condition ($q_{\text{top}}$) |
| **Atmospheric Forcing** | Copernicus ERA5-Land Reanalysis | Total Precipitation ($P$), Actual Evapotranspiration ($ET$) | $0.1^\circ \times 0.1^\circ$ (~9 km) | Hourly | Surface net flux source/sink terms ($q = P - ET$) |
| **Piezometric Water Level** | State Ground Water Board (Borehole Logs) | Hydraulic Head ($h_{\text{obs}}$ in meters above sea level) | Point observations | Weekly / Monthly | Ground-truth localized spatial supervision ($\mathcal{L}_{\text{data}}$) |

### 2.2 Preprocessing & Feature Engineering Pipeline

1. **Spatial Alignment & Interpolation:**
   * All spatial rasters are parsed using Python `xarray` and `netcdf4`.
   * Spatial domains are unified via **Ordinary Kriging** and bilinear interpolation onto a regular $0.05^\circ \times 0.05^\circ$ coordinate grid.
2. **Coordinate Normalization:**
   * Spatial coordinates $(x, y, z)$ are scaled to $[-1, 1]$ using Min-Max transformation:
     $$x_{\text{norm}} = \frac{2(x - x_{\text{min}})}{x_{\text{max}} - x_{\text{min}}} - 1$$
   * Temporal index $t$ is continuous, calculated as elapsed days from epoch $t_0$.
3. **Outlier Filtering & Imputation:**
   * Temporal telemetry undergoes rolling $Z$-score anomaly removal ($|Z| > 3.5$).
   * Missing observations are imputed using Spatio-Temporal Gaussian Process Regression (GPR).

---

## 3. Mathematical Formulation & Physics Loss Design

### 3.1 Governing Subsurface Fluid Equations

Unsaturated and saturated groundwater flow in a 3D heterogeneous porous medium is governed by **Richards' Equation**:

$$S_s \frac{\partial h}{\partial t} = \nabla \cdot \left( K(h) \nabla h \right) + q(x, y, z, t)$$

Where:
* $h(x, y, z, t)$: Hydraulic head ($m$).
* $S_s$: Specific storage coefficient ($m^{-1}$).
* $K(h)$: Hydraulic conductivity tensor ($m/\text{day}$).
* $q(x, y, z, t)$: Volumetric source/sink term per unit volume ($\text{day}^{-1}$), representing recharge from surface infiltration minus groundwater extraction.

Unsaturated hydraulic conductivity $K(h)$ is parameterized using the **van Genuchten-Mualem** soil water retention model:

$$K(h) = K_{\text{sat}} S_e^l \left[ 1 - \left( 1 - S_e^{1/m} \right)^m \right]^2$$

Where $S_e$ is effective saturation $S_e = \frac{\theta - \theta_r}{\theta_s - \theta_r}$, and $\alpha, n, m, l$ are empirical soil morphology constants.

### 3.2 PyTorch Loss Function Architecture

The total loss minimized during backpropagation comprises three distinct terms:

$$\mathcal{L}_{\text{total}}(\theta) = \mathcal{L}_{\text{data}}(\theta) + \lambda_{\text{PDE}} \mathcal{L}_{\text{PDE}}(\theta) + \lambda_{\text{BC}} \mathcal{L}_{\text{BC}}(\theta)$$

#### A. Empirical Data Loss ($\mathcal{L}_{\text{data}}$)
Evaluates spatial-temporal error against GRACE satellite anomalies and borehole well measurements across $N_d$ sparse observations:

$$\mathcal{L}_{\text{data}} = \frac{1}{N_d} \sum_{i=1}^{N_d} \left| h_\theta(x_i, y_i, z_i, t_i) - h_{\text{obs}, i} \right|^2$$

#### B. Physics Residual Loss ($\mathcal{L}_{\text{PDE}}$)
Evaluated over $N_p$ randomly sampled domain collocation points generated via **Latin Hypercube Sampling (LHS)**:

$$\mathcal{L}_{\text{PDE}} = \frac{1}{N_p} \sum_{j=1}^{N_p} \left| S_s \frac{\partial h_\theta}{\partial t} - \nabla \cdot \left( K(h_\theta) \nabla h_\theta \right) - q \right|^2_{\Big(x_j, y_j, z_j, t_j\Big)}$$

#### C. Boundary Condition Loss ($\mathcal{L}_{\text{BC}}$)
Enforces Neumann flux balance at the land surface using SMAP soil moisture infiltration rates and zero-flux (impermeable bedrock) Dirichlet/Neumann conditions at the bottom boundary $z_{\text{bedrock}}$:

$$\mathcal{L}_{\text{BC}} = \frac{1}{N_b} \sum_{k=1}^{N_b} \left| -K(h_\theta) \frac{\partial h_\theta}{\partial z} - q_{\text{surface}} \right|^2_{\Big(x_k, y_k, z_{\text{top}}, t_k\Big)}$$

---

## 4. PINN Model Architecture & Training Protocol

```
+-----------------------------------------------------------------------------------+
|                               DATA INGESTION LAYER                                |
|  +-----------------------+   +----------------------+   +----------------------+  |
|  |   NASA GRACE/GRACE-FO |   |  NASA SMAP / Sentinel|   |  Copernicus ERA5-Land|  |
|  | (Terrestrial Storage) |   | (Soil Moisture Grids)|   | (Precipitation & ET) |  |
|  +-----------+-----------+   +----------+-----------+   +----------+-----------+  |
+--------------|--------------------------|--------------------------|--------------+
               |                          |                          |
               +-------------------+      |      +-------------------+
                                   v      v      v
+-----------------------------------------------------------------------------------+
|                         PREPROCESSING & COORDINATE MAPPING                        |
|   Extract NetCDF Grids -> Form Spatio-Temporal Input Vectors (x, y, z, t)         |
|   Standardize Telemetry & Geoid Parameters -> Build Spatial Grid Masks             |
+------------------------------------------+----------------------------------------+
                                           |
                                           v
+-----------------------------------------------------------------------------------+
|                            PINN NEURAL ARCHITECTURE                               |
|   Input Coordinates (x, y, z, t) + Atmospheric Forcing (ERA5, SMAP)                |
|   Dense MLP Backbone with Periodic (Siren/Fourier) Embeddings & Swish Activations |
|   Outputs: Predicted Hydraulic Head h(x,y,z,t) & Moisture Field θ(x,y,z,t)        |
+------------------------------------------+----------------------------------------+
                                           |
                    +----------------------+----------------------+
                    |                                             |
                    v                                             v
+---------------------------------------+   +---------------------------------------+
|          EMPIRICAL DATA LOSS          |   |          PHYSICAL PDE LOSS            |
|   L_data = || h_pred - h_GRACE ||^2   |   |   Compute Derivatives via PyTorch AD  |
|          + || h_pred - h_well ||^2    |   |   L_PDE = || S_s(∂h/∂t) - ∇·(K∇h) - q ||^2|
+-------------------+-------------------+   +-------------------+-------------------+
                    |                                             |
                    +----------------------+----------------------+
                                           |
                                           v
+-----------------------------------------------------------------------------------+
|                          MULTI-OBJECTIVE OPTIMIZATION                             |
|        Minimize L_total = L_data + λ1 * L_PDE + λ2 * L_boundary                   |
|        Optimizer: Adam (lr=1e-3) -> L-BFGS Fine-Tuning                            |
+------------------------------------------+----------------------------------------+
                                           |
                                           v
+-----------------------------------------------------------------------------------+
|                         EVALUATION & FORECASTING OUTPUTS                          |
|   - 14 to 90-Day Horizon Aquifer Depletion & Regional Drought Maps                |
|   - Zero-Hallucination Mass Balance Verification vs. Physical Baselines            |
+-----------------------------------------------------------------------------------+
```

### 4.1 Network Architecture Specifications
* **Network Type:** Deep Multi-Layer Perceptron (MLP) with Fourier Feature Embeddings.
* **Input Layer:** Spatial-temporal coordinate tensor $\mathbf{x} = [x, y, z, t]^T \in \mathbb{R}^4$.
* **Embedding Layer:** Random Fourier Feature mapping $\gamma(\mathbf{x}) = [\cos(2\pi \mathbf{B}\mathbf{x}), \sin(2\pi \mathbf{B}\mathbf{x})]^T$ to resolve high-frequency spatial variation and overcome spectral bias.
* **Hidden Layers:** 8 fully-connected layers, 128 neurons per layer.
* **Activation Functions:** Modified Swish (SiLU) or Sine (Siren) activations to ensure $\mathcal{C}^2$ continuous differentiability for higher-order derivatives.
* **Output Layer:** Scalar hydraulic head $h(x, y, z, t) \in \mathbb{R}^1$.

### 4.2 Optimization & Loss Balancing Strategy
Training PINNs presents stiff multi-objective optimization challenges where gradient magnitudes from $\mathcal{L}_{\text{PDE}}$ can dominate empirical gradients from $\mathcal{L}_{\text{data}}$. To stabilize convergence, the framework uses a two-stage optimization strategy:

1. **Stage 1 (Global Structure Search):** 50,000 iterations using the **Adam Optimizer** ($\text{learning rate} = 10^{-3}$) with **Learning Rate Annealing** to dynamically adjust weights $\lambda_{\text{PDE}}$ and $\lambda_{\text{data}}$ based on backpropagated gradient variance:
   $$\lambda_{\text{PDE}}^{(k+1)} = (1 - \alpha) \lambda_{\text{PDE}}^{(k)} + \alpha \frac{\hat{\nabla}_{\theta} \mathcal{L}_{\text{data}}}{\bar{\nabla}_{\theta} \mathcal{L}_{\text{PDE}}}$$
2. **Stage 2 (Tightly-Coupled Fine Tuning):** Full-batch **L-BFGS (Limited-memory Broyden-Fletcher-Goldfarb-Shanno)** quasi-Newton optimization to force the PDE residual $\mathcal{L}_{\text{PDE}}$ below $10^{-5}$.

---

## 5. Evaluation Benchmarks & Expected Metrics

The framework is benchmarked against non-physics-constrained deep learning models (LSTM, ConvLSTM, XGBoost) and pure numerical hydrogeological solvers (MODFLOW-2005).

### 5.1 Primary Metrics

1. **Root Mean Square Error (RMSE):**
   $$\text{RMSE} = \sqrt{\frac{1}{N} \sum_{i=1}^N \left( h_{\text{pred}, i} - h_{\text{obs}, i} \right)^2} \quad \text{[Target: } < 15\text{ mm LWE]}$$
2. **Mean Absolute Error (MAE):**
   $$\text{MAE} = \frac{1}{N} \sum_{i=1}^N \left| h_{\text{pred}, i} - h_{\text{obs}, i} \right| \quad \text{[Target: } < 10\text{ mm LWE]}$$
3. **Mass Conservation Error Residual ($\epsilon_{\text{mass}}$):**
   $$\epsilon_{\text{mass}} = \int_{\Omega} \left( S_s \frac{\partial h}{\partial t} - \nabla \cdot (K \nabla h) - q \right) d\Omega \quad \text{[Target: } >85\% \text{ reduction vs standard LSTM]}$$

---

## 6. Comprehensive Academic Reference List

```text
[1] Entekhabi, D., Njoku, E. G., O'Neill, P. E., Kellogg, K. H., Crow, W. T., Edelstein, V. N., ... & Van Zyl, J. (2010). The Soil Moisture Active Passive (SMAP) mission. Proceedings of the IEEE, 98(5), 704-716.

[2] Karpatne, A., Atluri, G., Faghmous, J. H., Steinbach, M., Banerjee, A., Ganguly, A., ... & Kumar, V. (2017). Theory-guided data science: A new paradigm for scientific discovery from data. IEEE Transactions on Knowledge and Data Engineering, 29(10), 2318-2331.

[3] Raissi, M., Perdikaris, P., & Karniadakis, G. E. (2019). Physics-informed neural networks: A deep learning framework for solving forward and inverse problems involving nonlinear partial differential equations. Journal of Computational Physics, 378, 686-707.

[4] Rodell, M., Velicogna, I., & Famiglietti, J. S. (2009). Satellite-based estimates of groundwater depletion in India. Nature, 460(7258), 999-1002.

[5] Tartakovsky, A. M., Marrero-Carrasquillo, C. O., Perdikaris, P., Tartakovsky, G. D., & Barajas-Solano, D. (2020). Physics-informed deep neural networks for learning parameters and solutions of hydrogeological equations. Water Resources Research, 56(5), e2019WR026731.

[6] Tapley, B. D., Bettadpur, S., Ries, J. C., Thompson, P. F., & Watkins, M. M. (2004). The gravity recovery and climate experiment: Mission overview and early results. Geophysical Research Letters, 31(9).

[7] Zou, Z., Long, D., & Zhao, J. (2020). Neural network solution of Richards' equation for water flow in unsaturated soils. Water Resources Research, 56(7), e2019WR026848.

[8] Karniadakis, G. E., Kevrekidis, I. G., Lu, L., Perdikaris, P., Wang, S., & Yang, L. (2021). Physics-informed machine learning. Nature Reviews Physics, 3(6), 422-440.

[9] Chen, J., Li, J., Zhang, Z., & Ni, S. (2016). Groundwater storage changes in China predicted by GRACE data and GLDAS model. Journal of Hydrologic Engineering, 21(4), 04015073.

[10] Kolluru, V. N., Sharma, S., & Kumar, P. (2024). Deep learning approaches for regional groundwater level modeling incorporating satellite observations. Journal of Hydrology, 628, 130500.
```

> **⚠ Reference audit (Nov 2026):** References [7], [9] and [10] could not be found in any source during the literature review. Verify their DOIs or replace them before submission. Suggested verified replacements are in the addendum, §1.4.

---

## 7. Addendum: Literature Update, Technical Review & Research Gaps (Nov 2026)

The full detail is in **`kb_addendum_literature_review_and_research_gaps.md`**. Summary:

1. **Critical corrections:**
   - GRACE's effective resolution is 3° mascons, not 0.5°.
   - `L_data` compares head (m) with a GRACE storage anomaly (mm LWE); this needs a footprint-aware observation operator and specific yield S_y.
   - The governing equation is the saturated-flow form, not Richards'.
   - There is no initial-condition loss.
   - Soft PDE penalties do not *guarantee* mass conservation (Mamud et al., 2024, *Sci. Rep.*).
2. **Literature update (2023–2026):**
   - SOAP / gradient-alignment optimisation (NeurIPS 2025), PirateNets (JMLR 2024), Separable PINNs (NeurIPS 2023).
   - The 2026 groundwater-PINN review, physics-guided groundwater forecasting (STAINet, 2026), and physics-informed operators for extrapolation.
   - GRACE reconstruction (GRAiCE) and GGDI drought indices.
3. **Primary research gap (G1):** inverse PINN estimation of *unmetered groundwater abstraction*, constrained by GRACE through a mascon-scale observation operator. The searches found no such PINN for India.
4. **Replicable metric (R2 → G2):** reproduce the Mamud et al. (2024) PINN mass-balance-error result, then reduce it with weak-form or conservative formulations.
5. **Revised evaluation:** NSE/KGE at held-out wells, skill score against persistence, local and global mass-balance error norms, and CRPS and drought CSI for probabilistic warnings.