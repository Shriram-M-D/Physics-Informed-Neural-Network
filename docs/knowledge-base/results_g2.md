# Result G2: PINN Mass-Balance Errors (replication of Mamud et al. 2024 and conservative variants)

**Status:** complete (26 Nov 2026) · **Benchmark:** R2 ✅ pass · **Code:** `backend/scripts/run_r2_mass_balance.py`, `backend/configs/r2_mass_balance.yaml` · **Raw results:** `backend/results/r2_mass_balance.json` (gitignored; regenerate with the script)

## 1. Question

Mamud, Mudunuru, Karra & Ahmmed (2024, *Sci. Rep.* 14:15541) report that PINNs for 1D steady groundwater flow have local and global mass-balance errors far above finite volumes, and that hyperparameter tuning does not fix this. We asked two questions:
1. Does this replicate?
2. Do conservative formulations close the gap?

This underpins KB addendum fix **M1**: a soft PDE penalty does not guarantee conservation.

## 2. Setup (reconstructed from the paper)

| Item | Value | Source |
|---|---|---|
| PDE | d/dx(K dh/dx) = 0 on [0, 1], no sources | paper Eq. 3 |
| BCs | h(0) = 1.0, h(1) = 0.9 | derived: the only BCs consistent with the paper's printed analytical solutions and its Table 7 analytical flux (1/30 = 3.333×10⁻²). The extracted text's "h(0)=0" is an extraction error. |
| Heterogeneous K | (x + 0.5)² / 2.25 → h = 0.075/(x+0.5) + 0.85 | paper (verbatim) / derived |
| Homogeneous K | **not stated in the paper**; we use K = 1 | assumption, so absolute homogeneous numbers are not directly comparable |
| Grid / metrics | 81 cells; LMBE_i = \|q_{i+½} − q_{i−½}\|, GMBE = Σ LMBE_i (absolute values: the paper's GMBE ≈ 81 × mean LMBE) | paper Eq. 4 |
| PINN (vanilla) | tanh MLP 2 × 50, Adam lr 10⁻², 8×10⁴ iterations, float32, collocation at cell centres, no data | paper's best homogeneous config. Optimizer not stated; Adam assumed |
| Seeds | 3 per variant; medians reported | ours |

Fluxes for every method are evaluated identically: q = −K dh/dx at the 82 cell faces (autodiff for PINNs).

## 3. Results (median of 3 seeds)

| Method | Hom. head MSE | Hom. GMBE | Het. head MSE | Het. max LMBE | Het. GMBE | Het. GMBE / \|q\| |
|---|---|---|---|---|---|---|
| Finite volume | 1.8×10⁻²⁹ | 4.9×10⁻¹³ | 6.7×10⁻¹¹ | 2.9×10⁻¹⁴ | 3.6×10⁻¹³ | 1.1×10⁻¹¹ |
| **Vanilla PINN** (paper setup) | 1.8×10⁻¹⁰ | 1.4×10⁻⁴ | 1.6×10⁻¹¹ | 1.6×10⁻⁵ | **2.3×10⁻⁴** | 6.8×10⁻³ |
| + float64 + L-BFGS | 6.0×10⁻¹⁴ | 2.0×10⁻⁵ | 2.9×10⁻¹² | 8.4×10⁻⁶ | 1.2×10⁻⁴ | 3.5×10⁻³ |
| Hard Dirichlet BCs | 4.8×10⁻¹⁶ | **2.1×10⁻⁶** | 1.4×10⁻¹⁰ | 5.3×10⁻⁵ | 7.4×10⁻⁴ | 2.2×10⁻² |
| Integral (control-volume) residual | 1.5×10⁻¹⁴ | 4.6×10⁻⁶ | 1.4×10⁻¹⁰ | 5.3×10⁻⁵ | 7.3×10⁻⁴ | 2.2×10⁻² |
| Divergence-free flux (Darcy flux) | 6.0×10⁻¹⁵ | 1.2×10⁻⁵ | 1.6×10⁻⁹ | 2.2×10⁻⁴ | 2.9×10⁻³ | 8.8×10⁻² |
| Divergence-free flux (**conserved flux**) | — | **0 (exact)** | — | **0** | **0 (exact)** | 0 |

The divergence-free variant learns a mass-carrying flux q₀ that is divergence-free by construction. In 1D that is a constant, the reduction of a 2D stream-function flux. Darcy's law q₀ = −K dh/dx is enforced as a soft loss.
- Conserved-flux error vs exact: 1.5×10⁻⁷ (homogeneous), 3.6×10⁻⁵ (heterogeneous).
- **Darcy consistency** max|q₀ + K h′|/q₀: 3.0×10⁻⁵ (homogeneous), **2.1×10⁻²** (heterogeneous).

Paper, heterogeneous Table 7, for comparison: FV GMBE 4.53×10⁻⁶; PINN GMBE 1.58×10⁻³ (max LMBE 7.71×10⁻⁵).

## 4. Findings

1. **Replicated: PINNs do not conserve mass as finite volumes do.** Vanilla-PINN GMBE is 8–9 orders of magnitude above FV in both cases (R2 criterion ≥ 100× met).
   - Our vanilla PINN is about 7× better than the paper's (2.3×10⁻⁴ vs 1.58×10⁻³ heterogeneous).
   - Our FV conserves to round-off (3.6×10⁻¹³) where the paper's FV shows 4.5×10⁻⁶, probably a difference in how their FV face fluxes were computed.
2. **Better optimisation helps but doesn't close the gap.** float64 + L-BFGS reduces GMBE 7× (homogeneous) and 2× (heterogeneous). Still 8 orders above FV.
3. **Loss-design fixes are case-dependent, not general.**
   - Hard boundary conditions give a 65× GMBE reduction on the homogeneous case, but are 3× *worse* on the heterogeneous one. The ansatz h = h₀(1−x) + h₁x + x(1−x)N(x) forces the network to represent the 1/(x+0.5) curvature through a vanishing-at-the-ends correction.
   - The integral (control-volume) residual performs the same as the strong residual with the same ansatz.
   - Interpretation: in a PINN every face flux comes from one smooth function, so LMBE is simply the variation of q across a cell. Driving it to zero *is* solving the PDE accurately. Mass error is an accuracy floor, not a missing term in the loss.
4. **Exact conservation is achievable only by construction, and it moves the error elsewhere.** A divergence-free flux network gives GMBE = 0 to machine precision. But with heterogeneous K, the head field's Darcy flux disagrees with the conserved flux by up to 2%. Conservation and constitutive consistency trade off. This is the honest version of the "zero-hallucination mass balance" claim in the original KB (fix M1): one can guarantee conservation of the *transported* flux, not of every derived quantity.
5. **Seed variance matters.** In the heterogeneous case, GMBE varies 2–5× across seeds for the same variant, so single-run comparisons in PINN papers can mislead.

## 5. Implications for the regional model (G1)

- Report e_loc / e_glob for the regional PINN rather than claim conservation. Use float64 + L-BFGS refinement where affordable.
- If exact water-balance closure is required (e.g. district-level pumping budgets), add a divergence-free flux network (stream function in 2D) and report the Darcy-consistency error alongside it.

## 6. Reproduce

```bash
cd backend
python scripts/run_r2_mass_balance.py          # ~35 min on CPU (30 runs)
python scripts/run_r2_mass_balance.py --quick  # ~3 min smoke test (1 seed, 10x fewer iterations)
```
