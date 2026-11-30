"""Theis (1935) radial flow to a pumping well — verification benchmark R4 (inverse problem).

Confined aquifer, constant pumping Q from t = 0:
    S ∂s/∂t = T (1/r) ∂/∂r ( r ∂s/∂r ),      s(r, 0) = 0,   s(∞, t) = 0,   −2π r T ∂s/∂r → Q as r → 0
    s(r, t) = Q / (4π T) · W(u),  u = r² S / (4 T t),  W = exponential integral E1

In log coordinates ρ = ln r, τ = ln t:   (1/r) ∂_r(r ∂_r s) = r⁻² ∂²_ρ s   and   ∂_t s = t⁻¹ ∂_τ s, so
    ∂_τ s = D · (t / r²) · ∂²_ρ s,     D = T / S      (the PDE identifies only the diffusivity)
    −2π T ∂_ρ s = Q  at the well radius               (the flux condition identifies T)
so the inverse PINN learns ln T and ln D; S = T / D.
"""

from __future__ import annotations

import numpy as np
import torch
from scipy.special import exp1

from aquifer_pinn.physics.autodiff import grad, partial


def drawdown(r, t, Q: float, T: float, S: float) -> np.ndarray:
    u = np.asarray(r, float) ** 2 * S / (4 * T * np.asarray(t, float))
    return Q / (4 * np.pi * T) * exp1(u)


def residual(s: torch.Tensor, rt: torch.Tensor, log_D: torch.Tensor, normalise: bool = True) -> torch.Tensor:
    """rt columns = (ρ, τ) = (ln r, ln t), requires grad; returns (∂_τ s − κ ∂²_ρ s) / (1 + κ), κ = D t/r².

    κ spans ~13 orders of magnitude over a pumping-test domain (1e-5 far/early … 1e8 near/late), so the raw
    residual is dominated by a few near-well points and carries no usable gradient for log D. Dividing by
    (1 + κ) has the same zero set and makes every point O(1). `normalise=False` gives the raw residual.
    """
    g = grad(s, rt)
    s_rho, s_tau = g[:, 0:1], g[:, 1:2]
    s_rhorho = partial(s_rho, rt, 0)
    kappa = torch.exp(log_D + rt[:, 1:2] - 2 * rt[:, 0:1])  # D t / r²
    r = s_tau - kappa * s_rhorho
    return r / (1 + kappa) if normalise else r


def well_flux_residual(s: torch.Tensor, rt: torch.Tensor, log_T: torch.Tensor, Q: float) -> torch.Tensor:
    """−2π T ∂_ρ s − Q at the well radius (normalised by Q)."""
    s_rho = partial(s, rt, 0)
    return (-2 * np.pi * torch.exp(log_T) * s_rho - Q) / Q
