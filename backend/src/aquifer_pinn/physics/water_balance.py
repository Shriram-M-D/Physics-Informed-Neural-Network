"""Integral-in-time water balance residual (G1 redesign after the synthetic-twin test, 30 Nov 2026).

Instead of the pointwise residual S_y ∂Δh/∂t − ∇·(T∇Δh) − N' = 0 (physics/boussinesq.py), integrate the
anomaly-form equation over a window of W whole months [t_a, t_b]:

    S_y [Δh(t_b) − Δh(t_a)]  =  ∫ N' dt  +  ∫ ∇·(T∇Δh) dt                       [m of water]
    ∫ N' dt  = c_R Σ_m f_R'(m) d_m  −  c_P Σ_m ∫_m (g/ḡ − 1) dt

Why: the forcing f_R' is monthly (piecewise constant), so the true ∂Δh/∂t jumps every month. A smooth
head network can match the heads but not that derivative, and the sources are only identified through it
(twin: PDE loss stuck at 0.3–0.6, sources wrong). The integral form needs only heads at month boundaries,
integrates the monthly forcing exactly, and needs no ∂/∂t. The lateral term (≈2.5% at 0.1°) is
evaluated at the window midpoint × window length.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from aquifer_pinn.physics.autodiff import grad, partial

EPOCH = pd.Timestamp("2013-01-01")
GAUSS3 = (np.array([-np.sqrt(3 / 5), 0.0, np.sqrt(3 / 5)]), np.array([5 / 9, 8 / 9, 5 / 9]))


class MonthGrid:
    """Month boundaries of the training period, in days since 2013-01-01 and in t̂."""

    def __init__(self, period: tuple[str, str], t_hat_fn, device="cpu"):
        months = pd.period_range(period[0], period[1], freq="M")
        start = (months.start_time - EPOCH).days.to_numpy(float)
        end = ((months + 1).start_time - EPOCH).days.to_numpy(float)
        self.months = months.strftime("%Y-%m").tolist()
        self.n = len(months)
        self.days = torch.tensor(end - start, dtype=torch.float32, device=device)            # (n,)
        self.t_start = torch.tensor(t_hat_fn(start), dtype=torch.float32, device=device)     # (n,)
        self.t_end = torch.tensor(t_hat_fn(end), dtype=torch.float32, device=device)
        self.t_mid = torch.tensor(t_hat_fn((start + end) / 2), dtype=torch.float32, device=device)
        x, w = GAUSS3  # 3-point Gauss–Legendre nodes in each month, for ∫ (g/ḡ − 1) dt
        nodes = (start[:, None] + end[:, None]) / 2 + (end - start)[:, None] / 2 * x[None]
        self.q_t = torch.tensor(t_hat_fn(nodes.ravel()), dtype=torch.float32, device=device)[:, None]
        self.q_w = torch.tensor(((end - start)[:, None] / 2 * w[None]), dtype=torch.float32, device=device)

    def profile_integrals(self, model, baseline_t: torch.Tensor) -> torch.Tensor:
        """∫_month (g/ḡ − 1) dt [days] for every month, (n,)."""
        rel = model.relative_profile(self.q_t, baseline_t).reshape(self.n, 3)
        return ((rel - 1.0) * self.q_w).sum(1)


def integral_residual(model, xy: torch.Tensor, k0: torch.Tensor, window: int, mg: MonthGrid,
                      fr_month: torch.Tensor, baseline_t: torch.Tensor, s_h: float, T: float,
                      Lx: float, Ly: float, lateral: bool = True) -> torch.Tensor:
    """Water-balance residual [m of water] over months k0 .. k0+window−1 at points xy (x̂, ŷ).

    fr_month: (n_pts, window) recharge-driver anomaly f_R' [m/day] at each point for each month of its window.
    Returns S_y Δh − (∫N' dt + lateral), shape (n_pts, 1).
    """
    k1 = k0 + window - 1
    ta, tb = mg.t_start[k0][:, None], mg.t_end[k1][:, None]
    dh = (model.u(torch.cat([xy, tb], 1)) - model.u(torch.cat([xy, ta], 1))) * s_h          # m
    sy = model.specific_yield(xy)

    idx = k0[:, None] + torch.arange(window, device=xy.device)[None]                         # (n, W)
    days = mg.days[idx]                                                                       # (n, W)
    recharge = model.recharge_coef(xy) * (fr_month * days).sum(1, keepdim=True)               # m
    pumping = model.pumping_intensity(xy) * mg.profile_integrals(model, baseline_t)[idx].sum(1, keepdim=True)
    storage_in = recharge - pumping

    if lateral:
        tm = ((ta + tb) / 2).detach()
        xyt = torch.cat([xy.detach().clone().requires_grad_(True), tm], 1)
        u = model.u(xyt) * s_h
        g = grad(u, xyt)
        lap = partial(g[:, 0:1], xyt, 0) / Lx**2 + partial(g[:, 1:2], xyt, 1) / Ly**2        # 1/m
        storage_in = storage_in + T * lap * days.sum(1, keepdim=True)
    return sy * dh - storage_in
