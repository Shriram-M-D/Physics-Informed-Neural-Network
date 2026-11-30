"""Regional aquifer PINN (research gap G1): head anomaly + specific yield + recharge/pumping split.

Fields (inputs nondimensional x̂, ŷ, t̂ ∈ [−1, 1]):
  u(x̂,ŷ,t̂)      head anomaly / s_h. Inputs are augmented with annual and semi-annual harmonics of
                 time so the seasonal cycle is easy to represent.
  S_y(x̂,ŷ)      specific yield, bounded to [sy_min, sy_max] (hard-rock prior range)
  c_R(x̂,ŷ)      recharge coefficient: recharge = c_R · f_R, f_R = max(P − ET, 0) from ERA5-Land
  c_P(x̂,ŷ)      pumping intensity [m/day], ≥ 0
  g(t̂)          pumping time profile, ≥ 0, shared across space (rank-1 space × time)
Net source anomaly:  N' = c_R (f_R − f̄_R) − c_P (g/ḡ − 1),  ḡ = mean of g over the baseline months.
Pumping itself:      P = c_P · g/ḡ  (c_P = baseline-mean pumping; the monsoon prior g(JJAS)/ḡ ≈ 0 makes
                     the absolute level identifiable from the seasonal swing).
"""

from __future__ import annotations

import math

import torch
from torch import nn

from aquifer_pinn.models.mlp import MLP


class AquiferPINN(nn.Module):
    def __init__(self, tau_days: float, t_c_days: float, width: int = 128, depth: int = 5,
                 fourier_sigma: float = 1.0, n_fourier: int = 64, sy_range=(0.005, 0.05),
                 cr_max: float = 0.5, cp_scale: float = 2e-4, seed: int = 0):
        super().__init__()
        self.tau, self.t_c = tau_days, t_c_days
        self.sy_min, self.sy_max = sy_range
        self.cr_max, self.cp_scale = cr_max, cp_scale
        h_in = 3 + 4  # x̂, ŷ, t̂ + annual/semi-annual harmonics
        self.head = MLP(h_in, 1, width, depth, "tanh", lb=[-1.0] * h_in, ub=[1.0] * h_in,
                        fourier={"n_features": n_fourier, "sigma": fourier_sigma} if n_fourier else None,
                        seed=seed)
        self.sy = MLP(2, 1, 32, 2, "tanh", seed=seed + 1)
        self.cr = MLP(2, 1, 32, 2, "tanh", seed=seed + 2)
        self.cp = MLP(2, 1, 32, 2, "tanh", seed=seed + 3)
        self.g = MLP(5, 1, 32, 2, "tanh", lb=[-1.0] * 5, ub=[1.0] * 5, seed=seed + 4)

    def _season(self, t_hat: torch.Tensor) -> torch.Tensor:
        days = t_hat * self.tau + self.t_c
        w = 2 * math.pi * days / 365.25
        return torch.cat([torch.sin(w), torch.cos(w), torch.sin(2 * w), torch.cos(2 * w)], 1)

    def u(self, xyt: torch.Tensor) -> torch.Tensor:
        return self.head(torch.cat([xyt, self._season(xyt[:, 2:3])], 1))

    def specific_yield(self, xy: torch.Tensor) -> torch.Tensor:
        return self.sy_min + (self.sy_max - self.sy_min) * torch.sigmoid(self.sy(xy))

    def recharge_coef(self, xy: torch.Tensor) -> torch.Tensor:
        return self.cr_max * torch.sigmoid(self.cr(xy))

    def pumping_intensity(self, xy: torch.Tensor) -> torch.Tensor:
        return self.cp_scale * nn.functional.softplus(self.cp(xy))

    def pumping_profile(self, t_hat: torch.Tensor) -> torch.Tensor:
        return nn.functional.softplus(self.g(torch.cat([t_hat, self._season(t_hat)], 1)))

    def relative_profile(self, t_hat: torch.Tensor, baseline_t: torch.Tensor) -> torch.Tensor:
        """g(t)/ḡ: pumping profile normalised to mean 1 over the baseline months. This removes the
        c_P·g scale ambiguity, so c_P is the baseline-mean pumping rate [m/day]."""
        g_bar = self.pumping_profile(baseline_t[:, None]).mean()
        return self.pumping_profile(t_hat) / g_bar

    def pumping(self, xyt: torch.Tensor, baseline_t: torch.Tensor) -> torch.Tensor:
        """Absolute pumping rate P = c_P · g/ḡ [m/day]."""
        return self.pumping_intensity(xyt[:, :2]) * self.relative_profile(xyt[:, 2:3], baseline_t)

    def net_source(self, xyt: torch.Tensor, fr_anom: torch.Tensor, baseline_t: torch.Tensor) -> torch.Tensor:
        xy, t = xyt[:, :2], xyt[:, 2:3]
        rel = self.relative_profile(t, baseline_t)
        return self.recharge_coef(xy) * fr_anom - self.pumping_intensity(xy) * (rel - 1.0)
