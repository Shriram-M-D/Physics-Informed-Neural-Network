"""2D unconfined-aquifer water balance in anomaly form (KB addendum §6.2, adapted to regional scale).

Dimensional form, for the head anomaly Δh(x, y, t) [m] relative to a baseline mean state:

    S_y(x,y) ∂Δh/∂t = ∇·( T(x,y) ∇Δh ) + N'(x,y,t)

  S_y : specific yield [-]
  T   : transmissivity [m²/day] (linearised Boussinesq: T = K·saturated thickness)
  N'  : net source anomaly [m/day] = recharge − pumping, minus its baseline mean
The equation is linear in Δh, so anomalies obey the same PDE as heads (the steady baseline drops
out). This is why the model works with well anomalies and GRACE anomalies directly.

Scale note (Karnataka): lateral diffusion length √(Tτ/S_y) ≈ √(100·1640/0.02) ≈ 3 km ≪ 300 km
domain, so at regional resolution the lateral term is small and T is not identifiable. It is
kept for physical completeness with T fixed to a prior value (see configs/pinn_inverse.yaml).

Nondimensionalisation: x̂ = (x − x_c)/L_x, ŷ = (y − y_c)/L_y, t̂ = (t − t_c)/τ, Δh = s_h·u.
Dividing by S_ref·s_h/τ gives the residual returned by `residual`:

    r̂ = (S_y/S_ref) u_t̂ − (τ/(S_ref L_x²)) ∂x̂(T u_x̂) − (τ/(S_ref L_y²)) ∂ŷ(T u_ŷ) − N'·τ/(S_ref s_h)
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from aquifer_pinn.physics.autodiff import grad, partial


@dataclass(frozen=True)
class Scales:
    Lx: float      # m, half-extent in x
    Ly: float      # m, half-extent in y
    tau: float     # days, half-length of the period
    s_h: float     # m, head-anomaly scale
    S_ref: float   # specific-yield scale

    @property
    def diff_x(self) -> float:
        return self.tau / (self.S_ref * self.Lx**2)

    @property
    def diff_y(self) -> float:
        return self.tau / (self.S_ref * self.Ly**2)

    @property
    def source(self) -> float:
        return self.tau / (self.S_ref * self.s_h)


def residual(u: torch.Tensor, xyt: torch.Tensor, Sy: torch.Tensor, T: torch.Tensor,
             N: torch.Tensor, sc: Scales) -> torch.Tensor:
    """
    u   : (n, 1) nondimensional head anomaly, computed from xyt (requires grad), columns (x̂, ŷ, t̂)
    Sy  : (n, 1) specific yield; T: (n, 1) transmissivity [m²/d]; N: (n, 1) net source anomaly [m/d]
    """
    g = grad(u, xyt)
    u_x, u_y, u_t = g[:, 0:1], g[:, 1:2], g[:, 2:3]
    lat_x = partial(T * u_x, xyt, 0)
    lat_y = partial(T * u_y, xyt, 1)
    return (Sy / sc.S_ref) * u_t - sc.diff_x * lat_x - sc.diff_y * lat_y - sc.source * N
