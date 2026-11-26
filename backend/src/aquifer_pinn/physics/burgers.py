"""Viscous Burgers' equation — verification benchmark R0 (Raissi, Perdikaris & Karniadakis 2019).

    u_t + u u_x - nu u_xx = 0,   x in [-1, 1], t in [0, 1],   nu = 0.01 / pi
    u(0, x) = -sin(pi x),        u(t, -1) = u(t, 1) = 0

Inputs are ordered (t, x). Reference solution: `burgers_shock.mat` from the authors' public
repository (maziarraissi/PINNs, appendix/Data), a high-resolution spectral solution.
"""

from __future__ import annotations

import math

import torch

from aquifer_pinn.physics.autodiff import grad, partial

NU = 0.01 / math.pi
LB = [0.0, -1.0]
UB = [1.0, 1.0]
REFERENCE_URL = (
    "https://raw.githubusercontent.com/maziarraissi/PINNs/master/appendix/Data/burgers_shock.mat"
)


def residual(model: torch.nn.Module, tx: torch.Tensor, nu: float = NU) -> torch.Tensor:
    u = model(tx)
    g = grad(u, tx)
    u_t, u_x = g[:, 0:1], g[:, 1:2]
    u_xx = partial(u_x, tx, 1)
    return u_t + u * u_x - nu * u_xx


def initial_condition(x: torch.Tensor) -> torch.Tensor:
    return -torch.sin(math.pi * x)
