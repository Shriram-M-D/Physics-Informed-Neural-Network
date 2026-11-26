"""Manufactured-solution check of the nondimensional aquifer residual."""
import math

import torch

from aquifer_pinn.physics.boussinesq import Scales, residual

SC = Scales(Lx=3e5, Ly=4.4e5, tau=1640.0, s_h=3.0, S_ref=0.02)


def _pts(n=200, seed=0):
    g = torch.Generator().manual_seed(seed)
    return (torch.rand(n, 3, generator=g, dtype=torch.float64) * 2 - 1).requires_grad_(True)


def test_residual_zero_for_manufactured_solution():
    # u = sin(pi x) cos(pi y) exp(-t); choose N so the dimensional PDE holds exactly.
    xyt = _pts()
    x, y, t = xyt[:, 0:1], xyt[:, 1:2], xyt[:, 2:3]
    u = torch.sin(math.pi * x) * torch.cos(math.pi * y) * torch.exp(-t)
    Sy = 0.01 + 0.005 * (x + 1)            # spatially varying
    T = 50.0 * (1 + 0.5 * y)               # spatially varying
    xd, yd, td = x.detach(), y.detach(), t.detach()
    ud = torch.sin(math.pi * xd) * torch.cos(math.pi * yd) * torch.exp(-td)
    u_t = -ud
    # d/dx(T u_x) with T independent of x: T * u_xx ; d/dy(T u_y) = T_y u_y + T u_yy
    Td = 50.0 * (1 + 0.5 * yd)
    u_xx = -math.pi**2 * ud
    u_y = -math.pi * torch.sin(math.pi * xd) * torch.sin(math.pi * yd) * torch.exp(-td)
    u_yy = -math.pi**2 * ud
    lat = SC.diff_x * Td * u_xx + SC.diff_y * (25.0 * u_y + Td * u_yy)
    Syd = 0.01 + 0.005 * (xd + 1)
    N = ((Syd / SC.S_ref) * u_t - lat) / SC.source
    r = residual(u, xyt, Sy, T, N, SC)
    assert torch.allclose(r, torch.zeros_like(r), atol=1e-10)


def test_lateral_term_negligible_at_regional_scale():
    # documents the scale argument: tau/(S_ref L^2) * T_max is tiny at Karnataka scale
    assert SC.diff_x * 1000 < 1e-3 and SC.diff_y * 1000 < 1e-3
