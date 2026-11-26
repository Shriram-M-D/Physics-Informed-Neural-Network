import math

import numpy as np
import torch

from aquifer_pinn.models.mlp import MLP
from aquifer_pinn.physics import burgers
from aquifer_pinn.physics.autodiff import div_k_grad, grad, laplacian, partial, partial2
from aquifer_pinn.training.samplers import latin_hypercube, rar_d


def _x(n=64, d=2, seed=0):
    g = torch.Generator().manual_seed(seed)
    return (torch.rand(n, d, generator=g, dtype=torch.float64) * 2 - 1).requires_grad_(True)


def test_derivatives_match_analytic():
    x = _x()
    u = torch.sin(x[:, :1]) * x[:, 1:] ** 3
    a, b = x[:, :1].detach(), x[:, 1:].detach()
    assert torch.allclose(partial(u, x, 0), torch.cos(a) * b**3, atol=1e-10)
    assert torch.allclose(partial(u, x, 1), 3 * torch.sin(a) * b**2, atol=1e-10)
    assert torch.allclose(partial2(u, x, 0), -torch.sin(a) * b**3, atol=1e-10)
    assert torch.allclose(partial2(u, x, 0, 1), 3 * torch.cos(a) * b**2, atol=1e-10)
    lap = -torch.sin(a) * b**3 + 6 * torch.sin(a) * b
    assert torch.allclose(laplacian(u, x, [0, 1]), lap, atol=1e-10)


def test_div_k_grad_with_variable_k():
    x = _x()
    u = x[:, :1] ** 2 + x[:, 1:] ** 2
    k = 1 + x[:, :1]  # div((1+x) grad u) = d/dx((1+x)2x) + d/dy((1+x)2y) = 2+4x + 2(1+x)
    expected = 2 + 4 * x[:, :1].detach() + 2 * (1 + x[:, :1].detach())
    assert torch.allclose(div_k_grad(u, k, x, [0, 1]), expected, atol=1e-10)


def test_mlp_shapes_and_input_scaling():
    m = MLP(2, 1, width=16, depth=3, lb=[0, -1], ub=[1, 1], fourier={"n_features": 8, "sigma": 1.0})
    x = torch.rand(10, 2)
    assert m(x).shape == (10, 1)
    g = grad(m(x.requires_grad_(True)), x)
    assert g.shape == (10, 2) and torch.isfinite(g).all()


def test_burgers_residual_zero_for_exact_steady_solution():
    # u = -2 nu * d/dx log(cosh(x/(2 nu)))... use simpler check: u = 0 is an exact solution.
    class Zero(torch.nn.Module):
        def forward(self, tx):
            return 0.0 * tx[:, :1] + 0.0 * tx[:, 1:]

    tx = _x().float().detach().requires_grad_(True)
    assert torch.allclose(burgers.residual(Zero(), tx), torch.zeros(len(tx), 1))
    assert torch.allclose(burgers.initial_condition(torch.tensor([[0.5]])), torch.tensor([[-1.0]]))


def test_lhs_within_bounds_and_stratified():
    pts = latin_hypercube(100, [0, -1], [1, 1], seed=3)
    assert pts.shape == (100, 2)
    assert (pts[:, 0] >= 0).all() and (pts[:, 0] <= 1).all()
    # exactly one point per stratum in each dimension
    assert len(np.unique(np.floor(pts[:, 0] * 100))) == 100


def test_rar_d_concentrates_on_high_residual():
    def res(x):  # residual peaked near x0 = 0.5
        return torch.exp(-((x[:, :1] - 0.5) ** 2) / 0.001)

    pts = rar_d(res, 2000, [0.0], [1.0], n_candidates=20000, k=2, c=0.0, seed=0)
    assert np.mean(np.abs(pts[:, 0] - 0.5) < 0.1) > 0.9
