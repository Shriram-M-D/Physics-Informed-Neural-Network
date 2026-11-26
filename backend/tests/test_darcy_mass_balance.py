import numpy as np
import torch

from aquifer_pinn.evaluation.mass_balance import lmbe, mass_balance_report
from aquifer_pinn.physics import darcy1d as D


def test_analytic_solutions_satisfy_pde_and_bcs():
    for case in D.CASES.values():
        x = torch.linspace(0, 1, 50, dtype=torch.float64).reshape(-1, 1).requires_grad_(True)
        if case.k_const is not None:
            def h(z):
                return D.H0 + (D.H1 - D.H0) * z
        else:
            def h(z):
                return 0.075 / (z + 0.5) + 0.85
        assert torch.allclose(D.strong_residual(case, h, x), torch.zeros_like(x), atol=1e-12)
        q = D.flux(case, h, x)
        assert torch.allclose(q, torch.full_like(q, case.q_exact), atol=1e-12)
        assert np.isclose(case.h_exact(0.0), 1.0) and np.isclose(case.h_exact(1.0), 0.9)
    assert np.isclose(D.HETEROGENEOUS.q_exact, 3.333e-2, atol=1e-5)  # paper Table 7, analytical


def test_fv_is_conservative_and_converges():
    for case in D.CASES.values():
        xc, _ = D.cell_grid(81)
        h, q = D.solve_fv(case, 81)
        assert mass_balance_report(q)["gmbe"] < 1e-12  # FV conserves to round-off
        assert np.max(np.abs(h - case.h_exact(xc))) < 1e-4


def test_hard_bc_ansatz_exact_at_ends():
    x = torch.tensor([[0.0], [1.0]])
    out = D.hard_bc(x, torch.tensor([[5.0], [-3.0]]))
    assert torch.allclose(out, torch.tensor([[1.0], [0.9]]))


def test_fv_residual_zero_for_exact_solution():
    faces = torch.linspace(0, 1, 82, dtype=torch.float64).reshape(-1, 1).requires_grad_(True)
    h = lambda z: 0.075 / (z + 0.5) + 0.85
    assert torch.allclose(D.fv_residual(D.HETEROGENEOUS, h, faces), torch.zeros(81, 1, dtype=torch.float64), atol=1e-12)


def test_lmbe_absolute_not_signed():
    q = np.array([1.0, 2.0, 1.0])
    assert list(lmbe(q)) == [1.0, 1.0]
    r = mass_balance_report(q)
    assert r["gmbe"] == 2.0 and r["gmbe_signed"] == 0.0
