"""1D steady saturated groundwater flow — benchmark R2 (Mamud et al. 2024, Sci. Rep. 14:15541).

    d/dx [ K(x) dh/dx ] = 0   on x in [0, 1],   h(0) = 1.0,   h(1) = 0.9,   Darcy flux q = -K dh/dx

Cases
  homogeneous   : K = const (the paper does not state its value; we use K = 1 and say so)
  heterogeneous : K(x) = (x + 0.5)^2 / 2.25        (verbatim from the paper)

Analytical solutions (derived; they match the paper's printed Eq. 5 and the analytical mean flux
3.333e-2 in its Table 7):
  homogeneous   : h = 1 - 0.1 x,                 q = 0.1 K
  heterogeneous : h = 0.075 / (x + 0.5) + 0.85,  q = 1/30
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from aquifer_pinn.physics.autodiff import partial

H0, H1 = 1.0, 0.9


@dataclass(frozen=True)
class Case:
    name: str
    k_const: float | None = None  # None => heterogeneous K(x)

    def K(self, x):
        if self.k_const is not None:
            return self.k_const + 0.0 * x
        return (x + 0.5) ** 2 / 2.25

    def h_exact(self, x):
        x = np.asarray(x, float)
        if self.k_const is not None:
            return H0 + (H1 - H0) * x
        return 0.075 / (x + 0.5) + 0.85

    @property
    def q_exact(self) -> float:
        return 0.1 * self.k_const if self.k_const is not None else 1.0 / 30.0


HOMOGENEOUS = Case("homogeneous", k_const=1.0)
HETEROGENEOUS = Case("heterogeneous")
CASES = {c.name: c for c in (HOMOGENEOUS, HETEROGENEOUS)}


def cell_grid(n_cells: int = 81):
    """Cell centres and faces of a uniform FV grid on [0, 1] (faces include both boundaries)."""
    faces = np.linspace(0.0, 1.0, n_cells + 1)
    centres = 0.5 * (faces[:-1] + faces[1:])
    return centres, faces


def solve_fv(case: Case, n_cells: int = 81) -> tuple[np.ndarray, np.ndarray]:
    """
    Two-point-flux finite volumes on cell centres, Dirichlet values imposed at the boundary faces
    (half-cell distance). Face conductivity = arithmetic mean (as in the paper's Eq. 8).
    Returns (h at cell centres, Darcy flux q at all faces).
    """
    xc, xf = cell_grid(n_cells)
    dx = 1.0 / n_cells
    kc = case.K(xc)
    k_int = 0.5 * (kc[:-1] + kc[1:])              # interior faces
    k_b0, k_b1 = case.K(0.0), case.K(1.0)          # boundary faces
    A = np.zeros((n_cells, n_cells))
    b = np.zeros(n_cells)
    for i in range(n_cells):
        if i > 0:
            t = k_int[i - 1] / dx
            A[i, i] += t
            A[i, i - 1] -= t
        else:
            t = k_b0 / (dx / 2)
            A[i, i] += t
            b[i] += t * H0
        if i < n_cells - 1:
            t = k_int[i] / dx
            A[i, i] += t
            A[i, i + 1] -= t
        else:
            t = k_b1 / (dx / 2)
            A[i, i] += t
            b[i] += t * H1
    h = np.linalg.solve(A, b)
    q = np.empty(n_cells + 1)
    q[1:-1] = -k_int * (h[1:] - h[:-1]) / dx
    q[0] = -k_b0 * (h[0] - H0) / (dx / 2)
    q[-1] = -k_b1 * (H1 - h[-1]) / (dx / 2)
    return h, q


# ---------------------------------------------------------------- PINN pieces
def hard_bc(x: torch.Tensor, n: torch.Tensor) -> torch.Tensor:
    """Ansatz satisfying both Dirichlet conditions exactly: h = H0 (1-x) + H1 x + x (1-x) N(x)."""
    return H0 * (1 - x) + H1 * x + x * (1 - x) * n


def flux(case: Case, h_fn, x: torch.Tensor) -> torch.Tensor:
    """Darcy flux q = -K dh/dx from a network (x requires grad)."""
    return -case.K(x) * partial(h_fn(x), x, 0)


def strong_residual(case: Case, h_fn, x: torch.Tensor) -> torch.Tensor:
    """Pointwise PDE residual d/dx(K dh/dx) (the vanilla PINN loss, paper Eq. 12)."""
    return -partial(flux(case, h_fn, x), x, 0)


def fv_residual(case: Case, h_fn, faces: torch.Tensor) -> torch.Tensor:
    """
    Integral (control-volume) residual: q(x_{i+1/2}) - q(x_{i-1/2}) for every cell, with q taken
    from the network by autodiff at the faces. Driving this to zero IS local mass conservation in
    the paper's LMBE metric — the conservative / weak-form variant (gap G2).
    """
    q = flux(case, h_fn, faces)
    return q[1:] - q[:-1]
