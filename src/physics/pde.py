"""
Physics module: Boussinesq PDE residual for groundwater flow.
Computes ∂h/∂t - (T/Sy)·∇²h - R/Sy + P/Sy = 0 via autograd.
"""

import torch
import torch.nn as nn
from typing import Tuple


def boussinesq_residual(
    h_net,              # callable: (lat_n, lon_n, t_norm) -> h_norm  (must track grad)
    lat_n:  torch.Tensor,
    lon_n:  torch.Tensor,
    t_norm: torch.Tensor,
    sy:     torch.Tensor,   # specific yield field (n,)
    T:      float = 1.0,    # transmissivity (normalised)
    R:      torch.Tensor = None,  # recharge (n,)
    P:      torch.Tensor = None,  # pumping  (n,)
    t_scale: float = 3406.0,      # days (for de-normalising time derivative)
    xy_scale: float = 1.0,        # spatial scale factor
) -> torch.Tensor:
    """
    Compute pointwise Boussinesq PDE residual.

    PDE (in physical units): Sy·∂h/∂t = T·∇²h + R - P
    Rearranged:               Sy·∂h/∂t - T·∇²h - R + P = 0

    Returns residual tensor of shape (n,), should be driven to 0.
    """
    n = lat_n.shape[0]

    # Require gradients
    lat_n  = lat_n.detach().requires_grad_(True)
    lon_n  = lon_n.detach().requires_grad_(True)
    t_norm = t_norm.detach().requires_grad_(True)

    h = h_net(lat_n, lon_n, t_norm)   # (n,)

    # First-order gradients
    grad_h = torch.autograd.grad(
        h, [lat_n, lon_n, t_norm],
        grad_outputs=torch.ones_like(h),
        create_graph=True, retain_graph=True
    )
    dh_dlat, dh_dlon, dh_dt = grad_h

    # Second-order spatial (Laplacian)
    dh2_dlat2 = torch.autograd.grad(
        dh_dlat, lat_n,
        grad_outputs=torch.ones_like(dh_dlat),
        create_graph=True, retain_graph=True
    )[0]
    dh2_dlon2 = torch.autograd.grad(
        dh_dlon, lon_n,
        grad_outputs=torch.ones_like(dh_dlon),
        create_graph=True, retain_graph=True
    )[0]

    laplacian = dh2_dlat2 + dh2_dlon2  # (n,)

    # Scale time derivative back to physical units
    # dh/dt in [head_std / t_scale per normalised_t]
    # For residual, we work in normalised units throughout
    dh_dt_phys = dh_dt  # stays normalised — OK for relative residual

    # PDE: Sy·dh_dt ≈ T·laplacian + (R - P) source
    if R is None:
        R = torch.zeros_like(h)
    if P is None:
        P = torch.zeros_like(h)

    residual = sy * dh_dt_phys - T * laplacian - (R - P)
    return residual


def fourier_embedding(coords: torch.Tensor, n_fourier: int, sigma: float = 0.5,
                      B: torch.Tensor = None) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Random Fourier feature embedding.
    coords: (n, d)  →  output: (n, 2*n_fourier)
    B: pre-computed frequency matrix (d, n_fourier). Pass for reproducibility.
    """
    d = coords.shape[-1]
    if B is None:
        B = torch.randn(d, n_fourier, device=coords.device) * sigma
    proj = coords @ B  # (n, n_fourier)
    return torch.cat([torch.sin(proj), torch.cos(proj)], dim=-1), B
