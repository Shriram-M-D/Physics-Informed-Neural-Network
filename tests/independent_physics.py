"""
Completely independent groundwater physics reference solvers & identifiability tools.

CRITICAL RULE: This module NEVER imports `src/physics/pde.py` or any model loss
from `src/`. All equations, finite-volume discretizations, analytical solutions,
global mass balance integrals, and SVD identifiability checks are implemented from
first principles for independent verification.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, Tuple

import numpy as np
from scipy.special import exp1


# ── Analytical Groundwater & PDE Solutions ────────────────────────────────────

def analytical_2d_diffusion_head(
    x: np.ndarray,
    y: np.ndarray,
    t: np.ndarray,
    T: float = 1.0,
    Sy: float = 0.025,
    Lx: float = 1.0,
    Ly: float = 1.0,
    amp: float = 1.0,
) -> Dict[str, np.ndarray]:
    """
    Exact analytical solution to Sy * dh/dt = T * (d2h/dx2 + d2h/dy2) on [0, Lx] x [0, Ly]
    with homogeneous Dirichlet BCs:
        h(x, y, t) = amp * exp(-decay * t) * sin(pi*x/Lx) * sin(pi*y/Ly)
    where decay = (T / Sy) * ((pi/Lx)^2 + (pi/Ly)^2).
    """
    kx = np.pi / Lx
    ky = np.pi / Ly
    decay = (T / Sy) * (kx**2 + ky**2)
    exp_t = np.exp(-decay * t)
    sx = np.sin(kx * x)
    cx = np.cos(kx * x)
    sy_fn = np.sin(ky * y)
    cy_fn = np.cos(ky * y)

    h = amp * exp_t * sx * sy_fn
    dh_dt = -decay * h
    dh_dx = amp * exp_t * kx * cx * sy_fn
    dh_dy = amp * exp_t * sx * ky * cy_fn
    d2h_dx2 = -(kx**2) * h
    d2h_dy2 = -(ky**2) * h
    laplacian = d2h_dx2 + d2h_dy2
    residual = Sy * dh_dt - T * laplacian  # identically 0

    return {
        "h": h,
        "dh_dt": dh_dt,
        "dh_dx": dh_dx,
        "dh_dy": dh_dy,
        "d2h_dx2": d2h_dx2,
        "d2h_dy2": d2h_dy2,
        "laplacian": laplacian,
        "residual": residual,
    }


def analytical_theis_drawdown(
    r: np.ndarray, t: np.ndarray, Q: float, T: float, S: float
) -> np.ndarray:
    """
    Exact Theis (1935) analytical drawdown in a confined homogeneous isotropic aquifer:
        s(r, t) = (Q / (4 * pi * T)) * W(u),  u = r^2 * S / (4 * T * t).
    """
    u = (np.asarray(r, dtype=np.float64) ** 2) * S / (4.0 * T * np.maximum(t, 1e-12))
    return (Q / (4.0 * np.pi * T)) * exp1(u)


# ── Independent 2D Finite-Volume Transient Boussinesq Forward Solver ──────────

@dataclass
class TwinDomain:
    nx: int = 24
    ny: int = 24
    Lx: float = 24_000.0   # m (24 km)
    Ly: float = 24_000.0   # m (24 km)
    n_days: int = 365 * 4  # 4 years
    dt_days: float = 5.0   # time step (days)

    @property
    def dx(self) -> float:
        return self.Lx / self.nx

    @property
    def dy(self) -> float:
        return self.Ly / self.ny


def solve_2d_boussinesq_fv(
    domain: TwinDomain,
    T_field: np.ndarray,               # (nx, ny) transmissivity [m^2/day]
    Sy_field: np.ndarray,              # (nx, ny) specific yield [-]
    recharge_fn: Callable[[float, np.ndarray, np.ndarray], np.ndarray],  # m/day
    pumping_fn: Callable[[float, np.ndarray, np.ndarray], np.ndarray],   # m/day
    h0: np.ndarray,                    # (nx, ny) initial head [m]
    bc_type: str = "no_flow",          # "no_flow" or "dirichlet"
    h_dirichlet: float = 0.0,
) -> Dict[str, np.ndarray]:
    """
    Independent cell-centered 2D Finite-Volume explicit/sub-stepped forward solver
    for transient groundwater flow:
        Sy(x,y) * dh/dt = div( T(x,y) grad h ) + R(x,y,t) - P(x,y,t)

    Uses harmonic-mean interface transmissivities and exact finite-volume flux balance
    so Global Mass Balance Error (GMBE) is verified directly at machine precision.
    """
    nx, ny = domain.nx, domain.ny
    dx, dy = domain.dx, domain.dy
    xc = (np.arange(nx) + 0.5) * dx
    yc = (np.arange(ny) + 0.5) * dy
    XX, YY = np.meshgrid(xc, yc, indexing="ij")

    # Harmonic interface transmissivities
    Tx_face = np.zeros((nx + 1, ny), dtype=np.float64)
    Tx_face[1:nx, :] = 2.0 * T_field[:-1, :] * T_field[1:, :] / np.maximum(
        T_field[:-1, :] + T_field[1:, :], 1e-12
    )
    Ty_face = np.zeros((nx, ny + 1), dtype=np.float64)
    Ty_face[:, 1:ny] = 2.0 * T_field[:, :-1] * T_field[:, 1:] / np.maximum(
        T_field[:, :-1] + T_field[:, 1:], 1e-12
    )
    if bc_type == "dirichlet":
        Tx_face[0, :] = 2.0 * T_field[0, :]
        Tx_face[nx, :] = 2.0 * T_field[-1, :]
        Ty_face[:, 0] = 2.0 * T_field[:, 0]
        Ty_face[:, ny] = 2.0 * T_field[:, -1]

    # Stability sub-stepping (explicit CFL condition)
    max_diff = float(np.max(T_field / np.maximum(Sy_field, 1e-6)))
    cfl_dt = 0.2 * min(dx**2, dy**2) / max(max_diff, 1e-12)
    n_sub = max(1, int(np.ceil(domain.dt_days / cfl_dt)))
    dt = domain.dt_days / n_sub

    n_steps = int(round(domain.n_days / domain.dt_days))
    times = np.arange(n_steps + 1, dtype=np.float64) * domain.dt_days
    h_hist = np.zeros((n_steps + 1, nx, ny), dtype=np.float64)
    R_hist = np.zeros((n_steps, nx, ny), dtype=np.float64)
    P_hist = np.zeros((n_steps, nx, ny), dtype=np.float64)
    local_net_inflow_cum = np.zeros((nx, ny), dtype=np.float64)
    bnd_inflow_cum = 0.0

    h = np.broadcast_to(np.asarray(h0, dtype=np.float64), (nx, ny)).copy()
    h_hist[0] = h
    cell_area = dx * dy

    for step in range(n_steps):
        t_mid = (step + 0.5) * domain.dt_days
        R_curr = recharge_fn(t_mid, XX, YY)
        P_curr = pumping_fn(t_mid, XX, YY)
        R_hist[step] = R_curr
        P_hist[step] = P_curr

        for _ in range(n_sub):
            # Face fluxes q = -T * grad(h)
            qx = np.zeros((nx + 1, ny), dtype=np.float64)
            qx[1:nx, :] = -Tx_face[1:nx, :] * (h[1:, :] - h[:-1, :]) / dx
            qy = np.zeros((nx, ny + 1), dtype=np.float64)
            qy[:, 1:ny] = -Ty_face[:, 1:ny] * (h[:, 1:] - h[:, :-1]) / dy

            if bc_type == "dirichlet":
                qx[0, :] = -Tx_face[0, :] * (h[0, :] - h_dirichlet) / (0.5 * dx)
                qx[nx, :] = -Tx_face[nx, :] * (h_dirichlet - h[-1, :]) / (0.5 * dx)
                qy[:, 0] = -Ty_face[:, 0] * (h[:, 0] - h_dirichlet) / (0.5 * dy)
                qy[:, ny] = -Ty_face[:, ny] * (h_dirichlet - h[:, -1]) / (0.5 * dy)
                # Net inflow across boundary faces
                inflow_rate = (
                    np.sum(qx[0, :] - qx[nx, :]) * dy + np.sum(qy[:, 0] - qy[:, ny]) * dx
                )
                bnd_inflow_cum += inflow_rate * dt

            div_q = (qx[1:, :] - qx[:-1, :]) / dx + (qy[:, 1:] - qy[:, :-1]) / dy
            local_net_inflow_cum += (-div_q * cell_area) * dt
            dh = (dt / Sy_field) * (-div_q + R_curr - P_curr)
            h = h + dh

        h_hist[step + 1] = h

    # Exact Local Mass Balance Error (LMBE) per cell + Global Mass Balance Error (GMBE)
    local_ds_vol = Sy_field * (h_hist[-1] - h_hist[0]) * cell_area
    local_r_vol = np.sum(R_hist, axis=0) * domain.dt_days * cell_area
    local_p_vol = np.sum(P_hist, axis=0) * domain.dt_days * cell_area
    local_err_vol = np.abs(local_ds_vol - (local_r_vol - local_p_vol + local_net_inflow_cum))
    local_scale = max(
        float(np.mean(np.abs(local_r_vol))),
        float(np.mean(np.abs(local_p_vol))),
        float(np.mean(np.abs(local_ds_vol))),
        float(np.mean(np.abs(local_net_inflow_cum))),
        float(np.mean(Sy_field * np.abs(h_hist[0]) * cell_area)) * 1e-6,
        1e-12,
    )
    lmbe_field = local_err_vol / local_scale

    storage_change_vol = float(np.sum(local_ds_vol))
    total_recharge_vol = float(np.sum(local_r_vol))
    total_pumping_vol = float(np.sum(local_p_vol))
    expected_storage_change = total_recharge_vol - total_pumping_vol + bnd_inflow_cum
    mass_balance_err_vol = abs(storage_change_vol - expected_storage_change)
    init_storage_scale = float(np.sum(Sy_field * np.abs(h_hist[0])) * cell_area) * 1e-6
    mass_scale = max(
        total_recharge_vol, total_pumping_vol, abs(storage_change_vol), init_storage_scale, 1e-12
    )
    gmbe = mass_balance_err_vol / mass_scale

    # Domain-mean storage time series (mm equivalent water height)
    storage_mm = np.mean(Sy_field[None, :, :] * (h_hist - h_hist[0:1]), axis=(1, 2)) * 1000.0

    return {
        "X": XX,
        "Y": YY,
        "times_days": times,
        "h": h_hist,
        "R": R_hist,
        "P": P_hist,
        "storage_mm": storage_mm,
        "storage_change_m3": storage_change_vol,
        "recharge_m3": total_recharge_vol,
        "pumping_m3": total_pumping_vol,
        "boundary_inflow_m3": bnd_inflow_cum,
        "gmbe": gmbe,
        "lmbe_mean": float(np.mean(lmbe_field)),
        "lmbe_max": float(np.max(lmbe_field)),
    }


def recharge_pumping_identifiability_svd(
    t_days: np.ndarray,
    precip_series: np.ndarray,
    sy: float = 0.02,
    pumping_basis: np.ndarray | None = None,
) -> Dict[str, object]:
    """
    Analyze identifiability of decomposing net flux q(t) = cr * P_rain(t) - cp(t)
    from groundwater storage / head time series dS/dt alone.

    Constructs the linear forward design matrix mapping [cr, cp_0, cp_1, ...] (or
    [cr, cp_const, cp_seasonal]) to integrated storage change S(t) = integral(R - P)dt.
    """
    t = np.asarray(t_days, dtype=np.float64)
    rain = np.asarray(precip_series, dtype=np.float64)
    dt = np.gradient(t)

    # Column 0: cumulative recharge per unit cr
    col_r = np.cumsum(rain * dt)

    if pumping_basis is None:
        # Constant pumping + monsoon/dry harmonic pumping modes
        col_p_const = -np.cumsum(np.ones_like(t) * dt)
        col_p_cos = -np.cumsum(np.cos(2.0 * np.pi * t / 365.25) * dt)
        col_p_sin = -np.cumsum(np.sin(2.0 * np.pi * t / 365.25) * dt)
        A = np.column_stack([col_r, col_p_const, col_p_cos, col_p_sin])
    else:
        A = np.column_stack([col_r, -np.cumsum(pumping_basis * dt[:, None], axis=0)])

    # Normalize columns to compare conditioning independent of units
    col_norms = np.linalg.norm(A, axis=0)
    A_norm = A / np.maximum(col_norms, 1e-12)
    svals = np.linalg.svd(A_norm, compute_uv=False)
    cond = float(svals[0] / max(svals[-1], 1e-15))

    # Also check exact rank deficiency when unconstrained R(t) and P(t) share time grid:
    # A_unconstrained = [I_T, -I_T] has rank T out of 2T parameters (T-dim nullspace).
    return {
        "singular_values_normalized": svals.tolist(),
        "condition_number": cond,
        "unconstrained_nullspace_fraction": 0.5,  # R+c, P+c produces identical observations
    }
