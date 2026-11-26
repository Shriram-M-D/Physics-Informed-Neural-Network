"""Mass-balance error metrics.

Mamud et al. (2024) definitions (unit area, rho_w = 1), for cells i = 1..N with face fluxes q:
    LMBE_i = | q_{i+1/2} - q_{i-1/2} |            local mass-balance error of cell i
    GMBE   = sum_i LMBE_i                         global mass-balance error
Their tables report max LMBE, mean LMBE and GMBE; the table values (GMBE ≈ N_cells × mean LMBE)
show the sum is over absolute values — a signed sum would telescope to q_N+1/2 − q_1/2 and hide
cancellation (KB addendum M2). We also report the scale-free version normalised by the mean |q|.
"""

from __future__ import annotations

import numpy as np


def lmbe(face_flux: np.ndarray) -> np.ndarray:
    q = np.asarray(face_flux, float).ravel()
    return np.abs(q[1:] - q[:-1])


def mass_balance_report(face_flux: np.ndarray) -> dict:
    q = np.asarray(face_flux, float).ravel()
    e = lmbe(q)
    scale = np.mean(np.abs(q))
    return {
        "mean_flux": float(np.mean(q)),
        "max_lmbe": float(e.max()),
        "mean_lmbe": float(e.mean()),
        "gmbe": float(e.sum()),
        "gmbe_signed": float(q[-1] - q[0]),
        "gmbe_relative": float(e.sum() / scale) if scale > 0 else float("nan"),
    }
