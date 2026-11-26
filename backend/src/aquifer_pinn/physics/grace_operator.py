"""Footprint-aware GRACE observation operator for model fields (KB addendum §6.3).

A model predicts a field at N points (e.g. S_y·Δh at 0.05° cell centres). GRACE observes one
number per ~3° mascon. The operator is a fixed (M × N) row-normalised, area-weighted averaging
matrix A, so that

    ΔGWS_pred = A @ field          (differentiable, used inside the PINN loss)
    L_GRACE   = mean( ((A @ field − ΔGWS_obs) / σ)² )
"""

from __future__ import annotations

import numpy as np
import torch
import xarray as xr

from aquifer_pinn.data.gws import cell_to_mascon


class MasconOperator(torch.nn.Module):
    def __init__(self, lat: np.ndarray, lon: np.ndarray, labels: xr.DataArray, mascon_ids=None):
        super().__init__()
        m = cell_to_mascon(np.asarray(lat), np.asarray(lon), labels)
        ids = np.unique(m[m >= 0]) if mascon_ids is None else np.asarray(mascon_ids)
        w = np.cos(np.deg2rad(np.asarray(lat, float)))
        rows, cols, vals = [], [], []
        for r, mid in enumerate(ids):
            sel = np.flatnonzero(m == mid)
            if sel.size == 0:
                raise ValueError(f"mascon {mid} has no model points")
            ww = w[sel] / w[sel].sum()
            rows += [r] * sel.size
            cols += sel.tolist()
            vals += ww.tolist()
        A = torch.sparse_coo_tensor(
            torch.tensor([rows, cols]), torch.tensor(vals, dtype=torch.float32), (len(ids), len(m)),
            check_invariants=True,  # built once, so the validation cost is negligible
        ).coalesce()
        self.register_buffer("A", A)
        self.mascon_ids = ids.tolist()
        self.n_points = np.bincount(np.searchsorted(ids, m[np.isin(m, ids)]), minlength=len(ids))

    def forward(self, field: torch.Tensor) -> torch.Tensor:
        """field: (N,) or (N, k) -> (M,) or (M, k)."""
        A = self.A.to(dtype=field.dtype)
        squeeze = field.dim() == 1
        out = torch.sparse.mm(A, field[:, None] if squeeze else field)
        return out[:, 0] if squeeze else out


def grace_loss(pred: torch.Tensor, obs: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
    """σ-weighted squared misfit, ignoring NaN observations (missing months)."""
    ok = torch.isfinite(obs) & torch.isfinite(sigma)
    return (((pred - obs) / sigma)[ok] ** 2).mean()
