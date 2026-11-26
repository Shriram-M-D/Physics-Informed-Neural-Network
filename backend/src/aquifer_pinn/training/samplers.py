"""Collocation-point samplers: uniform, Latin hypercube, and residual-based adaptive (RAR-D)."""

from __future__ import annotations

import numpy as np
import torch
from scipy.stats import qmc


def _scale(u: np.ndarray, lb, ub) -> np.ndarray:
    lb, ub = np.asarray(lb, float), np.asarray(ub, float)
    return lb + u * (ub - lb)


def uniform(n: int, lb, ub, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return _scale(rng.random((n, len(lb))), lb, ub)


def latin_hypercube(n: int, lb, ub, seed: int = 0) -> np.ndarray:
    return _scale(qmc.LatinHypercube(d=len(lb), seed=seed).random(n), lb, ub)


def rar_d(
    residual_fn,
    n: int,
    lb,
    ub,
    n_candidates: int = 100_000,
    k: float = 1.0,
    c: float = 1.0,
    seed: int = 0,
    device: str | torch.device = "cpu",
) -> np.ndarray:
    """
    Residual-based adaptive distribution (Wu et al. 2023, CMAME):
    sample n points from a dense candidate set with p(x) ∝ |r(x)|^k / mean(|r|^k) + c.

    residual_fn: maps a (M, d) float tensor (requires_grad) -> (M, 1) residual tensor.
    """
    rng = np.random.default_rng(seed)
    cand = uniform(n_candidates, lb, ub, seed=seed)
    x = torch.tensor(cand, dtype=torch.float32, device=device, requires_grad=True)
    r = residual_fn(x).detach().abs().cpu().numpy().ravel() ** k
    p = r / r.mean() + c
    p = p / p.sum()
    idx = rng.choice(n_candidates, size=n, replace=False, p=p)
    return cand[idx]
