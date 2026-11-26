"""Evaluation metrics (KB addendum §5.2). All functions ignore NaN pairs."""

from __future__ import annotations

import numpy as np


def _pair(sim, obs) -> tuple[np.ndarray, np.ndarray]:
    sim, obs = np.asarray(sim, float).ravel(), np.asarray(obs, float).ravel()
    if sim.shape != obs.shape:
        raise ValueError(f"shape mismatch: {sim.shape} vs {obs.shape}")
    m = np.isfinite(sim) & np.isfinite(obs)
    return sim[m], obs[m]


def rmse(sim, obs) -> float:
    s, o = _pair(sim, obs)
    return float(np.sqrt(np.mean((s - o) ** 2)))


def mae(sim, obs) -> float:
    s, o = _pair(sim, obs)
    return float(np.mean(np.abs(s - o)))


def relative_l2(sim, ref) -> float:
    """||sim - ref||_2 / ||ref||_2 — the standard PINN benchmark error."""
    s, r = _pair(sim, ref)
    return float(np.linalg.norm(s - r) / np.linalg.norm(r))


def nse(sim, obs) -> float:
    """Nash–Sutcliffe efficiency: 1 - SSE / sum((obs - mean(obs))^2). 1 = perfect, 0 = mean-of-obs skill."""
    s, o = _pair(sim, obs)
    return float(1.0 - np.sum((s - o) ** 2) / np.sum((o - o.mean()) ** 2))


def kge(sim, obs, components: bool = False):
    """Kling–Gupta efficiency (Gupta et al. 2009): 1 - sqrt((r-1)^2 + (alpha-1)^2 + (beta-1)^2)."""
    s, o = _pair(sim, obs)
    r = np.corrcoef(s, o)[0, 1]
    alpha = s.std() / o.std()
    beta = s.mean() / o.mean()
    val = float(1.0 - np.sqrt((r - 1) ** 2 + (alpha - 1) ** 2 + (beta - 1) ** 2))
    return (val, {"r": float(r), "alpha": float(alpha), "beta": float(beta)}) if components else val


def mse(sim, obs) -> float:
    s, o = _pair(sim, obs)
    return float(np.mean((s - o) ** 2))


def skill_score(sim, obs, ref) -> float:
    """SS = 1 - MSE(sim) / MSE(ref), evaluated on the pairs where sim, obs and ref are all finite.
    ref is a reference forecast (persistence or climatology). SS > 0 means better than ref."""
    sim, obs, ref = (np.asarray(a, float).ravel() for a in (sim, obs, ref))
    m = np.isfinite(sim) & np.isfinite(obs) & np.isfinite(ref)
    return float(1.0 - np.mean((sim[m] - obs[m]) ** 2) / np.mean((ref[m] - obs[m]) ** 2))


def persistence_forecast(series, lead: int = 1) -> np.ndarray:
    """Forecast y[t] = y[t - lead] for an evenly spaced series (NaN for the first `lead` steps)."""
    y = np.asarray(series, float)
    out = np.full_like(y, np.nan)
    out[lead:] = y[:-lead]
    return out


def climatology_forecast(series, months) -> np.ndarray:
    """Forecast each value by the mean of the same calendar month over the series.
    For honest evaluation compute it on the training period only and apply to test."""
    y, months = np.asarray(series, float), np.asarray(months)
    out = np.full_like(y, np.nan)
    for m in np.unique(months):
        sel = months == m
        out[sel] = np.nanmean(y[sel])
    return out


def interval_coverage(obs, lower, upper) -> float:
    o, lo, up = (np.asarray(a, float).ravel() for a in (obs, lower, upper))
    m = np.isfinite(o) & np.isfinite(lo) & np.isfinite(up)
    return float(np.mean((o[m] >= lo[m]) & (o[m] <= up[m])))
