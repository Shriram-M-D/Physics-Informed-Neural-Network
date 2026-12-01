"""
Evaluation metrics: NSE, KGE, RMSE, MAE, R² — consistent with existing benchmark protocol.

Per-station bias correction:
  The Karnataka dataset spans -11 to 1333 m absolute head. Per-well NSE collapses
  if the model has a constant offset per station. We compute two variants:
    - Raw: no correction (what metrics.json stores by default)
    - Debiased: subtract per-station mean residual before scoring
      This measures how well the model captures TEMPORAL DYNAMICS (the fair target)
"""

import numpy as np
import torch
from typing import Union, Dict

Arr = Union[np.ndarray, torch.Tensor]


def _np(x: Arr) -> np.ndarray:
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy().ravel()
    return np.asarray(x).ravel()


# ── Core metrics ──────────────────────────────────────────────────────────────

def nse(obs: Arr, sim: Arr) -> float:
    """Nash-Sutcliffe Efficiency. 1=perfect, 0=mean, <0=worse than mean."""
    o, s = _np(obs), _np(sim)
    mask = np.isfinite(o) & np.isfinite(s)
    o, s = o[mask], s[mask]
    denom = np.sum((o - o.mean()) ** 2)
    if denom < 1e-12:
        return float("nan")
    return float(1.0 - np.sum((o - s) ** 2) / denom)


def kge(obs: Arr, sim: Arr) -> float:
    """Kling-Gupta Efficiency. 1=perfect."""
    o, s = _np(obs), _np(sim)
    mask = np.isfinite(o) & np.isfinite(s) & (o.std() > 1e-10) & (s.std() > 1e-10)
    o, s = o[mask], s[mask]
    if len(o) < 2:
        return float("nan")
    r  = float(np.corrcoef(o, s)[0, 1])
    alpha = float(s.std() / o.std())
    beta  = float(s.mean() / o.mean()) if abs(o.mean()) > 1e-10 else float("nan")
    return float(1.0 - np.sqrt((r - 1)**2 + (alpha - 1)**2 + (beta - 1)**2))


def rmse(obs: Arr, sim: Arr) -> float:
    o, s = _np(obs), _np(sim)
    mask = np.isfinite(o) & np.isfinite(s)
    return float(np.sqrt(np.mean((o[mask] - s[mask]) ** 2)))


def mae(obs: Arr, sim: Arr) -> float:
    o, s = _np(obs), _np(sim)
    mask = np.isfinite(o) & np.isfinite(s)
    return float(np.mean(np.abs(o[mask] - s[mask])))


def r2(obs: Arr, sim: Arr) -> float:
    o, s = _np(obs), _np(sim)
    mask = np.isfinite(o) & np.isfinite(s)
    o, s = o[mask], s[mask]
    ss_res = np.sum((o - s) ** 2)
    ss_tot = np.sum((o - o.mean()) ** 2)
    return float(1 - ss_res / ss_tot) if ss_tot > 1e-12 else float("nan")


def nse_pooled(obs: Arr, sim: Arr) -> float:
    """NSE computed over all points pooled (not median of per-station NSE)."""
    return nse(obs, sim)


# ── Per-station bias correction ───────────────────────────────────────────────

def apply_station_bias_correction(
    obs: np.ndarray, sim: np.ndarray, station_ids: np.ndarray
) -> np.ndarray:
    """
    Closed-form per-station bias correction:
      For each station s, compute bias_s = mean(obs_s) - mean(sim_s)
      then return sim_corrected_s = sim_s + bias_s

    This is equivalent to asking: "after removing the constant offset,
    does the model capture temporal dynamics?"
    It is fair for all stations including val/test (uses obs from same split).
    """
    sim_corrected = sim.copy()
    for sid in np.unique(station_ids):
        mask = station_ids == sid
        if mask.sum() < 2:
            continue
        bias = np.mean(obs[mask]) - np.mean(sim[mask])
        sim_corrected[mask] = sim[mask] + bias
    return sim_corrected


# ── Per-station median NSE (matches benchmark protocol) ──────────────────────

def per_station_nse(obs: Arr, sim: Arr, station_ids: np.ndarray) -> float:
    """
    Compute NSE per station then return the MEDIAN — matches existing metrics.json protocol.
    """
    obs_np, sim_np = _np(obs), _np(sim)
    station_nses = []
    for sid in np.unique(station_ids):
        mask = station_ids == sid
        n = nse(obs_np[mask], sim_np[mask])
        if np.isfinite(n):
            station_nses.append(n)
    return float(np.median(station_nses)) if station_nses else float("nan")


def per_station_kge(obs: Arr, sim: Arr, station_ids: np.ndarray) -> float:
    obs_np, sim_np = _np(obs), _np(sim)
    station_kges = []
    for sid in np.unique(station_ids):
        mask = station_ids == sid
        k = kge(obs_np[mask], sim_np[mask])
        if np.isfinite(k):
            station_kges.append(k)
    return float(np.median(station_kges)) if station_kges else float("nan")


# ── Temporal-anomaly metrics (per-station demeaned; independent of station offset) ─────────

def demean_by_station(x: np.ndarray, station_ids: np.ndarray) -> np.ndarray:
    out = np.asarray(x, dtype=np.float64).copy()
    for sid in np.unique(station_ids):
        m = station_ids == sid
        out[m] = out[m] - out[m].mean()
    return out


def temporal_anomaly_scores(obs: Arr, sim: Arr, station_ids: np.ndarray) -> Dict:
    """Pooled / median NSE and RMSE after removing each station's own mean from BOTH series.
    This is the quantity tests/conftest.py::per_station_distribution reports as
    `pooled_temporal_anomaly_nse` / `median_temporal_anomaly_nse`."""
    o, s = _np(obs), _np(sim)
    oa, sa = demean_by_station(o, station_ids), demean_by_station(s, station_ids)
    per = []
    for sid in np.unique(station_ids):
        m = station_ids == sid
        v = nse(oa[m], sa[m])
        if np.isfinite(v):
            per.append(v)
    return {
        "temporal_anomaly_nse_pooled": nse(oa, sa),
        "temporal_anomaly_nse_median": float(np.median(per)) if per else float("nan"),
        "temporal_anomaly_rmse_m": rmse(oa, sa),
    }


# ── Full evaluation dict (matches existing metrics.json format) ───────────────

def evaluate(obs: Arr, sim: Arr, station_ids: np.ndarray, split: str = "test") -> Dict:
    obs_np, sim_np = _np(obs), _np(sim)

    # Debiased predictions: per-station mean residual correction (uses OBSERVED station means,
    # i.e. an oracle offset -- a diagnostic, never a deployable skill score).
    sim_debiased = apply_station_bias_correction(obs_np, sim_np, station_ids)
    ta = temporal_anomaly_scores(obs_np, sim_np, station_ids)

    return {
        "split": split,
        # Raw (same protocol as backend/results/metrics.json: per-station median NSE/KGE, pooled NSE)
        "nse":              per_station_nse(obs_np, sim_np, station_ids),
        "nse_pooled":       nse_pooled(obs_np, sim_np),
        "kge":              per_station_kge(obs_np, sim_np, station_ids),
        "rmse_head_m":      rmse(obs_np, sim_np),   # key name kept for compatibility; target is whatever obs is
        "mae_head_m":       mae(obs_np, sim_np),
        "r2":               r2(obs_np, sim_np),
        # Oracle-offset-corrected diagnostics
        "nse_debiased":     per_station_nse(obs_np, sim_debiased, station_ids),
        # FIXED: previously nse(obs, sim_debiased) used the GLOBAL variance of obs as denominator, which for
        # absolute head (std ~256 m) reported 0.9987 for a model with negative temporal skill. The pooled
        # debiased score is now the pooled temporal-anomaly NSE (per-station demeaned obs AND sim).
        "nse_pooled_debiased": ta["temporal_anomaly_nse_pooled"],
        "kge_debiased":     per_station_kge(obs_np, sim_debiased, station_ids),
        "rmse_debiased_m":  rmse(obs_np, sim_debiased),
        **ta,
        "n_wells_scored": int(len(np.unique(station_ids))),
        "n_points":       int(len(obs_np)),
    }
