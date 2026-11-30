"""GRACE Groundwater Drought Index (R6, Thomas et al. 2017) and a damped-persistence GGDI forecast.

GGDI per mascon:
    dev(t)  = ΔGWS(t) − clim(month of t)            (remove the mean seasonal cycle)
    GGDI(t) = (dev(t) − mean(dev)) / std(dev)        (standardise over the full record)
GGDI < −1 is moderate drought, < −1.5 severe. ΔGWS here has ERA5-Land soil moisture removed but
NOT surface water (no free gridded product; see data/gws.py), so reservoir drawdown can leak in.

Forecast (lead L months): GGDI(t+L) ~ N(ρ_L · GGDI(t), σ_L²), with ρ_L, σ_L fitted by least squares
on pooled mascon pairs from a training period. This is the reference forecast any learned model
must beat; it is not a physics model.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm

Z90 = norm.ppf(0.95)


def ggdi(gws: pd.DataFrame) -> pd.DataFrame:
    """gws: one row per (mascon_id, month) with gws_mm. Returns it with clim_mm, dev_mm, ggdi,
    dev_mean, dev_std columns (the last two let a GGDI value be mapped back to mm)."""
    d = gws[["mascon_id", "month", "gws_mm"]].dropna().copy()
    d["cal"] = d["month"].str[5:7]
    d["clim_mm"] = d.groupby(["mascon_id", "cal"])["gws_mm"].transform("mean")
    d["dev_mm"] = d["gws_mm"] - d["clim_mm"]
    g = d.groupby("mascon_id")["dev_mm"]
    d["dev_mean"], d["dev_std"] = g.transform("mean"), g.transform("std")
    d["ggdi"] = (d["dev_mm"] - d["dev_mean"]) / d["dev_std"]
    return d.drop(columns="cal").sort_values(["mascon_id", "month"]).reset_index(drop=True)


def _shift_month(months: pd.Series, lead: int) -> pd.Series:
    return (pd.PeriodIndex(months, freq="M") + lead).strftime("%Y-%m").to_series(index=months.index)


def lead_pairs(g: pd.DataFrame, lead: int) -> pd.DataFrame:
    """(issue, valid) GGDI pairs exactly `lead` calendar months apart, per mascon."""
    a = g[["mascon_id", "month", "ggdi"]].copy()
    a["valid"] = _shift_month(a["month"], lead)
    b = g[["mascon_id", "month", "ggdi"]].rename(columns={"month": "valid", "ggdi": "ggdi_valid"})
    return a.merge(b, on=["mascon_id", "valid"])


def fit_damped(pairs: pd.DataFrame) -> tuple[float, float]:
    x, y = pairs["ggdi"].to_numpy(), pairs["ggdi_valid"].to_numpy()
    rho = float((x * y).sum() / (x * x).sum())
    return rho, float(np.std(y - rho * x, ddof=1))


def crps_gaussian(mu, sd, y) -> np.ndarray:
    z = (np.asarray(y) - mu) / sd
    return sd * (z * (2 * norm.cdf(z) - 1) + 2 * norm.pdf(z) - 1 / np.sqrt(np.pi))


def evaluate(pairs: pd.DataFrame, rho: float, sd: float) -> dict:
    """Scores on held-out pairs: MSE skill vs persistence (ρ=1) and climatology (0), CRPS, 90% coverage."""
    x, y = pairs["ggdi"].to_numpy(), pairs["ggdi_valid"].to_numpy()
    mu = rho * x
    mse = float(np.mean((y - mu) ** 2))
    return {
        "n": int(len(y)),
        "rmse": float(np.sqrt(mse)),
        "skill_vs_persistence": 1 - mse / float(np.mean((y - x) ** 2)),
        "skill_vs_climatology": 1 - mse / float(np.mean(y**2)),
        "crps": float(crps_gaussian(mu, sd, y).mean()),
        "coverage_90": float(np.mean(np.abs(y - mu) <= Z90 * sd)),
    }
