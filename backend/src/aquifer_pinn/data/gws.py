"""Groundwater-storage anomaly at mascon scale (KB addendum §6.3, fix C3).

    ΔGWS_M(t) = ΔTWS_M(t) − ΔSM_M(t) − ΔSW_M(t)

  ΔTWS : JPL mascon TWS anomaly, re-referenced to config.ANOMALY_BASELINE  (grace.py)
  ΔSM  : ERA5-Land soil water 0–289 cm, averaged over each mascon's land cells, as an anomaly
         over the same baseline (era5.py)
  ΔSW  : surface water (reservoirs, tanks). No free gridded product covers it, so it is NOT
         removed (sw_removed = False) — a documented limitation (Akl, Thomas & Clarke 2025
         show this biases GGDI). Snow and glaciers are absent in Karnataka.

σ(ΔGWS) is taken as GRACE σ; ERA5-Land soil-moisture error is not quantified by the product.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from aquifer_pinn.config import ANOMALY_BASELINE, KARNATAKA, PROCESSED_DIR, Region

GRACE_RES = 0.5


def cell_to_mascon(lat: np.ndarray, lon: np.ndarray, labels: xr.DataArray) -> np.ndarray:
    """Mascon label for each (lat, lon) point via the 0.5° GRACE cell containing it; −1 outside."""
    lat, lon = np.asarray(lat, float), np.asarray(lon, float)
    lat0 = float(labels.lat.min()) - GRACE_RES / 2
    lon0 = float(labels.lon.min()) - GRACE_RES / 2
    j = np.floor((lat - lat0) / GRACE_RES).astype(int)
    i = np.floor((lon - lon0) / GRACE_RES).astype(int)
    ok = (j >= 0) & (j < labels.sizes["lat"]) & (i >= 0) & (i < labels.sizes["lon"])
    out = np.full(lat.shape, -1, dtype=int)
    lab = labels.transpose("lat", "lon").values  # lat ascending
    out[ok] = lab[j[ok], i[ok]]
    return out


def mascon_mean(field: xr.DataArray, labels: xr.DataArray) -> pd.DataFrame:
    """
    Area-weighted (cos lat) mean of a (time, lat, lon) field over each mascon's cells.
    NaN cells (e.g. ERA5-Land ocean) are skipped. Returns long table mascon_id, month, value.
    """
    lon2, lat2 = np.meshgrid(field.lon.values, field.lat.values)
    m = cell_to_mascon(lat2.ravel(), lon2.ravel(), labels)
    w = np.cos(np.deg2rad(lat2.ravel()))
    vals = field.transpose("time", "lat", "lon").values.reshape(field.sizes["time"], -1)
    months = pd.to_datetime(field.time.values).strftime("%Y-%m")
    rows = []
    for mid in np.unique(m[m >= 0]):
        sel = m == mid
        v, ww = vals[:, sel], w[sel]
        good = np.isfinite(v)
        mean = np.where(good.any(1), np.nansum(v * ww, 1) / np.maximum((good * ww).sum(1), 1e-12), np.nan)
        rows.append(pd.DataFrame({"mascon_id": int(mid), "month": months, "value": mean,
                                  "n_cells": int(sel.sum())}))
    return pd.concat(rows, ignore_index=True)


def anomaly_by_group(df: pd.DataFrame, col: str, baseline=ANOMALY_BASELINE) -> pd.Series:
    in_base = (df["month"] >= baseline[0]) & (df["month"] <= baseline[1])
    ref = df[in_base].groupby("mascon_id")[col].mean()
    return df[col] - df["mascon_id"].map(ref)


def process(region: Region = KARNATAKA) -> Path:
    gdir = PROCESSED_DIR / "grace"
    series = pd.read_csv(gdir / f"mascon_series_{region.id}.csv")
    labels = xr.open_dataset(gdir / f"grace_{region.id}.nc")["mascon"]
    era = xr.open_dataset(PROCESSED_DIR / "era5land" / f"era5land_{region.id}.nc")

    sm = mascon_mean(era["sm_column"], labels).rename(columns={"value": "sm_mm", "n_cells": "n_era5_cells"})
    sm["sm_anom_mm"] = anomaly_by_group(sm, "sm_mm")
    out = series.merge(sm[["mascon_id", "month", "sm_anom_mm", "n_era5_cells"]], on=["mascon_id", "month"], how="left")
    out["gws_mm"] = out["tws_mm"] - out["sm_anom_mm"]
    out["sw_removed"] = False
    path = PROCESSED_DIR / "gws" / f"mascon_gws_{region.id}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, index=False)
    return path
