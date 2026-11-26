"""GRACE / GRACE-FO terrestrial water storage: JPL RL06.3 Mascon, CRI-filtered (v04).

Product: TELLUS_GRAC-GRFO_MASCON_CRI_GRID_RL06.3_V4 (NASA PO.DAAC; free NASA Earthdata login).
  - lwe_thickness: TWS anomaly, cm liquid-water-equivalent, relative to the 2004.0–2009.999 mean
  - uncertainty:   1-sigma, cm — applies to the whole 3-degree mascon, not to a 0.5-degree cell
  - grid: 0.5 degree, lon 0–360, but values are 3-degree equal-area mascons (4,551 globally)

Key rule (KB addendum C1/C2): never interpolate GRACE below mascon scale. We identify which
0.5-degree cells belong to the same mascon and work at mascon level.
Missing months (e.g. the 2017-07 → 2018-05 GRACE/GRACE-FO gap) stay missing — no gap filling.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from aquifer_pinn.config import ANOMALY_BASELINE, KARNATAKA, PROCESSED_DIR, RAW_DIR, Region

SHORT_NAME = "TELLUS_GRAC-GRFO_MASCON_CRI_GRID_RL06.3_V4"
RAW = RAW_DIR / "grace"


def download(short_name: str = SHORT_NAME) -> list[Path]:
    """Download the global mascon file(s) via `earthaccess` (needs EARTHDATA_USERNAME/PASSWORD)."""
    import earthaccess

    if not (os.getenv("EARTHDATA_USERNAME") and os.getenv("EARTHDATA_PASSWORD")):
        raise RuntimeError(
            "Set EARTHDATA_USERNAME and EARTHDATA_PASSWORD in backend/.env "
            "(free account: https://urs.earthdata.nasa.gov/users/new)"
        )
    earthaccess.login(strategy="environment")
    granules = earthaccess.search_data(short_name=short_name)
    if not granules:
        raise RuntimeError(f"No granules found for {short_name}")
    RAW.mkdir(parents=True, exist_ok=True)
    return [Path(p) for p in earthaccess.download(granules, str(RAW))]


def _find_raw() -> Path:
    files = sorted(RAW.glob("GRCTellus.JPL.*.nc"))
    if not files:
        raise FileNotFoundError(f"No JPL mascon file in {RAW}; run scripts/download_grace.py")
    return files[-1]


def open_subset(region: Region = KARNATAKA, path: Path | None = None) -> xr.Dataset:
    """Open the global file and cut the padded region. Returns lwe (mm), sigma (mm), lon −180..180."""
    ds = xr.open_dataset(path or _find_raw(), decode_times=True)
    ds = ds.assign_coords(lon=(((ds.lon + 180) % 360) - 180)).sortby("lon")
    w, s, e, n = region.padded_bbox
    ds = ds.sel(lon=slice(w, e), lat=slice(s, n))
    out = xr.Dataset(
        {
            "tws": (ds["lwe_thickness"] * 10.0).assign_attrs(units="mm", long_name="TWS anomaly"),
            "sigma": (ds["uncertainty"] * 10.0).assign_attrs(units="mm", long_name="1-sigma (per mascon)"),
        }
    )
    if "land_mask" in ds:
        out["land_mask"] = ds["land_mask"]
    # month label (YYYY-MM) from the mid-month timestamp
    out = out.assign_coords(month=("time", pd.to_datetime(out.time.values).strftime("%Y-%m")))
    return out


def identify_mascons(tws: xr.DataArray, decimals: int = 4) -> xr.DataArray:
    """
    Label 0.5-degree cells that belong to the same mascon: cells of one mascon carry identical
    time series in the gridded product. Cells modified by the CRI coastline filter can differ
    slightly and then form their own group — they are kept, flagged by small group size.

    Returns an int DataArray (lat, lon) of mascon labels (−1 where all-NaN).
    """
    arr = tws.transpose("lat", "lon", "time").values
    ny, nx, _ = arr.shape
    labels = np.full((ny, nx), -1, dtype=int)
    keys: dict[bytes, int] = {}
    for j in range(ny):
        for i in range(nx):
            ts = arr[j, i]
            if np.all(np.isnan(ts)):
                continue
            k = np.round(np.nan_to_num(ts, nan=-9999.0), decimals).tobytes()
            labels[j, i] = keys.setdefault(k, len(keys))
    return xr.DataArray(labels, coords={"lat": tws.lat, "lon": tws.lon}, dims=("lat", "lon"), name="mascon")


def mascon_table(ds: xr.Dataset, labels: xr.DataArray) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Collapse cells to one record per mascon.
    Returns:
      mascons: mascon_id, n_cells, lon/lat bounds of its cells, centroid
      series:  long table mascon_id, month, tws_mm, sigma_mm
    """
    lab = labels.values
    lon2d, lat2d = np.meshgrid(labels.lon.values, labels.lat.values)
    rows, series = [], []
    for m in np.unique(lab[lab >= 0]):
        sel = lab == m
        j, i = np.argwhere(sel)[0]
        rows.append(
            {
                "mascon_id": int(m),
                "n_cells": int(sel.sum()),
                "lon_min": float(lon2d[sel].min()) - 0.25,
                "lon_max": float(lon2d[sel].max()) + 0.25,
                "lat_min": float(lat2d[sel].min()) - 0.25,
                "lat_max": float(lat2d[sel].max()) + 0.25,
                "lon_c": float(lon2d[sel].mean()),
                "lat_c": float(lat2d[sel].mean()),
            }
        )
        tws = ds["tws"].isel(lat=j, lon=i).values
        sig = ds["sigma"].isel(lat=j, lon=i).values
        series.append(pd.DataFrame({
            "mascon_id": int(m),
            "month": ds["month"].values,
            # actual solution mid-date: two months in the JPL record contain two solutions each
            "date": pd.to_datetime(ds["time"].values).strftime("%Y-%m-%d"),
            "tws_mm": tws,
            "sigma_mm": sig,
        }))
    return pd.DataFrame(rows), pd.concat(series, ignore_index=True)


def rebaseline(series: pd.DataFrame, baseline: tuple[str, str] = ANOMALY_BASELINE) -> pd.DataFrame:
    """
    Re-reference mascon TWS anomalies from JPL's 2004–2009 mean to `baseline` (config default
    2013–2019, the period covered by the CGWB wells). Subtracting a per-mascon constant changes
    no information; σ is unaffected.
    """
    in_base = (series["month"] >= baseline[0]) & (series["month"] <= baseline[1])
    ref = series[in_base].groupby("mascon_id")["tws_mm"].mean()
    out = series.copy()
    out["tws_mm"] = out["tws_mm"] - out["mascon_id"].map(ref)
    out["baseline"] = f"{baseline[0]}_{baseline[1]}"
    return out


def process(region: Region = KARNATAKA) -> dict[str, Path]:
    """Raw global file -> processed region files (NetCDF grid + mascon tables)."""
    out_dir = PROCESSED_DIR / "grace"
    out_dir.mkdir(parents=True, exist_ok=True)
    ds = open_subset(region)
    labels = identify_mascons(ds["tws"])
    ds["mascon"] = labels
    mascons, series = mascon_table(ds, labels)
    series = rebaseline(series)
    paths = {
        "grid": out_dir / f"grace_{region.id}.nc",
        "mascons": out_dir / f"mascons_{region.id}.csv",
        "series": out_dir / f"mascon_series_{region.id}.csv",
    }
    ds.to_netcdf(paths["grid"])
    mascons.to_csv(paths["mascons"], index=False)
    series.to_csv(paths["series"], index=False)
    return paths
