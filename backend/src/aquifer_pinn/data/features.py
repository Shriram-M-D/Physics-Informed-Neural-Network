"""Per-well forcing features from ERA5-Land (nearest 0.1° cell) for baseline models.

For every station and month we take P, ET, T2m and runoff at the nearest ERA5-Land cell (land
cells only) and add trailing accumulations over 1, 3, 6 and 12 months. Only past and current
months are used (no look-ahead).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import xarray as xr

from aquifer_pinn.config import KARNATAKA, PROCESSED_DIR, Region

FORCING_VARS = ["precip", "et", "runoff", "t2m"]
WINDOWS = [1, 3, 6, 12]


def nearest_land_cell(era: xr.Dataset, lat: np.ndarray, lon: np.ndarray, var: str = "precip"):
    """Index (j, i) of the nearest ERA5-Land cell with data (ERA5-Land is NaN over the sea)."""
    land = np.isfinite(era[var].isel(time=0).values)
    lat2, lon2 = np.meshgrid(era.lat.values, era.lon.values, indexing="ij")
    cand = np.argwhere(land)
    clat, clon = lat2[land], lon2[land]
    out = []
    for la, lo in zip(lat, lon):
        d = (clat - la) ** 2 + ((clon - lo) * np.cos(np.deg2rad(la))) ** 2
        out.append(cand[np.argmin(d)])
    return np.array(out)


def station_forcing(stations: pd.DataFrame, region: Region = KARNATAKA) -> pd.DataFrame:
    """Long table: station_id, month, precip, et, runoff, t2m, and trailing sums/means."""
    era = xr.open_dataset(PROCESSED_DIR / "era5land" / f"era5land_{region.id}.nc").load()
    months = pd.to_datetime(era.time.values).strftime("%Y-%m")
    idx = nearest_land_cell(era, stations["lat"].to_numpy(), stations["lon"].to_numpy())
    frames = []
    for sid, (j, i) in zip(stations["station_id"], idx):
        d = pd.DataFrame({"station_id": sid, "month": months})
        for v in FORCING_VARS:
            d[v] = era[v].values[:, j, i]
        for w in WINDOWS[1:]:
            for v in ("precip", "et", "runoff"):
                d[f"{v}_{w}m"] = d[v].rolling(w, min_periods=w).sum()
            d[f"t2m_{w}m"] = d["t2m"].rolling(w, min_periods=w).mean()
        d["p_minus_et_12m"] = d["precip_12m"] - d["et_12m"]
        frames.append(d)
    return pd.concat(frames, ignore_index=True)


def forcing_sequences(forcing: pd.DataFrame, keys: pd.DataFrame, length: int = 12,
                      vars_: list[str] = FORCING_VARS) -> np.ndarray:
    """(n, length, len(vars_)) monthly forcing ending at each key's month (inclusive). NaN if short."""
    out = np.full((len(keys), length, len(vars_)), np.nan, dtype=np.float32)
    by_station = {sid: g.set_index("month")[vars_] for sid, g in forcing.groupby("station_id")}
    for n, (sid, month) in enumerate(zip(keys["station_id"], keys["month"])):
        g = by_station[sid]
        if month not in g.index:
            continue
        pos = g.index.get_loc(month)
        if pos + 1 >= length:
            out[n] = g.iloc[pos + 1 - length: pos + 1].to_numpy(np.float32)
    return out
