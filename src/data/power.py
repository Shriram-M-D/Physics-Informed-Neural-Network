"""Map stations to NASA POWER 0.5 x 0.625 deg cells and build monthly features."""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

CELLS = ("data_external/power_cells/power_cells_daily_2011.parquet"
         if os.path.exists("data_external/power_cells/power_cells_daily_2011.parquet")
         else "data_external/power_cells/power_cells_daily.parquet")
DLAT, DLON = 0.5, 0.625


def cell_of(lat: float, lon: float) -> tuple[int, int]:
    return int(np.floor(lat / DLAT)), int(np.floor(lon / DLON))


def monthly_features(stations: pd.DataFrame) -> pd.DataFrame:
    """stations: columns station_code, lat, lon -> station_code, month, met features."""
    e = pd.read_parquet(CELLS)
    e["date"] = pd.to_datetime(e.date)
    e["month"] = e.date.dt.to_period("M")
    g = e.groupby(["cell_i", "cell_j", "month"]).agg(
        rain=("PRECTOTCORR", "sum"), gwetroot=("GWETROOT", "mean"),
        gwettop=("GWETTOP", "mean"), evland=("EVLAND", "mean"),
        t2m=("T2M", "mean"), rh2m=("RH2M", "mean"),
    ).reset_index().sort_values(["cell_i", "cell_j", "month"])
    key = ["cell_i", "cell_j"]
    for w in (3, 6, 12):
        g[f"rain_s{w}"] = g.groupby(key).rain.transform(
            lambda s: s.rolling(w, min_periods=max(2, w // 2)).sum())
    for v in ("gwetroot", "gwettop"):
        for w in (3, 6):
            g[f"{v}_r{w}"] = g.groupby(key)[v].transform(
                lambda s: s.rolling(w, min_periods=max(2, w // 2)).mean())
    st = stations[["station_code", "lat", "lon"]].drop_duplicates("station_code").copy()
    ci = [cell_of(a, b) for a, b in zip(st.lat, st.lon)]
    st["cell_i"] = [c[0] for c in ci]
    st["cell_j"] = [c[1] for c in ci]
    return st.merge(g, on=key, how="left").drop(columns=key)
