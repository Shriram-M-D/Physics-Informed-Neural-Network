"""Download NASA POWER daily meteorology per 0.5 x 0.625 deg cell (no API key).

POWER snaps every request to its native grid, so querying one representative
coordinate per cell is enough.  Stations are then mapped to cells.

Usage: python3.13 src/data/download_power_cells.py station_meta1.csv [more.csv]
Out:   data_external/power_cells/cell_<i>_<j>.json
       data_external/power_cells/power_cells_daily.parquet (cell_i, cell_j, date, vars)
"""
from __future__ import annotations

import json
import os
import sys
import time
import urllib.parse
import urllib.request

import numpy as np
import pandas as pd

OUT = "data_external/power_cells"
PARS = ["PRECTOTCORR", "GWETROOT", "GWETTOP", "EVLAND", "T2M", "RH2M"]
START, END = "20110101", "20261130"
DLAT, DLON = 0.5, 0.625


def cell_of(lat, lon):
    return int(np.floor(lat / DLAT)), int(np.floor(lon / DLON))


def center(i, j):
    return (i + 0.5) * DLAT, (j + 0.5) * DLON


def fetch(lat: float, lon: float) -> dict:
    q = {
        "parameters": ",".join(PARS), "community": "AG",
        "longitude": f"{lon:.3f}", "latitude": f"{lat:.3f}",
        "start": START, "end": END, "format": "JSON",
    }
    url = "https://power.larc.nasa.gov/api/temporal/daily/point?" + urllib.parse.urlencode(q)
    for attempt in range(5):
        try:
            with urllib.request.urlopen(url, timeout=90) as r:
                return json.loads(r.read().decode())
        except Exception as e:  # noqa: BLE001
            print(f"    retry {attempt}: {e}", flush=True)
            time.sleep(8 * (attempt + 1))
    raise RuntimeError(f"POWER failed for cell {lat},{lon}")


def main():
    os.makedirs(OUT, exist_ok=True)
    frames = []
    for path in sys.argv[1:]:
        st = pd.read_csv(path)
        frames.append(st[["lat", "lon"]])
    st = pd.concat(frames).drop_duplicates()
    cells = sorted({cell_of(r.lat, r.lon) for r in st.itertuples()})
    print("unique POWER cells:", len(cells), flush=True)
    rows = []
    for n, (i, j) in enumerate(cells, 1):
        cache = f"{OUT}/cell11_{i}_{j}.json"
        js = json.load(open(cache)) if os.path.exists(cache) else None
        if js is None:
            lat, lon = center(i, j)
            js = fetch(lat, lon)
            json.dump(js, open(cache, "w"))
            time.sleep(1.0)
        p = js["properties"]["parameter"]
        df = pd.DataFrame(p)
        df.index = pd.to_datetime(df.index, format="%Y%m%d")
        df = df.reset_index().rename(columns={"index": "date"})
        df["cell_i"], df["cell_j"] = i, j
        rows.append(df)
        if n % 20 == 0:
            print(f"{n}/{len(cells)}", flush=True)
    allf = pd.concat(rows, ignore_index=True)
    allf.to_parquet(f"{OUT}/power_cells_daily_2011.parquet", index=False)
    print("rows", len(allf), "cells", allf.groupby(["cell_i", "cell_j"]).ngroups)


if __name__ == "__main__":
    main()
