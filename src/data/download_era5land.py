"""Download ERA5-Land daily meteorology per station from the Open-Meteo archive API.

No API key required.  Produces one parquet per batch plus a combined file:
``data_external/era5land/era5land_stations_daily.parquet`` with columns
station_code,date,precip_mm,et0_mm,sm0_7,sm7_28,sm28_100,t2m.
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np
import pandas as pd
import urllib.parse
import urllib.request

OUT = "data_external/era5land"
DAILY = ",".join(
    [
        "precipitation_sum",
        "et0_fao_evapotranspiration",
        "soil_moisture_0_to_7cm_mean",
        "soil_moisture_7_to_28cm_mean",
        "soil_moisture_28_to_100cm_mean",
        "temperature_2m_mean",
    ]
)
RENAME = {
    "precipitation_sum": "precip_mm",
    "et0_fao_evapotranspiration": "et0_mm",
    "soil_moisture_0_to_7cm_mean": "sm0_7",
    "soil_moisture_7_to_28cm_mean": "sm7_28",
    "soil_moisture_28_to_100cm_mean": "sm28_100",
    "temperature_2m_mean": "t2m",
}


def fetch(lats, lons, start, end, timeout=120):
    q = {
        "latitude": ",".join(f"{v:.5f}" for v in lats),
        "longitude": ",".join(f"{v:.5f}" for v in lons),
        "start_date": start,
        "end_date": end,
        "daily": DAILY,
        "timezone": "Asia/Kolkata",
    }
    url = "https://archive-api.open-meteo.com/v1/archive?" + urllib.parse.urlencode(q)
    for attempt in range(5):
        try:
            with urllib.request.urlopen(url, timeout=timeout) as r:
                return json.loads(r.read().decode())
        except Exception as e:  # noqa: BLE001
            print(f"  retry {attempt}: {e}", flush=True)
            time.sleep(20 * (attempt + 1))
    raise RuntimeError("download failed")


def main():
    os.makedirs(OUT, exist_ok=True)
    stations = pd.read_csv(sys.argv[1] if len(sys.argv) > 1 else "data_external/nwic/tel_station_meta.csv")
    start = sys.argv[2] if len(sys.argv) > 2 else "2018-01-01"
    end = sys.argv[3] if len(sys.argv) > 3 else "2026-11-30"
    batch = 8
    frames = []
    for i in range(0, len(stations), batch):
        chunk = stations.iloc[i : i + batch]
        cache = f"{OUT}/batch_{i:04d}_{start}_{end}.parquet"
        if os.path.exists(cache):
            frames.append(pd.read_parquet(cache))
            continue
        print(f"batch {i}-{i+len(chunk)}", flush=True)
        js = fetch(chunk.lat.tolist(), chunk.lon.tolist(), start, end)
        if isinstance(js, dict):
            js = [js]
        rows = []
        for sid, loc in zip(chunk.station_code.tolist(), js):
            dd = loc["daily"]
            n = len(dd["time"])
            rows.append(
                pd.DataFrame(
                    {
                        "station_code": sid,
                        "date": dd["time"],
                        **{RENAME[k]: dd[k] if k in dd else [np.nan] * n for k in RENAME},
                    }
                )
            )
        part = pd.concat(rows, ignore_index=True)
        part.to_parquet(cache, index=False)
        frames.append(part)
        time.sleep(8)
    allf = pd.concat(frames, ignore_index=True)
    allf.to_parquet(f"{OUT}/era5land_stations_daily.parquet", index=False)
    print("rows", len(allf), "stations", allf.station_code.nunique())


if __name__ == "__main__":
    main()
