"""Download NASA POWER daily meteorology for a list of stations (no API key).

POWER is 0.5 deg x 0.625 deg; we query each station's nearest cell.  Results are
cached per station so the script can be re-run safely.

Usage: python3.13 src/data/download_power.py data_external/nwic/tel_station_meta.csv
Out:   data_external/power_daily/<station_code>.json (cached)
       data_external/power_daily/power_stations_daily.parquet
"""
from __future__ import annotations

import json
import os
import sys
import time
import urllib.parse
import urllib.request

import pandas as pd

OUT = "data_external/power_daily"
PARS = ["PRECTOTCORR", "GWETROOT", "GWETTOP", "EVLAND", "T2M", "RH2M"]
START, END = "20170101", "20261130"


def fetch(lat: float, lon: float) -> dict:
    q = {
        "parameters": ",".join(PARS),
        "community": "AG",
        "longitude": f"{lon:.3f}",
        "latitude": f"{lat:.3f}",
        "start": START,
        "end": END,
        "format": "JSON",
    }
    url = "https://power.larc.nasa.gov/api/temporal/daily/point?" + urllib.parse.urlencode(q)
    for attempt in range(4):
        try:
            with urllib.request.urlopen(url, timeout=90) as r:
                return json.loads(r.read().decode())
        except Exception as e:  # noqa: BLE001
            print(f"    retry {attempt}: {e}", flush=True)
            time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"POWER failed for {lat},{lon}")


def main():
    os.makedirs(OUT, exist_ok=True)
    stations = pd.read_csv(sys.argv[1] if len(sys.argv) > 1 else "data_external/nwic/tel_station_meta.csv")
    rows = []
    for n, (_, s) in enumerate(stations.iterrows(), 1):
        cache = f"{OUT}/{s.station_code}.json"
        if os.path.exists(cache):
            try:
                js = json.load(open(cache))
            except Exception:  # noqa: BLE001
                js = None
        else:
            js = None
        if js is None:
            js = fetch(s.lat, s.lon)
            json.dump(js, open(cache, "w"))
        p = js["properties"]["parameter"]
        df = pd.DataFrame(p)
        df.index = pd.to_datetime(df.index, format="%Y%m%d")
        df = df.reset_index().rename(columns={"index": "date"})
        df["station_code"] = s.station_code
        rows.append(df)
        if n % 25 == 0:
            print(f"{n}/{len(stations)}", flush=True)
    allf = pd.concat(rows, ignore_index=True)
    allf.to_parquet(f"{OUT}/power_stations_daily.parquet", index=False)
    print("rows", len(allf), "stations", allf.station_code.nunique())


if __name__ == "__main__":
    main()
