"""Aggregate the 8.75M-row daily gauge rainfall to district-day totals.

Keeps the dashboard fast: the browser never sees the 1.4 GB raw files.

Run: python3.13 dashboard/backend/prep_rain.py
Out: dashboard/backend/static/district_daily_rain.parquet
"""
from __future__ import annotations

import glob
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
STATIC = Path(__file__).resolve().parent / "static"

CANON = {
    "Bagalkot": "Bagalkote",
    "Chamrajnagar": "Chamarajanagara",
    "Bangalore": "Bengaluru Urban",
    "Bangalore Rural": "Bengaluru Rural",
    "Bellary": "Ballari",
    "Belgaum": "Belagavi",
    "Gulbarga": "Kalaburagi",
    "Mysore": "Mysuru",
    "Shimoga": "Shivamogga",
    "Chikmagalur": "Chikkamagaluru",
    "Davangere": "Davangere",
}


def main():
    parts = []
    for f in sorted(glob.glob(str(ROOT / "data_external/nwic/ka_rain_*.csv"))):
        for chunk in pd.read_csv(f, usecols=["District", "Monitoring Date", "Rainfall (MM)"],
                                 low_memory=False, chunksize=500_000):
            chunk["date"] = pd.to_datetime(chunk["Monitoring Date"], format="mixed",
                                           dayfirst=True, errors="coerce")
            chunk["val"] = pd.to_numeric(chunk["Rainfall (MM)"], errors="coerce")
            chunk.loc[chunk.val < 0, "val"] = 0.0
            chunk["district"] = chunk["District"].map(lambda x: CANON.get(x, x))
            g = chunk.groupby(["district", "date"], dropna=True).val.sum().reset_index()
            parts.append(g)
        print("done", Path(f).name)
    allr = pd.concat(parts, ignore_index=True)
    allr = allr.groupby(["district", "date"], as_index=False).val.sum()
    allr = allr.rename(columns={"val": "rain_mm"}).sort_values(["district", "date"])
    allr.to_parquet(STATIC / "district_daily_rain.parquet", index=False)
    print("saved", STATIC / "district_daily_rain.parquet", allr.shape)
    print("districts:", allr.district.nunique(), "dates:", allr.date.min(), allr.date.max())


if __name__ == "__main__":
    main()
