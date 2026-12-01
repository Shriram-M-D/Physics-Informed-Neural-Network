"""Precompute compact geodata for the dashboard.

- reproject the aquifer shapefile to WGS84 and simplify -> static/aquifer.geojson
- copy the Karnataka boundary -> static/karnataka.geojson
- compute district centroids from stations -> static/districts.json

Run: python3.13 dashboard/backend/prep_geo.py
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import geopandas as gpd
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
STATIC = Path(__file__).resolve().parent / "static"
STATIC.mkdir(parents=True, exist_ok=True)


def main():
    # boundary
    src = ROOT / "backend/data/raw/boundaries/karnataka.geojson"
    shutil.copy(src, STATIC / "karnataka.geojson")
    b = json.load(open(src))
    print("boundary features:", len(b["features"]))

    # aquifer -> wgs84, simplify, drop unclassified
    shp = list((ROOT / "data_external/nwic/aquifer_shp").glob("*.shp"))[0]
    aq = gpd.read_file(shp).to_crs(4326)
    aq = aq[aq.pas_name != "Unclassified"].copy()
    aq["geometry"] = aq.geometry.simplify(0.01)
    cols = ["pas_name", "mas_name", "age", "area_sqkm", "geometry"]
    aq[cols].to_file(STATIC / "aquifer.geojson", driver="GeoJSON")
    print("aquifer polygons:", len(aq), "->", STATIC / "aquifer.geojson")

    # district centroids from stations
    st = pd.read_csv(ROOT / "backend/data/processed/wells/stations.csv")
    dc = (st.groupby("district")
            .agg(lat=("lat", "mean"), lon=("lon", "mean"),
                 n=("station_id", "size"))
            .reset_index())
    dc.to_json(STATIC / "districts.json", orient="records")
    print("districts:", len(dc))


if __name__ == "__main__":
    main()
