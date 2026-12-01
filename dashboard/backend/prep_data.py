"""Precompute station -> aquifer name mapping (the feature frame stores integer codes).

Run: python3.13 dashboard/backend/prep_data.py
Out: dashboard/backend/static/station_aquifer.csv
"""
from __future__ import annotations

import geopandas as gpd
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
STATIC = Path(__file__).resolve().parent / "static"


def main():
    st = pd.read_csv(ROOT / "backend/data/processed/wells/stations.csv")
    shp = list((ROOT / "data_external/nwic/aquifer_shp").glob("*.shp"))[0]
    aq = gpd.read_file(shp).to_crs(4326)
    aq = aq[aq.pas_name != "Unclassified"]
    pts = gpd.GeoDataFrame(st[["station_id"]].copy(),
                           geometry=gpd.points_from_xy(st.lon, st.lat), crs=4326)
    j = gpd.sjoin(pts, aq[["pas_name", "mas_name", "age", "geometry"]],
                  how="left", predicate="within")
    j = j[~j.index.duplicated()]
    out = st[["station_id"]].merge(
        j[["station_id", "pas_name", "mas_name", "age"]], on="station_id", how="left")
    out = out.rename(columns={"pas_name": "aquifer_pas_name",
                              "mas_name": "aquifer_mas_name",
                              "age": "aquifer_age_name"})
    out["aquifer_pas_name"] = out["aquifer_pas_name"].fillna("Unclassified")
    out["aquifer_age_name"] = out["aquifer_age_name"].fillna("Unclassified")
    out["aquifer_mas_name"] = out["aquifer_mas_name"].fillna("Unclassified")
    out.to_csv(STATIC / "station_aquifer.csv", index=False)
    print("saved", STATIC / "station_aquifer.csv", out.shape)
    print(out.aquifer_pas_name.value_counts().head(10).to_string())


if __name__ == "__main__":
    main()
