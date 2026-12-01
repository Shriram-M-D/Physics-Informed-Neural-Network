"""Rebuild the CGWB panel from the FULL NWIC quarterly source (2,831 stations).

The project's wells_monthly.csv uses 1,542 of the 2,831 stations that NWIC
publishes for Karnataka, and only 2013-2022.  This script rebuilds the panel
from the raw source (1996-2024) and re-measures:
  1. coverage: how dense is the network really
  2. spatially-blocked IDW reconstruction (the honest "ungauged gap-fill" test)
  3. coverage cap: perfect predictions at wells with a nearby observation

Outputs: data_external/nwic/ka_wells_full.parquet
         reports/telemetry/full_network.json
"""
from __future__ import annotations
import json, os, sys
import numpy as np, pandas as pd
from scipy.spatial import cKDTree
from sklearn.cluster import KMeans

sys.path.insert(0, "src")
BASE = "data_external/nwic"
OUT = "reports/telemetry"

def pooled_nse(y, p):
    y = np.asarray(y, float); p = np.asarray(p, float)
    return float(1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum())

def rmse(y, p):
    return float(np.sqrt(np.mean((np.asarray(y) - np.asarray(p)) ** 2)))

def build_panel() -> pd.DataFrame:
    q = pd.concat([
        pd.read_csv(f"{BASE}/ka_gwl_quarterly_1991_2020.csv", low_memory=False),
        pd.read_csv(f"{BASE}/ka_gwl_quarterly_2021_2025.csv", low_memory=False),
    ], ignore_index=True)
    q["station_id"] = (q["Station"].astype(str).str.strip() + "|" +
                       q["Latitude"].round(5).astype(str) + "|" +
                       q["Longitude"].round(5).astype(str))
    q["dt"] = pd.to_datetime(q["Data Acquisition Time"], format="mixed",
                             dayfirst=True, errors="coerce")
    q = q.dropna(subset=["dt", "Latitude", "Longitude"])
    q["month"] = q.dt.dt.to_period("M").astype(str)
    val = pd.to_numeric(q["Groundwater Level Quarterly Manual (meter)"], errors="coerce")
    q = q.assign(dtw=val)
    q = q[(q.dtw > -5) & (q.dtw < 300)]
    # monthly median per station
    g = (q.groupby(["station_id", "month"])
           .agg(dtw_mbgl=("dtw", "median"), n=("dtw", "size"),
                lat=("Latitude", "first"), lon=("Longitude", "first"),
                district=("District", "first"), basin=("Basin", "first"))
           .reset_index())
    # baseline = mean of 2013-01..2019-12 where available, else station mean
    base = (g[(g.month >= "2013-01") & (g.month <= "2019-12")]
            .groupby("station_id").dtw_mbgl.mean().rename("baseline"))
    g = g.merge(base, on="station_id", how="left")
    g["baseline"] = g.baseline.fillna(g.groupby("station_id").dtw_mbgl.transform("mean"))
    g["dh_m"] = g.dtw_mbgl - g.baseline
    return g

def idw(qx, qy, sx, sy, sv, k=8, p=2.0):
    t = cKDTree(np.column_stack([sx, sy])); kk = min(k, len(sx))
    d, i = t.query(np.column_stack([qx, qy]), k=kk)
    if kk == 1: d, i = d[:, None], i[:, None]
    w = 1.0 / np.maximum(d, 1.0) ** p
    return (w * sv[i]).sum(1) / w.sum(1)

def main():
    g = build_panel()
    g.to_parquet(f"{BASE}/ka_wells_full.parquet", index=False)
    print(f"panel: {len(g):,} station-months, {g.station_id.nunique():,} stations, "
          f"{g.month.min()}..{g.month.max()}")

    # ---------- spatial blocks ----------
    st = g[["station_id", "lat", "lon"]].drop_duplicates("station_id").reset_index(drop=True)
    xy = np.column_stack([st.lat, st.lon]); xy = (xy - xy.mean(0)) / xy.std(0)
    st["block"] = KMeans(n_clusters=10, n_init=10, random_state=0).fit_predict(xy)
    g = g.merge(st[["station_id", "block"]], on="station_id", how="left")

    # ---------- spatially blocked IDW ----------
    pred = np.full(len(g), np.nan)
    for b in sorted(g.block.unique()):
        te = g[g.block == b]; tr = g[g.block != b]
        for m, gg in te.groupby("month"):
            s = tr[tr.month == m]
            if len(s) < 10: continue
            pred[gg.index.values] = idw(gg.lon.values, gg.lat.values,
                                        s.lon.values, s.lat.values, s.dh_m.values)
    ok = ~np.isnan(pred); d = g[ok]
    per = d.groupby("station_id").apply(
        lambda x: pooled_nse(x.dh_m, pred[x.index]) if len(x) >= 8 else np.nan,
        include_groups=False).dropna()
    blocked = {"pooled_nse": pooled_nse(d.dh_m, pred[ok]),
               "rmse_m": rmse(d.dh_m, pred[ok]),
               "median_station_nse": float(per.median()) if len(per) else None,
               "n_station_months": int(ok.sum()), "n_stations": int(d.station_id.nunique())}

    # ---------- coverage cap: perfect prediction where a neighbour exists ----------
    # For each station-month, distance to nearest *other* station reporting that month.
    cap = {}
    for r in (2, 5, 10, 25):
        hit = np.zeros(len(g), bool)
        for m, gg in g.groupby("month"):
            if len(gg) < 3: continue
            t = cKDTree(np.column_stack([gg.lon.values, gg.lat.values]))
            dd, ii = t.query(np.column_stack([gg.lon.values, gg.lat.values]), k=2)
            hit[gg.index.values] = dd[:, 1] * 110.0 <= r
        y = g.dh_m.values; p = y.copy(); p[~hit] = y[~hit].mean()
        cap[f"perfect_within_{r}km"] = {
            "covered_frac": float(hit.mean()),
            "pooled_nse_cap": pooled_nse(y, p)}

    # ---------- density ----------
    lat0 = st.lat.mean()
    x = st.lon.values * 111.32 * np.cos(np.radians(lat0)); y2 = st.lat.values * 110.57
    t = cKDTree(np.column_stack([x, y2])); dd, _ = t.query(np.column_stack([x, y2]), k=2)
    density = {"n_stations": int(len(st)),
               "nn_median_km": float(np.median(dd[:, 1])),
               "nn_p90_km": float(np.percentile(dd[:, 1], 90))}

    res = {"panel": {"n_station_months": int(len(g)),
                     "n_stations": int(g.station_id.nunique()),
                     "first": g.month.min(), "last": g.month.max()},
           "density": density,
           "spatially_blocked_idw": blocked,
           "coverage_cap": cap}
    os.makedirs(OUT, exist_ok=True)
    json.dump(res, open(f"{OUT}/full_network.json", "w"), indent=1)
    print(json.dumps(res, indent=1))

if __name__ == "__main__":
    main()
