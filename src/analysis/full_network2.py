"""Side-by-side: project's 1,542-station panel vs full 2,831-station panel,
same window (2013-01..2024-08), same baseline (2013-01..2019-12), same CV."""
from __future__ import annotations
import json, sys
import numpy as np, pandas as pd
from scipy.spatial import cKDTree
from sklearn.cluster import KMeans

def pooled_nse(y, p):
    y = np.asarray(y, float); p = np.asarray(p, float)
    return float(1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum())
def rmse(y, p):
    return float(np.sqrt(np.mean((np.asarray(y) - np.asarray(p)) ** 2)))
def idw(qx, qy, sx, sy, sv, k=8, p=2.0):
    t = cKDTree(np.column_stack([sx, sy])); kk = min(k, len(sx))
    d, i = t.query(np.column_stack([qx, qy]), k=kk)
    if kk == 1: d, i = d[:, None], i[:, None]
    w = 1.0 / np.maximum(d, 1.0) ** p
    return (w * sv[i]).sum(1) / w.sum(1)

g = pd.read_parquet("data_external/nwic/ka_wells_full.parquet")
g = g[(g.month >= "2013-01") & (g.month <= "2024-08")].copy()

# baseline from 2013-2019 only; require >=6 obs there
b = (g[(g.month <= "2019-12")].groupby("station_id")
       .agg(base=("dtw_mbgl", "mean"), nb=("dtw_mbgl", "size")))
g = g.merge(b, on="station_id", how="left")
g = g[g.nb >= 6].copy()
g["dh_m"] = g.dtw_mbgl - g.base

proj_ids = set(pd.read_csv("backend/data/processed/wells/stations.csv").station_id.astype(str))
print(f"window 2013-01..2024-08: full panel {len(g):,} rows / {g.station_id.nunique():,} stations")
print(f"                          project subset {g[g.station_id.isin(proj_ids)].station_id.nunique():,} stations")

def run(df, nblocks=8, tag=""):
    st = df[["station_id", "lat", "lon"]].drop_duplicates("station_id").reset_index(drop=True)
    xy = np.column_stack([st.lat, st.lon]); xy = (xy - xy.mean(0)) / xy.std(0)
    st["block"] = KMeans(n_clusters=nblocks, n_init=10, random_state=0).fit_predict(xy)
    df = df.merge(st[["station_id", "block"]], on="station_id", how="left")
    pred = np.full(len(df), np.nan)
    for bl in sorted(df.block.unique()):
        te = df[df.block == bl]; tr = df[df.block != bl]
        for m, gg in te.groupby("month"):
            s = tr[tr.month == m]
            if len(s) < 10: continue
            pred[gg.index.values] = idw(gg.lon.values, gg.lat.values,
                                        s.lon.values, s.lat.values, s.dh_m.values)
    ok = ~np.isnan(pred); d = df[ok]
    per = d.groupby("station_id").apply(
        lambda x: pooled_nse(x.dh_m, pred[x.index]) if len(x) >= 8 else np.nan,
        include_groups=False).dropna()
    # coverage cap
    cap = {}
    for r in (5, 10):
        hit = np.zeros(len(df), bool)
        for m, gg in df.groupby("month"):
            if len(gg) < 3: continue
            t = cKDTree(np.column_stack([gg.lon.values, gg.lat.values]))
            dd, _ = t.query(np.column_stack([gg.lon.values, gg.lat.values]), k=2)
            hit[gg.index.values] = dd[:, 1] * 110.0 <= r
        y = df.dh_m.values; p = y.copy(); p[~hit] = y[~hit].mean()
        cap[f"cap_{r}km"] = {"covered": round(float(hit.mean()), 3),
                             "pooled_nse_cap": round(pooled_nse(y, p), 3)}
    out = {"stations": int(df.station_id.nunique()),
           "rows": int(len(df)),
           "blocked_idw_pooled_nse": round(pooled_nse(d.dh_m, pred[ok]), 3),
           "blocked_idw_median_station_nse": round(float(per.median()), 3),
           "blocked_idw_rmse_m": round(rmse(d.dh_m, pred[ok]), 3),
           "coverage_cap": cap}
    print(tag, json.dumps(out, indent=1))
    return out

proj = g[g.station_id.isin(proj_ids)].copy()
full = g.copy()
res = {"project_1542": run(proj, 8, "\n== PROJECT SUBSET =="),
       "full_2831": run(full, 8, "\n== FULL NETWORK ==")}
json.dump(res, open("reports/telemetry/full_network_compare.json", "w"), indent=1)
