"""Can we also do 'dense-grid interpolation' and a 'static potential map'?

Both are legitimate products, but they are *different tasks* from the
ungauged time-series prediction the project scores.  This script measures
what each would actually give on the project's own CGWB data, so the claim
is empirical rather than rhetorical.

Product A — static groundwater-potential map (TriFusion-Karst style)
    target   : per-station mean depth-to-water (dtw_mbgl), time-invariant
    features : lat, lon, DEM elevation, POWER climatology (static means)
    CV       : 5-fold *spatially blocked* (KMeans on coordinates) and, for
               contrast, random 5-fold.  NSE is pooled over stations.

Product B — dense-grid reconstruction (IDW / kriging style)
    target   : monthly dh_m anomaly at each station
    method   : inverse-distance weighting (k=8, power 2) from the other
               stations reporting in the same month
    CV       : leave-one-station-out (optimistic) and spatially blocked
               hold-out (honest "fill a gap at an unobserved site").
               NSE is pooled and median-per-station.

Run: python3.13 src/analysis/spatial_products.py
Out: reports/telemetry/spatial_products.json
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from sklearn.cluster import KMeans
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold, KFold

sys.path.insert(0, "src")
from data import power  # noqa: E402

OUT = "reports/telemetry"
WELLS = "backend/data/processed/wells/wells_monthly.csv"
STATIONS = "backend/data/processed/wells/stations.csv"


def pooled_nse(y, p, base=None):
    y = np.asarray(y, float)
    p = np.asarray(p, float)
    b = np.full_like(y, y.mean()) if base is None else np.asarray(base, float)
    return float(1 - ((y - p) ** 2).sum() / ((y - b) ** 2).sum())


def rmse(y, p):
    return float(np.sqrt(np.mean((np.asarray(y) - np.asarray(p)) ** 2)))


# ---------------------------------------------------------------- static map
def static_map() -> dict:
    st = pd.read_csv(STATIONS)
    w = pd.read_csv(WELLS, usecols=["station_id", "dtw_mbgl"])
    tgt = (w.groupby("station_id").dtw_mbgl.mean()
           .rename("target").reset_index()
           .rename(columns={"station_id": "station_code"}))
    st = st.rename(columns={"station_id": "station_code"}).merge(tgt, on="station_code")
    st = st.dropna(subset=["target", "lat", "lon"]).reset_index(drop=True)

    met = power.monthly_features(
        st[["station_code", "lat", "lon"]].drop_duplicates("station_code"))
    clim = met.groupby("station_code").agg(
        rain=("rain", "mean"), gwetroot=("gwetroot", "mean"),
        gwettop=("gwettop", "mean"), evland=("evland", "mean"),
        t2m=("t2m", "mean"), rh2m=("rh2m", "mean")).reset_index()
    st = st.merge(clim, on="station_code", how="left")

    feats = ["lat", "lon", "ground_elev_m", "rain", "gwetroot", "gwettop",
             "evland", "t2m", "rh2m"]
    st = st.dropna(subset=feats).reset_index(drop=True)
    X, y = st[feats].values, st.target.values

    # spatially blocked folds
    xy = np.column_stack([st.lat, st.lon])
    xy = (xy - xy.mean(0)) / xy.std(0)
    st["block"] = KMeans(n_clusters=8, n_init=10, random_state=0).fit_predict(xy)

    def cv(folds):
        pred = np.full(len(st), np.nan)
        for tr, te in folds:
            m = HistGradientBoostingRegressor(
                max_iter=300, learning_rate=0.05, max_leaf_nodes=31,
                min_samples_leaf=40, l2_regularization=1.0, random_state=0)
            m.fit(X[tr], y[tr])
            pred[te] = m.predict(X[te])
        return {"pooled_nse": pooled_nse(y, pred), "rmse": rmse(y, pred),
                "n_stations": int(len(st))}

    blocked = cv(list(GroupKFold(n_splits=5).split(X, y, groups=st.block.values)))
    random = cv(list(KFold(n_splits=5, shuffle=True, random_state=0).split(X)))

    # spatial-autocorrelation sanity: how much of the target is just location?
    loc_only = HistGradientBoostingRegressor(
        max_iter=300, learning_rate=0.05, max_leaf_nodes=31,
        min_samples_leaf=40, l2_regularization=1.0, random_state=0)
    pred = np.full(len(st), np.nan)
    for tr, te in GroupKFold(n_splits=5).split(X, y, groups=st.block.values):
        loc_only.fit(X[tr][:, :2], y[tr])
        pred[te] = loc_only.predict(X[te][:, :2])
    loc = {"pooled_nse": pooled_nse(y, pred), "rmse": rmse(y, pred)}

    return {"spatially_blocked_5fold": blocked,
            "random_5fold": random,
            "lat_lon_only_blocked": loc,
            "target": "mean dtw_mbgl per station (metres)",
            "features": feats}


# ---------------------------------------------------------- grid reconstruction
def idw_predict(qx, qy, sx, sy, sv, k=8, power_=2.0):
    tree = cKDTree(np.column_stack([sx, sy]))
    kk = min(k, len(sx))
    d, i = tree.query(np.column_stack([qx, qy]), k=kk)
    if kk == 1:
        d, i = d[:, None], i[:, None]
    w = 1.0 / np.maximum(d, 1.0) ** power_
    return (w * sv[i]).sum(1) / w.sum(1)


def grid_reconstruction() -> dict:
    w = pd.read_csv(WELLS, usecols=["station_id", "month", "dh_m", "lat", "lon"])
    w["month"] = pd.PeriodIndex(w.month, freq="M")
    w = w.dropna(subset=["dh_m", "lat", "lon"]).reset_index(drop=True)

    # 8 spatial blocks, fixed across months
    st = w[["station_id", "lat", "lon"]].drop_duplicates("station_id")
    xy = np.column_stack([st.lat, st.lon])
    xy = (xy - xy.mean(0)) / xy.std(0)
    st = st.assign(block=KMeans(n_clusters=8, n_init=10, random_state=0)
                   .fit_predict(xy))
    block = dict(zip(st.station_id, st.block))
    w["block"] = w.station_id.map(block)

    # LOO: predict each station from the other stations in the same month.
    # Query k=9 neighbours (the nearest is the station itself, distance 0),
    # drop that first column, then IDW the remaining 8.
    loo = np.full(len(w), np.nan)
    for m, g in w.groupby("month"):
        if len(g) < 10:
            continue
        coords = np.column_stack([g.lon.values, g.lat.values])
        tree = cKDTree(coords)
        d, i = tree.query(coords, k=min(9, len(g)))
        d, i = d[:, 1:], i[:, 1:]          # drop self
        wgt = 1.0 / np.maximum(d, 1.0) ** 2
        vals = g.dh_m.values[i]
        loo[g.index.values] = (wgt * vals).sum(1) / wgt.sum(1)

    # blocked: hold out a whole block, interpolate from the rest
    blk = np.full(len(w), np.nan)
    for b in sorted(w.block.unique()):
        te = w[w.block == b]
        tr = w[w.block != b]
        for m, g in te.groupby("month"):
            s = tr[tr.month == m]
            if len(s) < 10:
                continue
            blk[g.index.values] = idw_predict(
                g.lon.values, g.lat.values, s.lon.values, s.lat.values,
                s.dh_m.values)

    out = {}
    for name, pred in [("leave_one_station_out", loo),
                       ("spatially_blocked", blk)]:
        ok = ~np.isnan(pred)
        d = w[ok].assign(pred=pred[ok])
        per = d.groupby("station_id").apply(
            lambda g: pooled_nse(g.dh_m, g.pred) if len(g) >= 6 else np.nan,
            include_groups=False).dropna()
        out[name] = {
            "pooled_nse": pooled_nse(d.dh_m, d.pred),
            "rmse_m": rmse(d.dh_m, d.pred),
            "median_station_nse": float(per.median()) if len(per) else None,
            "n_station_months": int(len(d)),
            "n_stations": int(d.station_id.nunique()),
        }
    return out


def main():
    os.makedirs(OUT, exist_ok=True)
    res = {"static_potential_map": static_map(),
           "grid_reconstruction": grid_reconstruction(),
           "note": ("Both products are reconstructions/maps, not ungauged "
                    "time-series prediction; NSE is therefore not comparable "
                    "to the 0.225 ungauged score.")}
    print(json.dumps(res, indent=1))
    with open(f"{OUT}/spatial_products.json", "w") as fh:
        json.dump(res, fh, indent=1)


if __name__ == "__main__":
    main()
