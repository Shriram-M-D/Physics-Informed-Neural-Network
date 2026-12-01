"""Realistic deployment test: feed the nearest NWIC telemetry anomaly to a CGWB model.

Unlike ``telemetry_ungauged.py`` (which pools telemetry station-months as extra
training rows), this keeps the CGWB label set unchanged and adds three features
to every well-month:

    tel_y   anomaly (m, head sign) of the nearest telemetry station that reports
            in that month, within 25 km
    tel_km  distance to that station
    tel_n   number of other reporting stations within 10 km (network density)

This is the honest "what if the project ingests NWIC telemetry" experiment: the
label set, the split and the model are fixed, and only the feature set changes.

Run: python3.13 src/analysis/telemetry_transfer.py
Out: reports/telemetry/telemetry_transfer.json
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from sklearn.ensemble import HistGradientBoostingRegressor

sys.path.insert(0, "src")
from analysis import telemetry_ungauged as U  # noqa: E402
from data import telemetry as T  # noqa: E402

OUT = "reports/telemetry"
MAX_KM = 25.0


def hav_km(lat1, lon1, lat2, lon2):
    R = 6371.0
    p1, p2 = np.radians(lat1), np.radians(lat2)
    a = (np.sin((p2 - p1) / 2) ** 2
         + np.cos(p1) * np.cos(p2) * np.sin(np.radians(lon2 - lon1) / 2) ** 2)
    return 2 * R * np.arcsin(np.sqrt(a))


def telemetry_monthly() -> pd.DataFrame:
    c = T.clean_monthly3(T.load_cached())
    c["y"] = -c.gw_anom
    return (c.groupby(["station_code", "month"], as_index=False)
            .agg(y=("y", "mean"), lat=("lat", "first"), lon=("lon", "first")))


def attach_nearest(df: pd.DataFrame, tel: pd.DataFrame) -> pd.DataFrame:
    """For each row, the anomaly of the nearest telemetry station in that month."""
    sta = tel.groupby("station_code")[["lat", "lon"]].first()
    # KD-tree in a local equirectangular frame (km), good enough at 25 km
    lat0 = float(df.lat.mean())
    kx = 111.32 * np.cos(np.radians(lat0))
    xy = np.column_stack([sta.lon.values * kx, sta.lat.values * 110.57])
    tree = cKDTree(xy)
    codes = sta.index.to_numpy()
    code_pos = {c: i for i, c in enumerate(codes)}

    by_month = {m: g for m, g in tel.groupby("month")}

    tel_y = np.full(len(df), np.nan)
    tel_km = np.full(len(df), np.nan)
    tel_n = np.zeros(len(df))
    qxy = np.column_stack([df.lon.values * kx, df.lat.values * 110.57])
    dist, idx = tree.query(qxy, k=min(12, len(codes)))
    months = df.month.values

    for month, g in df.groupby("month").groups.items():
        sub = by_month.get(month)
        if sub is None:
            continue
        have = {code_pos[c]: y for c, y in zip(sub.station_code, sub.y)}
        rows = np.asarray(g)
        for r in rows:
            for k in range(dist.shape[1]):
                if dist[r, k] > MAX_KM:
                    break
                j = idx[r, k]
                if j in have:
                    tel_y[r] = have[j]
                    tel_km[r] = dist[r, k]
                    break
        # network density within 10 km: count reporting stations
        near = tree.query_ball_point(qxy[rows], r=10.0)
        tel_n[rows] = [sum(1 for j in lst if j in have) for lst in near]

    df = df.assign(tel_y=tel_y, tel_km=tel_km, tel_n=tel_n)
    return df


def fit_eval(train, test, feats, label):
    need = [f for f in feats if not f.startswith("tel_")]
    tr = train.dropna(subset=need)
    te = test.dropna(subset=need)
    model = HistGradientBoostingRegressor(
        max_iter=400, learning_rate=0.04, max_leaf_nodes=31,
        min_samples_leaf=160, l2_regularization=1.0, random_state=0,
    )
    model.fit(tr[feats], tr.y)
    te = te.assign(pred=model.predict(te[feats]))

    def score(g):
        if len(g) < 20:
            return None
        return {
            "n": int(len(g)),
            "stations": int(g.station_code.nunique()),
            "pooled_nse": float(1 - ((g.y - g.pred) ** 2).sum()
                                / ((g.y - g.groupby("station_code").y.transform("mean")) ** 2).sum()),
            "rmse": float(np.sqrt(((g.y - g.pred) ** 2).mean())),
        }

    out = {
        "all": score(te),
        "covered_lt5km": score(te[te.tel_km < 5]),
        "uncovered_ge5km": score(te[~te.tel_km.isna() & (te.tel_km >= 5)]),
        "no_telemetry": score(te[te.tel_km.isna()]),
        "n_train": int(len(tr)),
    }
    print(label, json.dumps(out))
    return out


def main():
    os.makedirs(OUT, exist_ok=True)
    dem = U.load_dem()
    sto = pd.read_csv(U.STATIONS)
    cg = U.cgwb_panel(sto)
    cg = U.add_static(cg, dem)
    cg = U.add_grace(cg)
    cg = U.add_power(cg)
    cg = U.calendar(cg)
    cg = cg[cg.month <= pd.Period("2022-04", freq="M")]

    tel = telemetry_monthly()
    cg = cg.reset_index(drop=True)
    cg = attach_nearest(cg, tel)
    cg["tel_y_km"] = cg.tel_y / (1.0 + cg.tel_km)
    print("rows", len(cg), "with tel_y", cg.tel_y.notna().sum(),
          "| <5 km", (cg.tel_km < 5).sum())

    tr = cg[cg.split == "train"]
    te = cg[cg.split == "test"]
    base = [f for f in U.FEATS]
    res = {}
    res["base"] = fit_eval(tr, te, base, "base")
    res["plus_telemetry"] = fit_eval(
        tr, te, base + ["tel_y", "tel_km", "tel_n"],
        "plus_telemetry")
    res["plus_telemetry_interaction"] = fit_eval(
        tr, te, base + ["tel_y", "tel_km", "tel_n", "tel_y_km"],
        "plus_telemetry_interaction")

    with open(f"{OUT}/telemetry_transfer.json", "w") as fh:
        json.dump(res, fh, indent=1)


if __name__ == "__main__":
    main()
