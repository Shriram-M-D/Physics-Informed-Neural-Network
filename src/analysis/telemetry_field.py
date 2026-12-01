"""Use the whole NWIC network as a monthly regional field at *every* CGWB well.

The per-station experiments in ``telemetry_transfer.py`` only help the ~24 % of
test wells that have a sensor within 5 km.  This script asks a different
question: does an inverse-distance-weighted field built from all reporting
stations carry regional information that GRACE does not, at every well?

For each CGWB well-month the field is built from the telemetry stations that
report in that month:

    field      IDW (power 2, <= 12 stations, <= 250 km) of the head anomaly
    field_3m   3-month change of that field (reference-free)
    field_km   distance to the nearest contributing station
    field_n    number of contributing stations within 100 km
    field_sd   spread of the contributing anomalies (local disagreement)

Everything is contemporaneous, so this is a simulation experiment, not a
forecast.  Same split, same model, same hyper-parameters as
``telemetry_ungauged.py``; only the feature set changes.

Run: python3.13 src/analysis/telemetry_field.py
Out: reports/telemetry/telemetry_field.json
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
MAX_KM = 250.0
K = 12


def monthly_anomaly() -> pd.DataFrame:
    c = T.clean_monthly3(T.load_cached())
    c["y"] = -c.gw_anom
    g = (c.groupby(["station_code", "month"], as_index=False)
         .agg(y=("y", "mean"), lat=("lat", "first"), lon=("lon", "first")))
    return g


def build_field(cg: pd.DataFrame, tel: pd.DataFrame) -> pd.DataFrame:
    """IDW field per CGWB row from stations reporting in the same month."""
    lat0 = float(cg.lat.mean())
    kx = 111.32 * np.cos(np.radians(lat0))
    ky = 110.57

    tel = tel.assign(x=tel.lon * kx, yk=tel.lat * ky)
    qx = cg.lon.values * kx
    qy = cg.lat.values * ky

    field = np.full(len(cg), np.nan)
    near = np.full(len(cg), np.nan)
    n100 = np.zeros(len(cg))
    spread = np.full(len(cg), np.nan)

    months = cg.month.values
    for m in np.unique(months):
        g = tel[tel.month == m]
        if len(g) < 3:
            continue
        rows = np.where(months == m)[0]
        tree = cKDTree(np.column_stack([g.x.values, g.yk.values]))
        kk = min(K, len(g))
        dist, idx = tree.query(np.column_stack([qx[rows], qy[rows]]), k=kk)
        if kk == 1:
            dist = dist[:, None]
            idx = idx[:, None]
        vals = g.y.values[idx]
        w = 1.0 / np.maximum(dist, 1.0) ** 2
        w[dist > MAX_KM] = 0.0
        wsum = w.sum(1)
        ok = wsum > 0
        field[rows[ok]] = (w[ok] * vals[ok]).sum(1) / wsum[ok]
        near[rows] = dist[:, 0]
        spread[rows[ok]] = vals[ok].std(1)
        # density within 100 km
        cnt = tree.query_ball_point(np.column_stack([qx[rows], qy[rows]]), r=100.0)
        n100[rows] = [len(c) for c in cnt]

    out = cg.assign(field=field, field_km=near, field_n=n100, field_sd=spread)
    # 3-month change of the field, per well
    out = out.sort_values(["station_code", "month"])
    out["field_3m"] = out.groupby("station_code").field.diff(3)
    return out


def fit_eval(train, test, feats, label):
    need = [f for f in feats if not f.startswith("field")]
    tr = train.dropna(subset=need)
    te = test.dropna(subset=need)
    model = HistGradientBoostingRegressor(
        max_iter=400, learning_rate=0.04, max_leaf_nodes=31,
        min_samples_leaf=160, l2_regularization=1.0, random_state=0,
    ).fit(tr[feats], tr.y)
    te = te.assign(pred=model.predict(te[feats]))
    sm = test.groupby("station_code").y.transform("mean")
    te = te.assign(station_mean=sm.loc[te.index])

    def sc(g):
        if len(g) < 20:
            return None
        return {"n": int(len(g)),
                "pooled_nse": float(1 - ((g.y - g.pred) ** 2).sum()
                                    / ((g.y - g.station_mean) ** 2).sum()),
                "rmse": float(np.sqrt(((g.y - g.pred) ** 2).mean()))}

    res = {"all": sc(te),
           "field_available": sc(te[te.field.notna()]),
           "covered_lt5km": sc(te[te.field_km < 5]),
           "uncovered_ge5km": sc(te[te.field_km >= 5]),
           "n_train": int(len(tr))}
    print(label, json.dumps(res))
    return res


def bootstrap_delta(cg: pd.DataFrame, feats_base, feats_full, n_boot=1000, seed=0):
    """Paired station bootstrap of pooled-NSE(+field) - pooled-NSE(base).

    Both variants are trained on all training rows and scored on the same
    2018+ test rows that have a field value; stations are resampled.
    """
    from sklearn.ensemble import HistGradientBoostingRegressor as H

    tr = cg[(cg.split == "train")].dropna(
        subset=[f for f in feats_full if not f.startswith("field")])
    te = cg[(cg.split == "test") & cg.field.notna()].dropna(
        subset=[f for f in feats_full if not f.startswith("field")]).copy()
    te["station_mean"] = (cg.groupby("station_code").y.transform("mean")
                          .loc[te.index].values)

    preds = {}
    for name, feats in [("base", feats_base), ("full", feats_full)]:
        m = H(max_iter=400, learning_rate=0.04, max_leaf_nodes=31,
              min_samples_leaf=160, l2_regularization=1.0, random_state=0)
        m.fit(tr[feats], tr.y)
        preds[name] = m.predict(te[feats])

    y = te.y.values
    sm = te.station_mean.values

    def pooled(p):
        return float(1 - ((y - p) ** 2).sum() / ((y - sm) ** 2).sum())

    by_station = {s: np.where(te.station_code.values == s)[0]
                  for s in te.station_code.unique()}
    rng = np.random.default_rng(seed)
    deltas = []
    for _ in range(n_boot):
        pick = rng.choice(list(by_station), size=len(by_station), replace=True)
        idx = np.concatenate([by_station[s] for s in pick])
        yy, ss = y[idx], sm[idx]
        d = (1 - ((yy - preds["full"][idx]) ** 2).sum() / ((yy - ss) ** 2).sum()) \
            - (1 - ((yy - preds["base"][idx]) ** 2).sum() / ((yy - ss) ** 2).sum())
        deltas.append(d)
    d = np.array(deltas)
    return {
        "n_rows": int(len(te)), "n_stations": int(te.station_code.nunique()),
        "base_pooled": pooled(preds["base"]),
        "full_pooled": pooled(preds["full"]),
        "delta": pooled(preds["full"]) - pooled(preds["base"]),
        "ci95": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))],
        "share_positive": float((d > 0).mean()),
    }


def main():
    os.makedirs(OUT, exist_ok=True)
    dem = U.load_dem()
    sto = pd.read_csv(U.STATIONS)
    cg = U.cgwb_panel(sto)
    cg = U.add_static(cg, dem)
    cg = U.add_grace(cg)
    cg = U.add_power(cg)
    cg = U.calendar(cg)
    cg = cg[cg.month <= pd.Period("2022-04", freq="M")].reset_index(drop=True)

    cg = build_field(cg, monthly_anomaly())
    print("rows", len(cg), "with field", cg.field.notna().sum(),
          "| field_km median", round(cg.field_km.median(), 1))

    tr = cg[cg.split == "train"]
    te = cg[cg.split == "test"]
    base = list(U.FEATS)
    full = base + ["field", "field_km", "field_n", "field_sd", "field_3m"]
    res = {"base": fit_eval(tr, te, base, "base")}
    res["plus_field"] = fit_eval(tr, te, full, "plus_field")
    res["bootstrap_2018plus"] = bootstrap_delta(cg, base, full)
    print("bootstrap:", json.dumps(res["bootstrap_2018plus"]))
    with open(f"{OUT}/telemetry_field.json", "w") as fh:
        json.dump(res, fh, indent=1)


if __name__ == "__main__":
    main()
