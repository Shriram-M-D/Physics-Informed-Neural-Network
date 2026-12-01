"""Phase 1 — exact reproduction of the 0.225 ungauged baseline.

Baseline = sklearn HistGradientBoostingRegressor on
  lat, lon, ground_elev_m, month-of-year, 6 GRACE mascon lags (g2,g3,g5,g6,g8,g9),
  greg (mascon mean), gl90, gl180
5 seeds, each fitted on a random 90 % of TRAIN stations, seed-mean predictions.

Official test set: 251 spatially held-out wells, 6,351 rows, target dh_m.
Expected pooled NSE ~ 0.225.

Run: python3.13 src/research/baseline_repro.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT / "src"))
from data.loader import GroundwaterDataset  # noqa: E402

OUT = PROJECT / "reports" / "research"
OUT.mkdir(parents=True, exist_ok=True)
N_SEEDS = 5


def nse(o, s):
    o, s = np.asarray(o, float), np.asarray(s, float)
    d = ((o - o.mean()) ** 2).sum()
    return float(1 - ((o - s) ** 2).sum() / d) if d > 1e-12 else float("nan")


def per_well_median(df, pred_col="pred"):
    vals = []
    for _, g in df.groupby("station_id"):
        if len(g) >= 3 and g.dh_m.var() > 0:
            vals.append(nse(g.dh_m.values, g[pred_col].values))
    return float(np.nanmedian(vals)) if vals else float("nan")


def grace_features(ds, w):
    gu, gt = ds.get_grace_tensor("cpu")
    gu, gt = gu.numpy(), gt.numpy()
    d = w.copy()
    d["moy"] = d.month.str[5:].astype(int)
    d["tn"] = d.month.apply(
        lambda m: (pd.Timestamp(m + "-01") - pd.Timestamp("2013-01-01")).days) / ds.t_max
    cols = []
    for k, c in enumerate([2, 3, 5, 6, 8, 9]):
        d[f"g{c}"] = np.interp(d.tn, gt, gu[:, k])
        cols.append(f"g{c}")
    d["greg"] = d[cols].mean(1)
    d["gl90"] = np.interp(d.tn - 90 / ds.t_max, gt, gu.mean(1))
    d["gl180"] = np.interp(d.tn - 180 / ds.t_max, gt, gu.mean(1))
    return d


TREE_FEATS = ["lat", "lon", "ground_elev_m", "moy", "g2", "g3", "g5", "g6",
              "g8", "g9", "greg", "gl90", "gl180"]


def main():
    ds = GroundwaterDataset(device="cpu")
    w = pd.read_csv(PROJECT / "backend/data/processed/wells/wells_monthly.csv")
    d = grace_features(ds, w)
    tr = d[d.split == "train"]
    te = d[d.split == "test"].copy()
    stations = tr.station_id.unique()

    preds = []
    for s in range(N_SEEDS):
        rng = np.random.default_rng(100 + s)
        keep = set(rng.choice(stations, size=int(0.9 * len(stations)), replace=False))
        sub = tr[tr.station_id.isin(keep)]
        m = HistGradientBoostingRegressor(
            max_iter=400, learning_rate=0.03, max_depth=6,
            l2_regularization=5.0, min_samples_leaf=60, random_state=s)
        m.fit(sub[TREE_FEATS], sub.dh_m)
        preds.append(m.predict(te[TREE_FEATS]))
        print(f"  seed {s}: test pooled NSE {nse(te.dh_m, preds[-1]):.4f}")

    te["pred"] = np.mean(preds, axis=0)
    res = {
        "model": "trees (HistGBDT) 5-seed ensemble — reproduction",
        "n_test_rows": int(len(te)),
        "n_test_wells": int(te.station_id.nunique()),
        "pooled_nse": round(nse(te.dh_m, te.pred), 4),
        "per_well_median_nse": round(per_well_median(te), 4),
        "rmse": round(float(np.sqrt(np.mean((te.dh_m - te.pred) ** 2))), 4),
        "seed_pooled_nse": [round(nse(te.dh_m, p), 4) for p in preds],
        "target_reference": 0.225,
    }
    print(json.dumps(res, indent=1))
    json.dump(res, open(OUT / "baseline_repro.json", "w"), indent=1)
    te[["station_id", "month", "dh_m", "pred"]].to_csv(OUT / "baseline_repro_test.csv", index=False)


if __name__ == "__main__":
    main()
