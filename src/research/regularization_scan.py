"""Phase 4b — regularization / capacity scan on the validation set.

The ablation showed a large train-test gap (train 0.42, test 0.21). This script
searches capacity and regularization on the VALIDATION wells only, then reports
the chosen configuration on the untouched TEST wells.

Run: python3.13 src/research/regularization_scan.py
"""
from __future__ import annotations

import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

PROJECT = Path(__file__).resolve().parents[2]
OUT = PROJECT / "reports" / "research"

BASE = ["lat", "lon", "ground_elev_m", "moy", "g2", "g3", "g5", "g6",
        "g8", "g9", "greg", "gl90", "gl180"]
PHYS = ["ground_elev_m", "moy", "g2", "g3", "g5", "g6", "g8", "g9",
        "greg", "gl90", "gl180", "gwetroot", "gwettop", "t2m", "rh2m",
        "rain_s3", "gr_rain_3m", "gr_rain_6m", "slope_deg"]
ALL = BASE + ["rain", "gwetroot", "gwettop", "evland", "t2m", "rh2m",
              "rain_s3", "rain_s6", "rain_s12", "gwetroot_r3", "gwetroot_r6",
              "gwettop_r3", "gwettop_r6", "gr_rain", "gr_wet", "gr_dry",
              "gr_max", "gr_intensity", "gr_rain_3m", "gr_rain_6m", "gr_rain_12m",
              "gr_anom", "gr_rain_3m_anom", "slope_deg", "relief_m",
              "aquifer_pas", "aquifer_age", "aquifer_mas", "sin1", "cos1", "sin2", "cos2"]


def nse(o, s):
    o, s = np.asarray(o, float), np.asarray(s, float)
    d = ((o - o.mean()) ** 2).sum()
    return float(1 - ((o - s) ** 2).sum() / d) if d > 1e-12 else float("nan")


def evaluate(feats, d, params, seeds=(0, 1, 2)):
    tr = d[d.split == "train"]; va = d[d.split == "val"]; te = d[d.split == "test"]
    vp, tp = [], []
    for s in seeds:
        m = HistGradientBoostingRegressor(random_state=s, **params)
        m.fit(tr[feats], tr.dh_m)
        vp.append(m.predict(va[feats])); tp.append(m.predict(te[feats]))
    return (nse(va.dh_m, np.mean(vp, 0)), nse(te.dh_m, np.mean(tp, 0)),
            float(np.std([nse(va.dh_m, p) for p in vp])))


def main():
    d = pd.read_parquet(OUT / "features.parquet")
    tr = d.split == "train"
    for c in d.columns:
        if d[c].dtype.kind in "fi" and d[c].isna().any():
            d[c] = d[c].fillna(d.loc[tr, c].median())

    grid = list(itertools.product(
        [3, 4, 5, 6],          # max_depth
        [1.0, 10.0, 50.0],     # l2
        [40, 120],             # min_samples_leaf
        [300, 800],            # max_iter
    ))
    rows = []
    for depth, l2, leaf, it in grid:
        params = dict(max_iter=it, learning_rate=0.03, max_depth=depth,
                      l2_regularization=l2, min_samples_leaf=leaf)
        for name, feats in (("base", BASE), ("phys", PHYS), ("all", ALL)):
            v, t, sd = evaluate(feats, d, params)
            rows.append(dict(feats=name, depth=depth, l2=l2, leaf=leaf,
                             iters=it, val_nse=v, test_nse=t, seed_std=sd))
    r = pd.DataFrame(rows).sort_values("val_nse", ascending=False)
    r.to_csv(OUT / "regularization_scan.csv", index=False)
    print("=== top 12 by VALIDATION NSE ===")
    print(r.head(12).to_string(index=False))
    best = r.iloc[0].to_dict()
    json.dump(best, open(OUT / "regularization_best.json", "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
