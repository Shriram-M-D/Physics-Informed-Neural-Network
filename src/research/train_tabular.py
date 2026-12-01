"""Phase 4 — feature-group ablation on the official 251-well ungauged test set.

Same split, same target (dh_m), same 5-seed protocol as the 0.225 baseline.
Each feature group is added cumulatively so the marginal value is visible.

Run: python3.13 src/research/train_tabular.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

PROJECT = Path(__file__).resolve().parents[2]
OUT = PROJECT / "reports" / "research"
OUT.mkdir(parents=True, exist_ok=True)
N_SEEDS = 5

BASE = ["lat", "lon", "ground_elev_m", "moy", "g2", "g3", "g5", "g6",
        "g8", "g9", "greg", "gl90", "gl180"]
POWER = ["rain", "gwetroot", "gwettop", "evland", "t2m", "rh2m",
         "rain_s3", "rain_s6", "rain_s12",
         "gwetroot_r3", "gwetroot_r6", "gwettop_r3", "gwettop_r6"]
GAUGE = ["gr_rain", "gr_wet", "gr_dry", "gr_max", "gr_intensity",
         "gr_rain_3m", "gr_rain_6m", "gr_rain_12m", "gr_anom", "gr_rain_3m_anom"]
STATIC = ["slope_deg", "relief_m", "aquifer_pas", "aquifer_age", "aquifer_mas"]
HARM = ["sin1", "cos1", "sin2", "cos2"]


def nse(o, s):
    o, s = np.asarray(o, float), np.asarray(s, float)
    d = ((o - o.mean()) ** 2).sum()
    return float(1 - ((o - s) ** 2).sum() / d) if d > 1e-12 else float("nan")


def per_well_median(df):
    v = [nse(g.dh_m.values, g.pred.values) for _, g in df.groupby("station_id")
         if len(g) >= 3 and g.dh_m.var() > 0]
    return float(np.nanmedian(v)) if v else float("nan")


def run(feats, d, tag):
    tr = d[d.split == "train"]; va = d[d.split == "val"]; te = d[d.split == "test"].copy()
    stations = tr.station_id.unique()
    preds = []
    for s in range(N_SEEDS):
        rng = np.random.default_rng(100 + s)
        keep = set(rng.choice(stations, size=int(0.9 * len(stations)), replace=False))
        sub = tr[tr.station_id.isin(keep)]
        m = HistGradientBoostingRegressor(
            max_iter=600, learning_rate=0.03, max_depth=7,
            l2_regularization=5.0, min_samples_leaf=40, random_state=s)
        m.fit(sub[feats], sub.dh_m)
        preds.append(m.predict(te[feats]))
    te["pred"] = np.mean(preds, axis=0)
    res = {
        "pooled_nse": round(nse(te.dh_m, te.pred), 4),
        "per_well_median_nse": round(per_well_median(te), 4),
        "rmse": round(float(np.sqrt(np.mean((te.dh_m - te.pred) ** 2))), 4),
        "seed_std": round(float(np.std([nse(te.dh_m, p) for p in preds])), 4),
        "n_feats": len(feats),
    }
    print(f"{tag:34s} {json.dumps(res)}", flush=True)
    return res


def main():
    d = pd.read_parquet(OUT / "features.parquet")
    # median-impute static/rain (fit on train only)
    tr = d.split == "train"
    for c in d.columns:
        if d[c].dtype.kind in "fi" and d[c].isna().any():
            d[c] = d[c].fillna(d.loc[tr, c].median())
    results = {}
    results["baseline_13"] = run(BASE, d, "baseline (GRACE only)")
    results["base+power"] = run(BASE + POWER, d, "+ POWER met")
    results["base+gauge"] = run(BASE + GAUGE, d, "+ gauge rainfall")
    results["base+static"] = run(BASE + STATIC, d, "+ static (aquifer/terrain)")
    results["base+harm"] = run(BASE + HARM, d, "+ harmonics")
    results["all"] = run(BASE + POWER + GAUGE + STATIC + HARM, d, "ALL")
    json.dump(results, open(OUT / "ablation_features.json", "w"), indent=1)


if __name__ == "__main__":
    main()
