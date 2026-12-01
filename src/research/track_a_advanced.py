"""Track A — can the shared-response ceiling (~0.226) be beaten legitimately?

Variance decomposition showed the baseline IS the shared linear response.  The only
legitimate lever is a *station-agnostic* nonlinear response (a model that cannot
memorise station identity) or a better-conditioned response estimator.

Variants (all evaluated on the official 251-well test split, 5 seeds):
  A1 lgbm_base        LightGBM on the 13 baseline features (with lat/lon)
  A2 lgbm_agnostic    LightGBM on forcing + harmonics ONLY (no lat/lon/elev)
  A3 lgbm_agnostic_cl LightGBM on forcing + harmonics + per-station climate regime
  A4 cat_base         CatBoost on the 13 baseline features
  A5 cat_agnostic     CatBoost on forcing + harmonics + climate regime
  A6 shared_ridge     explicit shared ridge on forcing + harmonics (reference)
  A7 blend            A1 + A2 average

Run: python3.13 src/research/track_a_advanced.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

PROJECT = Path(__file__).resolve().parents[2]
OUT = PROJECT / "reports" / "research"

BASE = ["lat", "lon", "ground_elev_m", "moy", "g2", "g3", "g5", "g6",
        "g8", "g9", "greg", "gl90", "gl180"]
FORCING = ["g2", "g3", "g5", "g6", "g8", "g9", "greg", "gl90", "gl180",
           "gwetroot", "gwettop", "t2m", "rh2m", "rain_s3", "gr_rain_3m",
           "gr_rain_6m", "gr_anom"]
HARM = ["sin1", "cos1", "sin2", "cos2"]
CLIM = ["clim_gwetroot", "clim_gwettop", "clim_t2m", "clim_rh2m",
        "clim_gr_rain_3m", "clim_aridity"]


def nse(o, s):
    o, s = np.asarray(o, float), np.asarray(s, float)
    d = ((o - o.mean()) ** 2).sum()
    return float(1 - ((o - s) ** 2).sum() / d) if d > 1e-12 else float("nan")


def per_well_median(df):
    v = [nse(g.dh_m.values, g.pred.values) for _, g in df.groupby("station_id")
         if len(g) >= 3 and g.dh_m.var() > 0]
    return float(np.nanmedian(v)) if v else float("nan")


def add_climate(d):
    g = d.groupby("station_id")
    clim = g[["gwetroot", "gwettop", "t2m", "rh2m", "gr_rain_3m"]].mean().add_prefix("clim_").reset_index()
    clim["clim_aridity"] = clim["clim_t2m"] / clim["clim_gwetroot"].clip(lower=1e-3)
    return d.merge(clim, on="station_id", how="left")


def eval_lgbm(d, feats, tag, seeds=(0, 1, 2, 3, 4), **kw):
    import lightgbm as lgb
    tr = d[d.split == "train"]; te = d[d.split == "test"].copy()
    params = dict(objective="regression", metric="l2", learning_rate=0.02,
                  num_leaves=31, min_child_samples=60, subsample=0.8,
                  colsample_bytree=0.8, reg_lambda=10.0, n_estimators=1500,
                  verbose=-1, n_jobs=10)
    params.update(kw)
    preds = []
    for s in seeds:
        m = lgb.LGBMRegressor(random_state=s, **params)
        m.fit(tr[feats], tr.dh_m)
        preds.append(m.predict(te[feats]))
    te["pred"] = np.mean(preds, 0)
    res = {"pooled_nse": round(nse(te.dh_m, te.pred), 4),
           "per_well_median_nse": round(per_well_median(te), 4),
           "rmse": round(float(np.sqrt(np.mean((te.dh_m - te.pred) ** 2))), 4),
           "seed_std": round(float(np.std([nse(te.dh_m, p) for p in preds])), 4)}
    print(f"{tag:24s} {json.dumps(res)}", flush=True)
    return res, te[["station_id", "month", "dh_m", "pred"]].copy()


def eval_cat(d, feats, tag, seeds=(0, 1, 2)):
    from catboost import CatBoostRegressor
    tr = d[d.split == "train"]; te = d[d.split == "test"].copy()
    preds = []
    for s in seeds:
        m = CatBoostRegressor(iterations=1500, learning_rate=0.02, depth=6,
                              l2_leaf_reg=10.0, random_seed=s, verbose=False,
                              thread_count=10, loss_function="RMSE")
        m.fit(tr[feats], tr.dh_m)
        preds.append(m.predict(te[feats]))
    te["pred"] = np.mean(preds, 0)
    res = {"pooled_nse": round(nse(te.dh_m, te.pred), 4),
           "per_well_median_nse": round(per_well_median(te), 4),
           "rmse": round(float(np.sqrt(np.mean((te.dh_m - te.pred) ** 2))), 4),
           "seed_std": round(float(np.std([nse(te.dh_m, p) for p in preds])), 4)}
    print(f"{tag:24s} {json.dumps(res)}", flush=True)
    return res, te[["station_id", "month", "dh_m", "pred"]].copy()


def main():
    d = pd.read_parquet(OUT / "features.parquet")
    tr = d.split == "train"
    for c in d.columns:
        if d[c].dtype.kind in "fi" and d[c].isna().any():
            d[c] = d[c].fillna(d.loc[tr, c].median())
    d = add_climate(d)

    results = {}
    agn = FORCING + HARM
    agn_cl = FORCING + HARM + CLIM

    results["A1_lgbm_base"], p1 = eval_lgbm(d, BASE, "A1 lgbm base")
    results["A2_lgbm_agnostic"], p2 = eval_lgbm(d, agn, "A2 lgbm agnostic")
    results["A3_lgbm_agnostic_climate"], p3 = eval_lgbm(d, agn_cl, "A3 lgbm agn+climate")
    results["A4_cat_base"], p4 = eval_cat(d, BASE, "A4 cat base")
    results["A5_cat_agnostic"], p5 = eval_cat(d, agn_cl, "A5 cat agn+climate")

    # explicit shared ridge
    r = Ridge(alpha=10.0).fit(d[d.split == "train"][agn], d[d.split == "train"].dh_m)
    te = d[d.split == "test"].copy()
    te["pred"] = r.predict(te[agn])
    results["A6_shared_ridge"] = {
        "pooled_nse": round(nse(te.dh_m, te.pred), 4),
        "per_well_median_nse": round(per_well_median(te), 4),
        "rmse": round(float(np.sqrt(np.mean((te.dh_m - te.pred) ** 2))), 4)}
    print(f"{'A6 shared ridge':24s} {json.dumps(results['A6_shared_ridge'])}", flush=True)

    # blend A1 + A2
    b = p1.copy()
    b["pred"] = 0.5 * p1.pred.values + 0.5 * p2.pred.values
    results["A7_blend_a1_a2"] = {
        "pooled_nse": round(nse(b.dh_m, b.pred), 4),
        "per_well_median_nse": round(per_well_median(b), 4),
        "rmse": round(float(np.sqrt(np.mean((b.dh_m - b.pred) ** 2))), 4)}
    print(f"{'A7 blend a1+a2':24s} {json.dumps(results['A7_blend_a1_a2'])}", flush=True)

    json.dump(results, open(OUT / "track_a_advanced.json", "w"), indent=1)
    # save best predictions for the dashboard
    p1.to_csv(OUT / "pred_lgbm_base_test.csv", index=False)
    print(f"\nsaved {OUT/'track_a_advanced.json'}")


if __name__ == "__main__":
    main()
