"""Track A — spatial kriging of response coefficients + multi-model ensemble.

1. beta-kriging: fit a per-train-station ridge  dh_s ~ forcing ; then predict a test
   station's beta by inverse-distance kriging of the k nearest TRAIN stations' betas.
   (A smooth spatial response model, distinct from regression-on-static which failed.)

2. Ensemble: HistGBDT-base + CatBoost-base + in-region-20km neighbour model,
   weights fitted on VALIDATION only, applied to TEST.

Run: python3.13 src/research/track_a_kriging_ensemble.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from sklearn.linear_model import Ridge

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT / "src" / "research"))
OUT = PROJECT / "reports" / "research"

from track_b_semigauged import add_neighbour_features, impute_nb, NB  # noqa: E402

BASE = ["lat", "lon", "ground_elev_m", "moy", "g2", "g3", "g5", "g6",
        "g8", "g9", "greg", "gl90", "gl180"]
FORCING = ["g2", "g3", "g5", "g6", "g8", "g9", "greg", "gl90", "gl180",
           "gwetroot", "gwettop", "t2m", "rh2m", "rain_s3", "gr_rain_3m",
           "gr_rain_6m", "gr_anom"]
HARM = ["sin1", "cos1", "sin2", "cos2"]


def nse(o, s):
    o, s = np.asarray(o, float), np.asarray(s, float)
    d = ((o - o.mean()) ** 2).sum()
    return float(1 - ((o - s) ** 2).sum() / d) if d > 1e-12 else float("nan")


def per_well_median(df):
    v = [nse(g.dh_m.values, g.pred.values) for _, g in df.groupby("station_id")
         if len(g) >= 3 and g.dh_m.var() > 0]
    return float(np.nanmedian(v)) if v else float("nan")


def beta_kriging(d, k=8, alpha=30.0, min_obs=15):
    tr = d[d.split == "train"]; te = d[d.split == "test"].copy()
    forcing = FORCING + HARM
    mu = tr[forcing].mean(); sd = tr[forcing].std().replace(0, 1)

    def F(frame):
        return ((frame[forcing] - mu) / sd).values

    Ftr, Fte = F(tr), F(te)
    lat0 = d.lat.mean()

    def pr(lon, lat):
        return lon * 111.32 * np.cos(np.radians(lat0)), lat * 110.57

    # per-station betas + positions
    rows = []
    for sid, g in tr.groupby("station_id"):
        if len(g) < min_obs or g.dh_m.var() <= 1e-9:
            continue
        idx = tr.index.get_indexer(g.index)
        r = Ridge(alpha=alpha).fit(Ftr[idx], g.dh_m.values)
        rows.append({"station_id": sid, "lat": g.lat.iloc[0], "lon": g.lon.iloc[0],
                     **{f"b{i}": v for i, v in enumerate(r.coef_)}})
    B = pd.DataFrame(rows)
    bx, by = pr(B.lon.values, B.lat.values)
    tree = cKDTree(np.column_stack([bx, by]))

    # per test station: krige beta from k nearest train stations
    st = te[["station_id", "lat", "lon"]].drop_duplicates("station_id").reset_index(drop=True)
    qx, qy = pr(st.lon.values, st.lat.values)
    kk = min(k, len(B))
    dist, idx = tree.query(np.column_stack([qx, qy]), k=kk)
    w = 1.0 / np.maximum(dist, 1.0) ** 2
    w = w / w.sum(1, keepdims=True)
    Bmat = B[[c for c in B.columns if c.startswith("b")]].values  # (n_train, kdim)
    beta_hat = np.einsum("nk,nkd->nd", w, Bmat[idx])  # (n_test_st, kdim)
    beta_map = pd.DataFrame(beta_hat, index=st.station_id.values,
                            columns=[f"b{i}" for i in range(beta_hat.shape[1])])
    b = beta_map.reindex(te.station_id.values).values
    te["pred"] = (b * Fte).sum(1)
    res = {"pooled_nse": round(nse(te.dh_m, te.pred), 4),
           "per_well_median_nse": round(per_well_median(te), 4),
           "rmse": round(float(np.sqrt(np.mean((te.dh_m - te.pred) ** 2))), 4)}
    return res, te[["station_id", "month", "dh_m", "pred"]].copy()


def main():
    d = pd.read_parquet(OUT / "features.parquet")
    tr = d.split == "train"
    for c in d.columns:
        if d[c].dtype.kind in "fi" and d[c].isna().any():
            d[c] = d[c].fillna(d.loc[tr, c].median())

    results = {}
    best_preds = {}
    for k in (3, 8, 20):
        r, p = beta_kriging(d, k=k)
        results[f"beta_kriging_k{k}"] = r
        print(f"beta_kriging k={k:2d}   {json.dumps(r)}", flush=True)

    # ---- ensemble: HistGBDT-base, CatBoost-base, in-region-20km ----
    from sklearn.ensemble import HistGradientBoostingRegressor
    from catboost import CatBoostRegressor

    def fit_members(frame_train, frame_eval, feats, tag):
        Xtr = frame_train[feats]; ytr = frame_train.dh_m
        out = {}
        hp = []
        for s in range(3):
            m = HistGradientBoostingRegressor(max_iter=800, learning_rate=0.03, max_depth=6,
                                              l2_regularization=10.0, min_samples_leaf=40,
                                              random_state=s).fit(Xtr, ytr)
            hp.append(m.predict(frame_eval[feats]))
        out["histgbt"] = np.mean(hp, 0)
        cp = []
        for s in range(2):
            m = CatBoostRegressor(iterations=1200, learning_rate=0.03, depth=6,
                                  l2_leaf_reg=10.0, random_seed=s, verbose=False,
                                  thread_count=10, loss_function="RMSE").fit(Xtr, ytr)
            cp.append(m.predict(frame_eval[feats]))
        out["catboost"] = np.mean(cp, 0)
        return out

    # neighbour frame
    dn = add_neighbour_features(d, 20, k=3, test_pool="inregion")
    dn = impute_nb(dn)
    nb_feats = BASE + NB

    trd = d[d.split == "train"]; vad = d[d.split == "val"]; ted = d[d.split == "test"]
    trn = dn[dn.split == "train"]; van = dn[dn.split == "val"]; ten = dn[dn.split == "test"]

    # base members on val & test
    val_m = fit_members(trd, vad, BASE, "base")
    test_m = fit_members(trd, ted, BASE, "base")
    # neighbour member on val & test (train on dn train)
    nbm = fit_members(trn, van, nb_feats, "nb")
    nbm_test = fit_members(trn, ten, nb_feats, "nb")

    val = vad[["station_id", "month", "dh_m"]].copy()
    test = ted[["station_id", "month", "dh_m"]].copy()
    val["histgbt"] = val_m["histgbt"]; val["catboost"] = val_m["catboost"]; val["nb20"] = nbm["histgbt"]
    test["histgbt"] = test_m["histgbt"]; test["catboost"] = test_m["catboost"]; test["nb20"] = nbm_test["histgbt"]

    # fit non-negative weights on validation via least squares with simplex constraint
    from scipy.optimize import nnls
    A = val[["histgbt", "catboost", "nb20"]].values
    w, _ = nnls(A, val.dh_m.values)
    print("ensemble weights (val, nnls):", dict(zip(["histgbt", "catboost", "nb20"], np.round(w, 3))))
    test["pred"] = test[["histgbt", "catboost", "nb20"]].values @ w
    results["ensemble_val_weighted"] = {
        "weights": dict(zip(["histgbt", "catboost", "nb20"], [round(float(x), 4) for x in w])),
        "pooled_nse": round(nse(test.dh_m, test.pred), 4),
        "per_well_median_nse": round(per_well_median(test), 4),
        "rmse": round(float(np.sqrt(np.mean((test.dh_m - test.pred) ** 2))), 4)}
    print("ensemble          ", json.dumps(results["ensemble_val_weighted"]), flush=True)

    # simple equal blend
    test["pred"] = test[["histgbt", "catboost", "nb20"]].mean(1)
    results["ensemble_equal"] = {
        "pooled_nse": round(nse(test.dh_m, test.pred), 4),
        "per_well_median_nse": round(per_well_median(test), 4),
        "rmse": round(float(np.sqrt(np.mean((test.dh_m - test.pred) ** 2))), 4)}
    print("ensemble equal    ", json.dumps(results["ensemble_equal"]), flush=True)

    test[["station_id", "month", "dh_m", "pred"]].to_csv(OUT / "pred_ensemble_test.csv", index=False)
    json.dump(results, open(OUT / "track_a_kriging_ensemble.json", "w"), indent=1)
    print(f"\nsaved {OUT/'track_a_kriging_ensemble.json'}")


if __name__ == "__main__":
    main()
