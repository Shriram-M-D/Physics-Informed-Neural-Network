"""Final Track A / Track B evaluation with significance testing.

Produces the canonical numbers + prediction files for the dashboard.

  Track A members (strict, no test observation anywhere):
    histgbt   HistGBDT on 13 baseline features, 5 seeds
    catboost  CatBoost on 13 baseline features, 5 seeds
    lgbm      LightGBM on 13 baseline features, 5 seeds
  Track B member (semi-gauged, in-region 20 km auxiliaries):
    nb20      HistGBDT on baseline + neighbour features, 5 seeds

  Ensembles:
    trackA_equal   equal blend(histgbt, catboost)             (Track A)
    trackA_weight  val-fitted blend(histgbt, catboost)        (Track A)
    trackB_equal   equal blend(histgbt, catboost, nb20)       (Track B)

  Significance: paired bootstrap over TEST WELLS (2000 resamples) of pooled NSE
  difference to the reproduced baseline.

Run: python3.13 src/research/final_eval.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT / "src" / "research"))
OUT = PROJECT / "reports" / "research"

from track_b_semigauged import add_neighbour_features, impute_nb, NB  # noqa: E402

BASE = ["lat", "lon", "ground_elev_m", "moy", "g2", "g3", "g5", "g6",
        "g8", "g9", "greg", "gl90", "gl180"]
SEEDS = (0, 1, 2, 3, 4)


def nse(o, s):
    o, s = np.asarray(o, float), np.asarray(s, float)
    d = ((o - o.mean()) ** 2).sum()
    return float(1 - ((o - s) ** 2).sum() / d) if d > 1e-12 else float("nan")


def per_well_median(df):
    v = [nse(g.dh_m.values, g.pred.values) for _, g in df.groupby("station_id")
         if len(g) >= 3 and g.dh_m.var() > 0]
    return float(np.nanmedian(v)) if v else float("nan")


def metrics(df, pred_col="pred"):
    return {"pooled_nse": round(nse(df.dh_m, df[pred_col]), 4),
            "per_well_median_nse": round(per_well_median(df.rename(columns={pred_col: "pred"})), 4),
            "rmse": round(float(np.sqrt(np.mean((df.dh_m - df[pred_col]) ** 2))), 4),
            "mae": round(float(np.mean(np.abs(df.dh_m - df[pred_col]))), 4)}


def kge(o, s):
    o, s = np.asarray(o, float), np.asarray(s, float)
    r = np.corrcoef(o, s)[0, 1]
    a = s.std() / o.std(); b = s.mean() / o.mean() if o.mean() != 0 else 1.0
    return float(1 - np.sqrt((r - 1) ** 2 + (a - 1) ** 2 + (b - 1) ** 2))


def fit_histgbt(tr, ev, feats, seeds=SEEDS):
    from sklearn.ensemble import HistGradientBoostingRegressor
    preds = []
    for s in seeds:
        m = HistGradientBoostingRegressor(max_iter=800, learning_rate=0.03, max_depth=6,
                                          l2_regularization=10.0, min_samples_leaf=40,
                                          random_state=s).fit(tr[feats], tr.dh_m)
        preds.append(m.predict(ev[feats]))
    return np.mean(preds, 0), preds


def fit_catboost(tr, ev, feats, seeds=SEEDS):
    from catboost import CatBoostRegressor
    preds = []
    for s in seeds:
        m = CatBoostRegressor(iterations=1500, learning_rate=0.02, depth=6,
                              l2_leaf_reg=10.0, random_seed=s, verbose=False,
                              thread_count=10, loss_function="RMSE").fit(tr[feats], tr.dh_m)
        preds.append(m.predict(ev[feats]))
    return np.mean(preds, 0), preds


def fit_lgbm(tr, ev, feats, seeds=SEEDS):
    import lightgbm as lgb
    preds = []
    for s in seeds:
        m = lgb.LGBMRegressor(objective="regression", learning_rate=0.02, num_leaves=31,
                              min_child_samples=60, subsample=0.8, colsample_bytree=0.8,
                              reg_lambda=10.0, n_estimators=1500, verbose=-1, n_jobs=10,
                              random_state=s).fit(tr[feats], tr.dh_m)
        preds.append(m.predict(ev[feats]))
    return np.mean(preds, 0), preds


def bootstrap_nse_diff(df, base_col, new_col, n_boot=2000, seed=0):
    """Paired bootstrap over test wells of pooled-NSE(new) - pooled-NSE(base)."""
    wells = df.station_id.unique()
    rng = np.random.default_rng(seed)
    diffs = []
    groups = {sid: g for sid, g in df.groupby("station_id")}
    for _ in range(n_boot):
        pick = rng.choice(wells, size=len(wells), replace=True)
        sub = pd.concat([groups[w] for w in pick], ignore_index=True)
        diffs.append(nse(sub.dh_m, sub[new_col]) - nse(sub.dh_m, sub[base_col]))
    diffs = np.array(diffs)
    return {"mean_diff": round(float(diffs.mean()), 4),
            "ci95": [round(float(np.percentile(diffs, 2.5)), 4),
                     round(float(np.percentile(diffs, 97.5)), 4)],
            "p_new_better": round(float((diffs > 0).mean()), 3)}


def main():
    d = pd.read_parquet(OUT / "features.parquet")
    tr = d.split == "train"
    for c in d.columns:
        if d[c].dtype.kind in "fi" and d[c].isna().any():
            d[c] = d[c].fillna(d.loc[tr, c].median())

    trd = d[d.split == "train"]; vad = d[d.split == "val"]; ted = d[d.split == "test"].copy()
    test = ted[["station_id", "month", "dh_m"]].copy()
    val = vad[["station_id", "month", "dh_m"]].copy()
    results = {}

    # ---- Track A members on TEST
    ph, _ = fit_histgbt(trd, ted, BASE)
    pc, _ = fit_catboost(trd, ted, BASE)
    pl, _ = fit_lgbm(trd, ted, BASE)
    test["histgbt"], test["catboost"], test["lgbm"] = ph, pc, pl
    results["A_histgbt"] = metrics(test, "histgbt")
    results["A_catboost"] = metrics(test, "catboost")
    results["A_lgbm"] = metrics(test, "lgbm")
    print("Track A members:", json.dumps({k: v["pooled_nse"] for k, v in results.items()}))

    # ---- Track A ensembles
    test["trackA_equal"] = 0.5 * ph + 0.5 * pc
    results["trackA_equal"] = metrics(test, "trackA_equal")
    # val-fitted weights for histgbt+catboost
    vh, _ = fit_histgbt(trd, vad, BASE)
    vc, _ = fit_catboost(trd, vad, BASE)
    val["histgbt"], val["catboost"] = vh, vc
    from scipy.optimize import nnls
    A = val[["histgbt", "catboost"]].values
    w, _ = nnls(A, val.dh_m.values)
    w = w / w.sum() if w.sum() > 0 else np.array([0.5, 0.5])
    test["trackA_weight"] = test[["histgbt", "catboost"]].values @ w
    results["trackA_weight"] = metrics(test, "trackA_weight")
    results["trackA_weight"]["weights"] = [round(float(x), 4) for x in w]
    print("Track A ensemble:", json.dumps({k: results[k]["pooled_nse"]
                                           for k in ("trackA_equal", "trackA_weight")}))

    # ---- Track B member (in-region 20 km)
    dn = impute_nb(add_neighbour_features(d, 20, k=3, test_pool="inregion"))
    trn = dn[dn.split == "train"]; ten = dn[dn.split == "test"]
    nb_feats = BASE + NB
    pnb, _ = fit_histgbt(trn, ten, nb_feats)
    test["nb20"] = pnb
    results["B_nb20"] = metrics(test, "nb20")
    test["trackB_equal"] = test[["histgbt", "catboost", "nb20"]].mean(1)
    results["trackB_equal"] = metrics(test, "trackB_equal")
    # val-fitted 3-member weights
    van = dn[dn.split == "val"]
    vnb, _ = fit_histgbt(trn, van, nb_feats)
    val["nb20"] = vnb
    A3 = val[["histgbt", "catboost", "nb20"]].values
    w3, _ = nnls(A3, val.dh_m.values); w3 = w3 / w3.sum()
    test["trackB_weight"] = test[["histgbt", "catboost", "nb20"]].values @ w3
    results["trackB_weight"] = metrics(test, "trackB_weight")
    results["trackB_weight"]["weights"] = [round(float(x), 4) for x in w3]
    print("Track B:", json.dumps({k: results[k]["pooled_nse"]
                                  for k in ("B_nb20", "trackB_equal", "trackB_weight")}))

    # ---- KGE for the key models
    for col, key in (("histgbt", "A_histgbt"), ("trackA_equal", "trackA_equal"),
                     ("trackB_equal", "trackB_equal")):
        results[key]["kge"] = round(kge(test.dh_m, test[col]), 4)

    # ---- significance vs baseline (histgbt reproduces 0.225)
    sig = {}
    for col in ("trackA_equal", "trackA_weight", "nb20", "trackB_equal", "trackB_weight"):
        sig[col] = bootstrap_nse_diff(test, "histgbt", col)
    results["significance_vs_baseline"] = sig
    print("\n=== significance vs baseline (paired bootstrap over wells) ===")
    for c, s in sig.items():
        print(f"  {c:16s} diff={s['mean_diff']:+.4f}  CI95=[{s['ci95'][0]:+.4f},{s['ci95'][1]:+.4f}]  P(better)={s['p_better'] if 'p_better' in s else s['p_new_better']}")

    # ---- save predictions for the dashboard
    test.to_csv(OUT / "final_test_predictions.csv", index=False)
    val.to_csv(OUT / "final_val_predictions.csv", index=False)
    json.dump(results, open(OUT / "final_eval.json", "w"), indent=1)
    print(f"\nsaved {OUT/'final_eval.json'} and final_test_predictions.csv")
    print("\n=== FINAL SUMMARY (pooled NSE / per-well median / RMSE) ===")
    for k, v in results.items():
        if isinstance(v, dict) and "pooled_nse" in v:
            print(f"  {k:18s} {v['pooled_nse']:+.4f} / {v['per_well_median_nse']:+.4f} / {v['rmse']:.4f}")


if __name__ == "__main__":
    main()
