"""
Experiment 1: stacked ensemble. Members: PDE-only PINN, trees, LSTM (re-implementation), basin same-month mean.
Blend weights are fitted on VALIDATION wells only; test wells are only scored. Seed j of every member is blended with weights fitted on the
validation predictions of seed j (the seed averaging is nested inside validation); the `_ens` blend uses seed-averaged members.

  (a) avg    simple average of members (no fitting)
  (b) ridge  ridge regression on member predictions (intercept; alpha chosen by 5-fold well-grouped CV on validation)
  (c) nnls   ridge with non-negative weights (+ free intercept)
Writes blend predictions into backend/results/predictions_wells_v2.csv (models blend_<kind>_s<j>, blend_<kind>_ens) and weights to reports/blend_weights.json.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import nnls

PROJECT = Path(__file__).resolve().parent.parent.parent
KEY = ["station_id", "month"]
MEMBERS = ["pinn_pdeonly", "trees", "lstm", "basin_month"]
N_SEEDS = 5


def wide(df, models):
    d = df[df.model.isin(models)].pivot_table(index=KEY, columns="model", values="value")
    return d


def fit_ridge(X, y, alpha):
    xm, ym = X.mean(0), y.mean()
    Xc, yc = X - xm, y - ym
    w = np.linalg.solve(Xc.T @ Xc + alpha * np.eye(X.shape[1]), Xc.T @ yc)
    return w, ym - xm @ w


def fit_nnls(X, y, alpha):
    xm, ym = X.mean(0), y.mean()
    Xc, yc = X - xm, y - ym
    A = np.vstack([Xc, np.sqrt(alpha) * np.eye(X.shape[1])]); b = np.concatenate([yc, np.zeros(X.shape[1])])
    w, _ = nnls(A, b)
    return w, ym - xm @ w


def cv_alpha(X, y, groups, fit, alphas=(0.1, 1, 10, 100, 1000), k=5, seed=0):
    rng = np.random.default_rng(seed)
    ug = np.unique(groups); rng.shuffle(ug)
    fold = {g: i % k for i, g in enumerate(ug)}
    f = np.array([fold[g] for g in groups])
    best, ba = 1e18, alphas[0]
    for a in alphas:
        err = 0.0
        for i in range(k):
            w, b = fit(X[f != i], y[f != i], a)
            err += ((y[f == i] - (X[f == i] @ w + b)) ** 2).sum()
        if err < best:
            best, ba = err, a
    return ba


def main():
    test = pd.read_csv(PROJECT / "backend" / "results" / "predictions_wells_v2.csv")
    test = test[~test.model.str.startswith("blend_")]
    val = pd.read_csv(PROJECT / "backend" / "results" / "predictions_wells_v2_val.csv")
    wells = pd.read_csv(PROJECT / "backend" / "data" / "processed" / "wells" / "wells_monthly.csv")
    yv = wells[wells.split == "val"].set_index(KEY)["dh_m"]
    out_rows, weights = [], {}
    labels = [f"s{j}" for j in range(N_SEEDS)] + ["ens"]
    for lab in labels:
        names = [f"{m}_{lab}" if (m != "basin_month" or lab == "ens") else f"{m}_s0" for m in MEMBERS]
        if lab != "ens":
            names = [f"{m}_s{lab[1:]}" if m != "basin_month" else "basin_month_s0" for m in MEMBERS]
        Wv = wide(val, names).dropna(); Wt = wide(test, names).dropna()
        Wv = Wv[names]; Wt = Wt[names]
        y = yv.reindex(Wv.index).values; Xv = Wv.values; Xt = Wt.values
        gv = Wv.index.get_level_values(0).values
        res = {}
        res["avg"] = (np.full(len(MEMBERS), 1.0 / len(MEMBERS)), 0.0)
        a_r = cv_alpha(Xv, y, gv, fit_ridge); res["ridge"] = fit_ridge(Xv, y, a_r)
        a_n = cv_alpha(Xv, y, gv, fit_nnls); res["nnls"] = fit_nnls(Xv, y, a_n)
        weights[lab] = {k: {"members": MEMBERS, "w": [float(x) for x in v[0]], "intercept": float(v[1]),
                            "alpha": (a_r if k == "ridge" else a_n if k == "nnls" else None)} for k, v in res.items()}
        for kind, (w, b) in res.items():
            pred = Xt @ w + b
            out_rows.append(pd.DataFrame({"station_id": Wt.index.get_level_values(0), "month": Wt.index.get_level_values(1),
                                          "model": f"blend_{kind}_{lab}", "value": pred, "task": "simulation_ungauged"}))
    new = pd.concat([test] + out_rows, ignore_index=True)
    new.to_csv(PROJECT / "backend" / "results" / "predictions_wells_v2.csv", index=False)
    json.dump(weights, open(PROJECT / "reports" / "blend_weights.json", "w"), indent=2)
    print({k: {kk: [round(x, 3) for x in vv["w"]] for kk, vv in v.items()} for k, v in weights.items() if k in ("s0", "ens")})


if __name__ == "__main__":
    main()
