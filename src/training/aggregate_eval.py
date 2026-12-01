"""
Aggregate (state / mascon region / basin / district) scores from EXISTING held-out predictions. No PINN retraining.

  python src/training/aggregate_eval.py

Method: for each level, test rows are averaged over stations within (group, month) cells that contain >= MIN_STATIONS test stations;
observations and predictions are averaged the same way; NSE, KGE, RMSE are computed pooled over all (group, month) cells, plus the
median over groups of the per-group time-series NSE (groups with >= MIN_MONTHS cells). State level = one cell per month.
Models: R6 PDE+GRACE (5 seeds, mean of per-seed scores, and the seed-ensemble), R6 PDE-only (same), LSTM, XGBoost-sim,
regional climatology (all from backend/results/predictions_wells.csv), and a HistGBDT tree ensemble (3 seeds, refit here, cheap).
Writes reports/aggregate_scores.json.
KGE is the standard 3-term KGE (beta = mean ratio) as used elsewhere in this repo; because aggregated anomalies have a mean near 0 that term
is unstable, so KGE_abs (beta term = (mean_sim - mean_obs)/std_obs) is reported next to it.
"""

from __future__ import annotations

import glob
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
PROJECT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT / "src"))

MIN_STATIONS = 3
MIN_MONTHS = 10
BOX = {2: (74.5, 77, 11, 13.5), 3: (77, 79, 11, 13.5), 5: (73.5, 75, 13.5, 16.5),
       6: (75, 78.5, 13.5, 16.5), 8: (73.5, 76, 16.5, 19), 9: (76, 79, 16.5, 19)}


def nse(o, s):
    d = ((o - o.mean()) ** 2).sum()
    return float(1 - ((o - s) ** 2).sum() / d) if d > 1e-12 else float("nan")


def kge_pair(o, s):
    if len(o) < 3 or o.std() < 1e-12 or s.std() < 1e-12:
        return float("nan"), float("nan")
    r = float(np.corrcoef(o, s)[0, 1]); a = float(s.std() / o.std())
    k = 1 - np.sqrt((r - 1) ** 2 + (a - 1) ** 2 + ((s.mean() / o.mean() - 1) if abs(o.mean()) > 1e-12 else np.nan) ** 2)
    k_abs = 1 - np.sqrt((r - 1) ** 2 + (a - 1) ** 2 + ((s.mean() - o.mean()) / o.std()) ** 2)
    return float(k), float(k_abs)


def score_cells(cells: pd.DataFrame):
    o, s = cells["obs"].values, cells["pred"].values
    k, k_abs = kge_pair(o, s)
    per = []
    for _, g in cells.groupby("group"):
        if len(g) >= MIN_MONTHS:
            v = nse(g["obs"].values, g["pred"].values)
            if np.isfinite(v):
                per.append(v)
    return {"nse": nse(o, s), "kge": k, "kge_abs": k_abs, "rmse": float(np.sqrt(np.mean((o - s) ** 2))),
            "nse_median_over_groups": float(np.median(per)) if per else float("nan"), "n_groups_scored": len(per)}


def aggregate(df: pd.DataFrame, group_col: str, pred_cols):
    g = df.dropna(subset=[group_col])
    cnt = g.groupby([group_col, "month"])["station_id"].nunique().rename("n_st")
    cells = g.groupby([group_col, "month"])[["obs"] + pred_cols].mean().join(cnt).reset_index().rename(columns={group_col: "group"})
    cells = cells[cells["n_st"] >= MIN_STATIONS]
    info = {"n_cells": int(len(cells)), "n_groups": int(cells["group"].nunique()),
            "median_stations_per_cell": float(cells["n_st"].median()) if len(cells) else float("nan"),
            "n_station_rows_used": int(cells["n_st"].sum())}
    out = {}
    for c in pred_cols:
        out[c] = score_cells(cells[["group", "month", "obs", c]].rename(columns={c: "pred"}))
    return info, out


def tree_ensemble_predictions(d: pd.DataFrame, ds) -> pd.Series:
    from sklearn.ensemble import HistGradientBoostingRegressor as H
    gu, gt = ds.get_grace_tensor("cpu"); gu = gu.numpy(); gt = gt.numpy()
    d = d.copy()
    d["moy"] = d.month.str[5:].astype(int)
    d["tn"] = d.month.apply(lambda m: (pd.Timestamp(m + "-01") - pd.Timestamp("2013-01-01")).days) / ds.t_max
    gcols = []
    for k, c in enumerate([2, 3, 5, 6, 8, 9]):
        d[f"g{c}"] = np.interp(d.tn, gt, gu[:, k]); gcols.append(f"g{c}")
    d["greg"] = d[gcols].mean(1)
    d["gl90"] = np.interp(d.tn - 90 / ds.t_max, gt, gu.mean(1)); d["gl180"] = np.interp(d.tn - 180 / ds.t_max, gt, gu.mean(1))
    use = ["lat", "lon", "ground_elev_m", "moy"] + gcols + ["greg", "gl90", "gl180"]
    tr, te = d[d.split == "train"], d[d.split == "test"]
    preds = [H(max_iter=400, learning_rate=0.03, max_depth=6, l2_regularization=5.0, min_samples_leaf=60, random_state=s)
             .fit(tr[use], tr.dh_m).predict(te[use]) for s in range(3)]
    return pd.Series(np.mean(preds, 0), index=te.index)


def main():
    from data.loader import GroundwaterDataset
    ds = GroundwaterDataset(device="cpu")
    w = pd.read_csv(PROJECT / "backend" / "data" / "processed" / "wells" / "wells_monthly.csv")
    te = w[w.split == "test"].copy()
    te["obs"] = te["dh_m"]
    te["mascon"] = [next((f"M{k}" for k, (a, b, c, dd) in BOX.items() if a <= lo < b and c <= la < dd), None) for la, lo in zip(te.lat, te.lon)]
    te["state"] = "Karnataka"

    # model predictions aligned on (station_id, month)
    key = ["station_id", "month"]
    def load(pattern, since=""):
        dirs = [d for d in sorted(glob.glob(str(PROJECT / "backend" / "runs" / f"*_{pattern}_s*"))) if Path(d).name >= since]
        return [pd.read_csv(Path(d) / "predictions_test.csv").rename(columns={"pred_dh_m": Path(d).name})[key + [Path(d).name]] for d in dirs], dirs

    cols = {}
    for label, pat, since in (("R6 PDE+GRACE", "r6_final", ""), ("R6 PDE-only", "r6_abl_pdeonly", "20261201-0150")):
        frames, dirs = load(pat, since)
        assert len(frames) == 5, (pat, len(frames))
        names = [Path(d).name for d in dirs]
        for f in frames:
            te = te.merge(f, on=key, how="left")
        te[f"{label} (ensemble)"] = te[names].mean(1)
        cols[label] = names
    bp = pd.read_csv(PROJECT / "backend" / "results" / "predictions_wells.csv")
    for label, m in (("LSTM", "lstm"), ("XGBoost-sim", "xgboost_sim"), ("Climatology-regional", "climatology_regional")):
        b = bp[(bp.model == m) & (bp.task == "simulation_ungauged")][key + ["value"]].rename(columns={"value": label})
        te = te.merge(b, on=key, how="left")
    tree = tree_ensemble_predictions(w, ds)
    te["Tree ensemble (HistGBDT x3)"] = tree.reindex(w[w.split == "test"].index).values[: len(w[w.split == "test"])] if False else np.nan
    wt = w[w.split == "test"][key].copy(); wt["Tree ensemble (HistGBDT x3)"] = tree.values
    te = te.drop(columns=["Tree ensemble (HistGBDT x3)"]).merge(wt, on=key, how="left")
    wt.to_csv(PROJECT / "reports" / "tree_ensemble_test_predictions.csv", index=False)
    assert te[["LSTM", "XGBoost-sim", "Tree ensemble (HistGBDT x3)"]].notna().all().all()

    model_cols = ["R6 PDE+GRACE (ensemble)", "R6 PDE-only (ensemble)", "LSTM", "XGBoost-sim", "Climatology-regional", "Tree ensemble (HistGBDT x3)"]
    seed_cols = {"R6 PDE+GRACE": cols["R6 PDE+GRACE"], "R6 PDE-only": cols["R6 PDE-only"]}
    report = {"min_stations_per_cell": MIN_STATIONS, "min_months_per_group": MIN_MONTHS,
              "note": "Aggregates average station-level dh_m anomalies; averaging removes local noise (colocated wells correlate only r=0.33), "
                      "so scores are higher than station-level. Small cell counts are flagged in 'info'. The tree ensemble is refit here (cheap) because its "
                      "predictions were not stored; all PINN/LSTM/XGBoost predictions are existing artifacts.",
              "levels": {}}
    for level, col in (("state", "state"), ("mascon_region", "mascon"), ("basin", "basin"), ("district", "district")):
        info, ens = aggregate(te, col, model_cols)
        seeds = {}
        for label, names in seed_cols.items():
            per = [aggregate(te, col, [n])[1][n] for n in names]
            seeds[label] = {k: {"mean": float(np.nanmean([p[k] for p in per])), "std": float(np.nanstd([p[k] for p in per], ddof=1))}
                            for k in ("nse", "kge", "kge_abs", "rmse", "nse_median_over_groups")}
        report["levels"][level] = {"info": info, "scores": ens, "per_seed_mean_std": seeds}
    out = PROJECT / "reports" / "aggregate_scores.json"
    json.dump(report, open(out, "w"), indent=2)
    for level, v in report["levels"].items():
        print(f"\n== {level}: cells={v['info']['n_cells']} groups={v['info']['n_groups']} median stations/cell={v['info']['median_stations_per_cell']:.1f}")
        for m, s in v["scores"].items():
            print(f"  {m:32s} NSE {s['nse']:7.3f}  KGE {s['kge']:7.3f} KGEabs {s['kge_abs']:7.3f}  RMSE {s['rmse']:.3f}  medNSE/group {s['nse_median_over_groups']:.3f} (n={s['n_groups_scored']})")
        for m, s in v["per_seed_mean_std"].items():
            print(f"  {m+' per-seed':32s} NSE {s['nse']['mean']:.3f}±{s['nse']['std']:.3f}  RMSE {s['rmse']['mean']:.3f}±{s['rmse']['std']:.3f}")


if __name__ == "__main__":
    main()
