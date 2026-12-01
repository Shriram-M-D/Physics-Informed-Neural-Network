"""
Multi-seed + ensemble evaluation of R6 runs against the LSTM / XGBoost baselines.

  python src/training/ensemble_eval.py --pattern r6_final            # uses backend/runs/*_<pattern>_s*/predictions_test.csv

Writes reports/r6_multiseed.json. Every metric is recomputed here from the per-row test predictions
with the independent helpers in tests/conftest.py (never from the trainer's own metrics). Baseline rows
come from backend/results/predictions_wells.csv (the files the baseline metrics.json was verified against).
Paired station-level bootstrap gives a CI on (model - baseline) so "beats" is not read off a point estimate.
"""

from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT / "tests"))
sys.path.insert(0, str(PROJECT / "src"))
from conftest import indep_kge, per_station_distribution   # noqa: E402


def score(obs, pred, sid):
    d = per_station_distribution(obs, pred, sid)
    kges = [indep_kge(obs[sid == s], pred[sid == s]) for s in np.unique(sid)]
    return {
        "nse_median": d["median_station_nse"], "pooled_nse": d["pooled_nse"],
        "kge_median": float(np.nanmedian(kges)), "rmse": d["pooled_rmse_m"],
        "pooled_temporal_anomaly_nse": d["pooled_temporal_anomaly_nse"],
        "median_temporal_anomaly_nse": d["median_temporal_anomaly_nse"],
        "temporal_anomaly_rmse": d["pooled_temporal_anomaly_rmse_m"],
    }


def summ(vals):
    a = np.array(vals, dtype=float)
    return {"mean": float(a.mean()), "std": float(a.std(ddof=1)) if len(a) > 1 else 0.0,
            "min": float(a.min()), "max": float(a.max()), "values": [float(x) for x in a]}


def bootstrap_diff(df, col_a, col_b, n_boot=2000, seed=0):
    """Resample TEST STATIONS; diff = metric(col_a) - metric(col_b)."""
    rng = np.random.default_rng(seed)
    sids = df["station_id"].unique()
    groups = {s: g for s, g in df.groupby("station_id")}
    out = {"pooled_nse": [], "nse_median": [], "rmse": []}
    for _ in range(n_boot):
        pick = rng.choice(sids, size=len(sids), replace=True)
        o = np.concatenate([groups[s]["obs"].values for s in pick])
        a = np.concatenate([groups[s][col_a].values for s in pick])
        b = np.concatenate([groups[s][col_b].values for s in pick])
        den = ((o - o.mean()) ** 2).sum()
        out["pooled_nse"].append((1 - ((o - a) ** 2).sum() / den) - (1 - ((o - b) ** 2).sum() / den))
        out["rmse"].append(np.sqrt(((o - a) ** 2).mean()) - np.sqrt(((o - b) ** 2).mean()))
        ma, mb = [], []
        for s in pick:
            g = groups[s]
            d = ((g["obs"] - g["obs"].mean()) ** 2).sum()
            if d > 1e-12:
                ma.append(1 - ((g["obs"] - g[col_a]) ** 2).sum() / d)
                mb.append(1 - ((g["obs"] - g[col_b]) ** 2).sum() / d)
        out["nse_median"].append(np.median(ma) - np.median(mb))
    res = {}
    for k, v in out.items():
        v = np.array(v)
        res[k] = {"diff_mean": float(v.mean()), "ci95": [float(np.quantile(v, 0.025)), float(np.quantile(v, 0.975))],
                  "prob_model_better": float((v > 0).mean() if k != "rmse" else (v < 0).mean())}
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pattern", default="r6_final")
    ap.add_argument("--since", default="", help="only run dirs whose timestamp prefix >= this (e.g. 20261201-0150)")
    ap.add_argument("--out", default=str(PROJECT / "reports" / "r6_multiseed.json"))
    args = ap.parse_args()

    run_dirs = sorted(glob.glob(str(PROJECT / "backend" / "runs" / f"*_{args.pattern}_s*")))
    run_dirs = [d for d in run_dirs if Path(d).name >= args.since]
    run_dirs = [d for d in run_dirs if (Path(d) / "predictions_test.csv").exists() and (Path(d) / "metrics.json").exists()]
    assert len(run_dirs) >= 1, "no finished runs matched"
    frames, per_seed = [], []
    for d in run_dirs:
        p = pd.read_csv(Path(d) / "predictions_test.csv")
        frames.append(p.set_index(["station_id", "month"])["pred_dh_m"])
        obs, pred, sid = p["obs_dh_m"].values, p["pred_dh_m"].values, p["station_id"].values
        sc = score(obs, pred, sid)
        sc["run"] = Path(d).name
        sc["pde_rmse_nd"] = json.load(open(Path(d) / "metrics.json"))["physics"]["pde_rmse_nd"]
        per_seed.append(sc)

    base_p = pd.read_csv(PROJECT / "backend" / "results" / "predictions_wells.csv")
    p0 = pd.read_csv(Path(run_dirs[0]) / "predictions_test.csv")[["station_id", "month", "obs_dh_m"]].rename(columns={"obs_dh_m": "obs"})
    ens = pd.concat(frames, axis=1).mean(axis=1).rename("ensemble").reset_index()
    df = p0.merge(ens, on=["station_id", "month"])
    baselines = {}
    for name, m in (("lstm", "lstm"), ("xgboost_sim", "xgboost_sim"), ("climatology_regional", "climatology_regional")):
        b = base_p[(base_p.model == m) & (base_p.task == "simulation_ungauged")][["station_id", "month", "value"]].rename(columns={"value": name})
        df = df.merge(b, on=["station_id", "month"], how="left")
    assert df[["lstm", "xgboost_sim"]].notna().all().all()
    obs, sid = df["obs"].values, df["station_id"].values
    ensemble = score(obs, df["ensemble"].values, sid)
    for name in ("lstm", "xgboost_sim", "climatology_regional"):
        baselines[name] = score(obs, df[name].values, sid)

    keys = ["nse_median", "pooled_nse", "kge_median", "rmse", "pooled_temporal_anomaly_nse",
            "median_temporal_anomaly_nse", "temporal_anomaly_rmse", "pde_rmse_nd"]
    report = {
        "n_seeds": len(per_seed), "runs": [s["run"] for s in per_seed],
        "per_seed": per_seed,
        "per_seed_summary": {k: summ([s[k] for s in per_seed]) for k in keys},
        "ensemble": ensemble,
        "baselines_recomputed_from_predictions_wells_csv": baselines,
        "paired_bootstrap_ensemble_minus_lstm": bootstrap_diff(df, "ensemble", "lstm"),
        "paired_bootstrap_ensemble_minus_xgboost_sim": bootstrap_diff(df, "ensemble", "xgboost_sim"),
        "protocol": "simulation_ungauged, 251 spatially held-out test stations, 6351 rows, target dh_m; "
                    "per-station NSE/KGE = median over stations; bootstrap resamples stations (2000x).",
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps({k: report[k] for k in ("n_seeds", "ensemble", "paired_bootstrap_ensemble_minus_lstm")}, indent=1))
    print({k: (round(v["mean"], 4), round(v["std"], 4)) for k, v in report["per_seed_summary"].items()})
    print("LSTM recomputed:", {k: round(v, 4) for k, v in baselines["lstm"].items()})


if __name__ == "__main__":
    main()
