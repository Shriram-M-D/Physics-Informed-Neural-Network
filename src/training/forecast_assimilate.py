"""
Gauged-station forecast = R6 PINN field + station-memory (data-assimilation) correction.

  python src/training/forecast_assimilate.py --pattern r6_forecast_full [--since 2026...]

For forecast_gauged the stations ARE observed up to the issue date, so each station's recent residual (obs - PINN field) carries state the smooth
physical field cannot (local aquifer response / persistent post-baseline offset). Correction:

    pred(s, t) = field(s, t) + beta(gap) * mean(last K residuals of station s observed at or before the issue date)

beta(gap) is fitted ONLY on pairs inside the pre-issue history (memory from obs j, target obs i>j, binned by the time gap), so nothing after the
issue date is used. GRACE is frozen at the issue date for the field prediction (causal variant); a concurrent-GRACE variant is also reported.
Scoring protocol and baseline rows are identical to reports verified earlier (median over the 160 stations with all 3 months, pooled over 2,529 rows).
Writes reports/r6_forecast.json.
"""

from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

PROJECT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT / "src"))
from data.loader import GroundwaterDataset, month_to_day                       # noqa: E402
from models.pirate_pinn import PirateGWPINN                                     # noqa: E402
from training.train_r6 import causal_grace, forecast_scores, month_t            # noqa: E402

K = 3
GAP_BINS = [0, 60, 120, 200, 300, 450, 10_000]      # days between last memory obs and target


def predict_rows(model, rows_df, grace):
    model.encode_branch(grace)
    with torch.no_grad():
        out = []
        for i in range(0, len(rows_df), 20000):
            s = rows_df.iloc[i:i + 20000]
            la = torch.tensor(s["lat_n"].values, dtype=torch.float32)
            lo = torch.tensor(s["lon_n"].values, dtype=torch.float32)
            t = torch.tensor(s["t_norm"].values, dtype=torch.float32)
            out.append(model.denorm(model(la, lo, t)).numpy())
    return np.concatenate(out)


def fit_beta(hist: pd.DataFrame):
    """hist: rows <= issue with columns station_id, t_days, resid. Returns beta per gap bin."""
    num, den = np.zeros(len(GAP_BINS) - 1), np.zeros(len(GAP_BINS) - 1)
    for _, g in hist.sort_values("t_days").groupby("station_id"):
        t, r = g["t_days"].values, g["resid"].values
        for j in range(K - 1, len(r) - 1):
            mem = r[j - K + 1:j + 1].mean()
            for i in range(j + 1, len(r)):
                b = np.searchsorted(GAP_BINS, t[i] - t[j], side="right") - 1
                num[b] += mem * r[i]; den[b] += mem * mem
    beta = np.where(den > 0, num / np.maximum(den, 1e-9), 0.0)
    return np.clip(beta, 0.0, 1.0), den


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pattern", default="r6_forecast_full")
    ap.add_argument("--since", default="")
    ap.add_argument("--issue", default="2019-12")
    ap.add_argument("--out", default=str(PROJECT / "reports" / "r6_forecast.json"))
    args = ap.parse_args()

    ds = GroundwaterDataset(device="cpu")
    df = ds._df.copy()
    df["t_norm"] = df["t_days"] / ds.norm["t_scale"]
    issue_day = month_to_day(args.issue)
    bp = pd.read_csv(PROJECT / "backend" / "results" / "predictions_wells.csv")
    ref = bp[(bp.task == "forecast_gauged") & (bp.model == "xgboost")][["station_id", "month"]]
    keys = set(zip(ref.station_id, ref.month))
    prot = df[[(a, b) in keys for a, b in zip(df.station_id, df.month)]].reset_index(drop=True)
    hist = df[df.month <= args.issue].reset_index(drop=True)
    grace_u, grace_t = ds.get_grace_tensor("cpu")
    gc = causal_grace(grace_u, grace_t, month_t(ds, args.issue))

    runs = sorted(d for d in glob.glob(str(PROJECT / "backend" / "runs" / f"*_{args.pattern}_s*")) if Path(d).name >= args.since
                  and (Path(d) / "best_model.pt").exists())
    assert runs, "no runs"
    per_seed, preds_variants = [], {"field": [], "assimilated": [], "assimilated_concurrent_grace": []}
    for rd in runs:
        cfg = json.load(open(Path(rd) / "config.json"))["config"]
        m = json.load(open(Path(rd) / "metrics.json"))
        mcfg = dict(cfg["model"]); mcfg["use_abs_time"] = False
        r0 = df[df.month <= cfg["forecast"]["train_end"]]
        model = PirateGWPINN.from_dataset(ds, mcfg, seed=cfg["seed"], norm_override=(float(r0.dh_m.mean()), float(r0.dh_m.std())))
        model.load_state_dict(torch.load(Path(rd) / "best_model.pt", map_location="cpu"), strict=True)
        model.eval()
        # history residuals (GRACE real, all <= issue)
        hist["resid"] = hist["dh_m"].values - predict_rows(model, hist, grace_u)
        beta, den = fit_beta(hist)
        res = {}
        for variant, g_in in (("causal", gc), ("concurrent", grace_u)):
            field = predict_rows(model, prot, g_in)
            last = (hist.sort_values("t_days").groupby("station_id")["resid"].apply(lambda r: r.values[-K:].mean())).to_dict()
            last_t = hist.sort_values("t_days").groupby("station_id")["t_days"].last().to_dict()
            mem = prot["station_id"].map(last).fillna(0.0).values
            gap = prot["t_days"].values - prot["station_id"].map(last_t).fillna(issue_day - 365).values
            b = beta[np.clip(np.searchsorted(GAP_BINS, gap, side="right") - 1, 0, len(beta) - 1)]
            out = pd.DataFrame({"station_id": prot["station_id"], "month": prot["month"], "obs": prot["dh_m"],
                                "field": field, "assim": field + b * mem})
            res[variant] = out
        per_seed.append({"run": Path(rd).name, "beta_by_gap_bin": [float(x) for x in beta], "pairs_per_bin": [float(x) for x in den],
                         "field_causal": forecast_scores(res["causal"].rename(columns={"field": "pred"})[["station_id", "month", "obs", "pred"]]),
                         "assim_causal": forecast_scores(res["causal"].rename(columns={"assim": "pred"})[["station_id", "month", "obs", "pred"]]),
                         "assim_concurrent_grace": forecast_scores(res["concurrent"].rename(columns={"assim": "pred"})[["station_id", "month", "obs", "pred"]])})
        preds_variants["assimilated"].append(res["causal"]["assim"].values)
        preds_variants["field"].append(res["causal"]["field"].values)
        base = res["causal"][["station_id", "month", "obs"]]

    ens = base.copy(); ens["pred"] = np.mean(preds_variants["assimilated"], 0)
    ens_f = base.copy(); ens_f["pred"] = np.mean(preds_variants["field"], 0)
    baselines = {}
    for bm in ("xgboost", "persistence", "climatology"):
        b = bp[(bp.task == "forecast_gauged") & (bp.model == bm)][["station_id", "month", "value"]]
        baselines[bm] = forecast_scores(base.merge(b, on=["station_id", "month"]).rename(columns={"value": "pred"}))

    def summ(key):
        vals = [s[key] for s in per_seed]
        return {k: {"mean": float(np.mean([v[k] for v in vals])), "std": float(np.std([v[k] for v in vals], ddof=1)) if len(vals) > 1 else 0.0}
                for k in ("nse", "nse_pooled", "kge", "rmse_head_m")}

    report = {
        "protocol": "forecast_gauged: months 2020-01, 2020-11, 2021-01; 2,529 rows; stations observed up to the issue date 2019-12; "
                    "GRACE frozen at the issue date; model trained on obs <= 2019-12; scores: median over the 160 stations with all 3 months, pooled over all rows.",
        "n_seeds": len(per_seed), "per_seed": per_seed,
        "summary": {k: summ(k) for k in ("field_causal", "assim_causal", "assim_concurrent_grace")},
        "ensemble_field_causal": forecast_scores(ens_f), "ensemble_assimilated_causal": forecast_scores(ens),
        "baselines_same_protocol": baselines,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(report, open(args.out, "w"), indent=2)
    show = lambda d: {k: round(v, 4) for k, v in d.items() if k in ("nse", "nse_pooled", "kge", "rmse_head_m")}
    print("baselines:", {k: show(v) for k, v in baselines.items()})
    for k, v in report["summary"].items():
        print(k, {a: (round(b["mean"], 4), round(b["std"], 4)) for a, b in v.items()})
    print("ensemble field causal:", show(report["ensemble_field_causal"]))
    print("ensemble assimilated causal:", show(report["ensemble_assimilated_causal"]))
    print("beta by gap bin (seed0):", [round(x, 3) for x in per_seed[0]["beta_by_gap_bin"]], "pairs:", [int(x) for x in per_seed[0]["pairs_per_bin"]])


if __name__ == "__main__":
    main()
