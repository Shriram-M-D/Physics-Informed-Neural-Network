"""Phase 5: non-physics baselines on real Karnataka wells.

Task F (forecast, gauged): next CGWB round from the well's own previous round + forcing.
    train: train+val wells, rounds <= 2019-12      test: all wells, rounds >= 2020-01
    models: persistence, climatology (per well), xgboost (autoregressive)
Task S (simulation, ungauged): head anomaly from forcing + location only, no well history.
    train: train wells <= 2019-12   val: val wells <= 2019-12 (LSTM early stopping)
    test: held-out test wells, all rounds
    models: climatology_regional, xgboost_sim, lstm

Writes results/metrics.json (contract /metrics shape) and results/predictions_wells.csv.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import torch

from aquifer_pinn.config import PROCESSED_DIR, RESULTS_DIR, Run
from aquifer_pinn.data.features import FORCING_VARS, WINDOWS, forcing_sequences, station_forcing
from aquifer_pinn.evaluation import metrics as M
from aquifer_pinn.models import baselines as B

TRAIN_END = "2019-12"
TEST_START = "2020-01"
MAX_GAP = 6  # months; a "previous round" older than this is not a usable lag
SEEDS = [0, 1, 2]


def per_well(df: pd.DataFrame, pred_col: str, min_obs: int) -> pd.DataFrame:
    rows = []
    for sid, g in df.groupby("station_id"):
        g = g[np.isfinite(g[pred_col]) & np.isfinite(g["dh_m"])]
        if len(g) < min_obs or g["dh_m"].std() == 0:
            continue
        rows.append({"station_id": sid, "nse": M.nse(g[pred_col], g["dh_m"]),
                     "kge": M.kge(g[pred_col], g["dh_m"]), "rmse": M.rmse(g[pred_col], g["dh_m"]), "n": len(g)})
    return pd.DataFrame(rows)


def summarise(df: pd.DataFrame, pred_col: str, ref_col: str | None, min_obs: int) -> dict:
    ok = np.isfinite(df[pred_col]) & np.isfinite(df["dh_m"])
    pw = per_well(df, pred_col, min_obs)
    out = {
        "n_points": int(ok.sum()),
        "n_wells_scored": int(len(pw)),
        "rmse_head_m": M.rmse(df[pred_col], df["dh_m"]),
        "nse_pooled": M.nse(df[pred_col], df["dh_m"]),
        "nse": float(pw["nse"].median()) if len(pw) else None,   # median per-well NSE
        "kge": float(pw["kge"].median()) if len(pw) else None,
        "rmse_per_well_median": float(pw["rmse"].median()) if len(pw) else None,
    }
    if ref_col is not None:
        out["skill_vs_persistence"] = {"1": M.skill_score(df[pred_col], df["dh_m"], df[ref_col])}
    return out


def contract_row(model: str, task: str, s: dict) -> dict:
    return {
        "model": model, "task": task,
        "nse": s["nse"], "kge": s["kge"], "rmse_head_m": s["rmse_head_m"],
        "rmse_gws_mm": None, "rmse_over_sigma": None,
        "skill_vs_persistence": s.get("skill_vs_persistence"),
        "e_loc": None, "e_glob": None, "violation_rate": 0.0,
        "crps": None, "coverage_90": None,
        "nse_pooled": s["nse_pooled"], "n_points": s["n_points"], "n_wells_scored": s["n_wells_scored"],
    }


def main() -> None:
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    wells = pd.read_csv(PROCESSED_DIR / "wells" / "wells_monthly.csv")
    st = pd.read_csv(PROCESSED_DIR / "wells" / "stations.csv")
    print(f"wells: {wells.station_id.nunique()} stations, {len(wells)} rounds; building forcing ...", flush=True)
    forcing = station_forcing(st)
    df = wells.merge(forcing, on=["station_id", "month"], how="left")
    df = df.merge(st[["station_id", "ground_elev_m"]], on="station_id", how="left", suffixes=("", "_st"))
    if "ground_elev_m_st" in df:
        df["ground_elev_m"] = df["ground_elev_m"].fillna(df.pop("ground_elev_m_st"))
    df = B.add_lag(df)
    df = pd.concat([df, B.month_features(df)], axis=1)

    win_feats = [f"{v}_{w}m" for w in WINDOWS[1:] for v in ("precip", "et", "runoff", "t2m")] + ["p_minus_et_12m"]
    base_feats = FORCING_VARS + win_feats + ["month_sin", "month_cos", "lat", "lon", "ground_elev_m"]
    run = Run("baselines", {"train_end": TRAIN_END, "test_start": TEST_START, "max_gap": MAX_GAP,
                            "seeds": SEEDS, "features": base_feats})
    preds_out, metrics_rows, detail = [], [], {}

    # ------------------------------------------------ Task F
    lag_ok = df["dh_lag1"].notna() & (df["gap_months"] <= MAX_GAP)
    trF = df[lag_ok & df.split.isin(["train", "val"]) & (df.month <= TRAIN_END)].dropna(subset=["precip_12m"])
    teF = df[lag_ok & (df.month >= TEST_START)].dropna(subset=["precip_12m"]).copy()
    hist = df[df.month <= TRAIN_END]
    teF["persistence"] = B.persistence(teF)
    teF["climatology"] = B.climatology(hist, teF, by_station=True)
    featsF = base_feats + ["dh_lag1", "gap_months"]
    xs = []
    for s in SEEDS:
        _, p = B.xgb_fit_predict(trF, {"t": teF}, featsF, seed=s)
        xs.append(p["t"])
    teF["xgboost"] = np.mean(xs, 0)
    print(f"\nTask F (forecast next round): train {len(trF)} rounds, test {len(teF)} rounds "
          f"({teF.station_id.nunique()} wells, {TEST_START}+)")
    for m in ["persistence", "climatology", "xgboost"]:
        s = summarise(teF, m, "persistence", min_obs=3)
        detail[f"F/{m}"] = s
        metrics_rows.append(contract_row(m, "forecast_gauged", s))
        print(f"  {m:>13}: RMSE {s['rmse_head_m']:.3f} m | pooled NSE {s['nse_pooled']:.3f} | "
              f"median well NSE {s['nse']:.3f} (n={s['n_wells_scored']}) | skill vs persistence {s['skill_vs_persistence']['1']:+.3f}")
        preds_out.append(teF[["station_id", "month"]].assign(model=m, value=teF[m], task="forecast_gauged"))

    # ------------------------------------------------ Task S
    has_f = df["precip_12m"].notna()
    trS = df[has_f & (df.split == "train") & (df.month <= TRAIN_END)]
    vaS = df[has_f & (df.split == "val") & (df.month <= TRAIN_END)]
    teS = df[has_f & (df.split == "test")].copy()
    teS["climatology_regional"] = B.climatology(trS, teS, by_station=False)
    xs = []
    for s in SEEDS:
        _, p = B.xgb_fit_predict(trS, {"t": teS}, base_feats, seed=s)
        xs.append(p["t"])
    teS["xgboost_sim"] = np.mean(xs, 0)

    static_cols = ["lat", "lon", "ground_elev_m", "month_sin", "month_cos"]
    def seqs(d):
        return forcing_sequences(forcing, d, 12, FORCING_VARS), d[static_cols].to_numpy(np.float32), d["dh_m"].to_numpy(np.float32)
    (sq_tr, st_tr, y_tr), (sq_va, st_va, y_va), (sq_te, st_te, _) = seqs(trS), seqs(vaS), seqs(teS)
    good = lambda a: ~np.isnan(a).reshape(len(a), -1).any(1)
    gtr, gva, gte = good(sq_tr), good(sq_va), good(sq_te)
    ls = []
    for s in SEEDS:
        _, p, info = B.lstm_fit_predict(sq_tr[gtr], st_tr[gtr], y_tr[gtr], sq_va[gva], st_va[gva], y_va[gva],
                                        {"t": (sq_te[gte], st_te[gte])}, seed=s, device=dev)
        ls.append(p["t"])
        print(f"  lstm seed {s}: {info}", flush=True)
    teS["lstm"] = np.nan
    teS.loc[teS.index[gte], "lstm"] = np.mean(ls, 0)

    print(f"\nTask S (ungauged simulation): train {len(trS)} rounds ({trS.station_id.nunique()} wells), "
          f"test {len(teS)} rounds ({teS.station_id.nunique()} held-out wells)")
    for m in ["climatology_regional", "xgboost_sim", "lstm"]:
        s = summarise(teS, m, None, min_obs=8)
        detail[f"S/{m}"] = s
        metrics_rows.append(contract_row(m, "simulation_ungauged", s))
        print(f"  {m:>20}: RMSE {s['rmse_head_m']:.3f} m | pooled NSE {s['nse_pooled']:.3f} | "
              f"median well NSE {s['nse']:.3f} | median KGE {s['kge']:.3f} (n={s['n_wells_scored']})")
        preds_out.append(teS[["station_id", "month"]].assign(model=m, value=teS[m], task="simulation_ungauged"))

    preds = pd.concat(preds_out, ignore_index=True).dropna(subset=["value"])
    mine = set(preds["model"])
    # merge: replace only this script's models, keep rows written by other scripts (e.g. the PINN)
    pp = RESULTS_DIR / "predictions_wells.csv"
    if pp.exists():
        old = pd.read_csv(pp)
        preds = pd.concat([old[~old.model.isin(mine)], preds], ignore_index=True)
    preds.to_csv(pp, index=False)
    mp = RESULTS_DIR / "metrics.json"
    kept = [r for r in json.loads(mp.read_text())["metrics"] if r["model"] not in mine] if mp.exists() else []
    for r in metrics_rows:
        r["run_id"] = run.run_id
    out = {"split": "test", "metrics": metrics_rows + kept,
           "note": "Task F: test = all wells, rounds 2020-01+. Task S: test = held-out test wells. "
                   "nse/kge = median per-well; nse_pooled over all test rounds."}
    mp.write_text(json.dumps(out, indent=2, default=float))
    run.save_json("metrics.json", detail)
    print(f"\nsaved results/metrics.json, results/predictions_wells.csv ({len(preds)} rows); run {run.run_id}")


if __name__ == "__main__":
    main()
