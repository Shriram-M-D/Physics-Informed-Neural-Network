"""
Shared evaluation protocol (one script for every model): src/training/protocol_eval.py

Input: a predictions file in the format of backend/results/predictions_wells.csv (station_id, month, model, value, task).
For each model name it reports, on the 251 test wells (target dh_m):
  1. pooled NSE, pooled KGE (standard 3-term, plus KGE_abs = bias term normalised by the observed std), pooled RMSE
  2. per-well median NSE (wells with >= 3 observations and non-zero variance)
  3. aggregate NSE: station predictions and observations averaged over the wells of a group for each month, then the pooled NSE over all
     (group, month) cells:   district-month, basin-month, mascon-month, state (one cell per month).
     Two cell rules: 'min1' = every cell counts (the plan's reference rule: reproduces LSTM 0.18 / 0.17 / 0.86 for district / basin / state)
     and 'min3' = cells with >= 3 wells only (less noisy).
  4. pooled NSE by read month (Jan, May, Aug, Nov, other)
Models named <family>_s<k> are summarised as mean +- std over seeds. A paired bootstrap over test WELLS (default 1,000 resamples) gives the
difference of pooled NSE to a baseline model with a 95 % interval.

Mascon assignment rule: each well is assigned to the 0.5-degree GRACE cell that contains it (cell edges 11.0 + 0.5 i N, 73.5 + 0.5 j E), and takes the
mascon id of that cell from backend/data/processed/grace/grace_karnataka.nc (variable `mascon`). Only mascons 2, 3, 5, 6, 8, 9 are scored (the ones that
pass the GRACE QA); wells in other mascons or outside the grid are excluded from mascon-level scores and counted in the output.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parent.parent.parent
VALID_MASCONS = {2, 3, 5, 6, 8, 9}
READ_MONTHS = {"01": "Jan", "05": "May", "08": "Aug", "11": "Nov"}


def nse(o, s):
    o, s = np.asarray(o, float), np.asarray(s, float)
    d = ((o - o.mean()) ** 2).sum()
    return float(1 - ((o - s) ** 2).sum() / d) if d > 1e-12 and len(o) > 1 else float("nan")


def kge(o, s):
    o, s = np.asarray(o, float), np.asarray(s, float)
    if len(o) < 3 or o.std() < 1e-12 or s.std() < 1e-12:
        return float("nan"), float("nan")
    r = np.corrcoef(o, s)[0, 1]; a = s.std() / o.std()
    std = 1 - np.sqrt((r - 1) ** 2 + (a - 1) ** 2 + ((s.mean() / o.mean() - 1) if abs(o.mean()) > 1e-12 else np.nan) ** 2)
    ab = 1 - np.sqrt((r - 1) ** 2 + (a - 1) ** 2 + ((s.mean() - o.mean()) / o.std()) ** 2)
    return float(std), float(ab)


def load_mascon_assignment(wells: pd.DataFrame) -> pd.Series:
    import xarray as xr
    ds = xr.open_dataset(PROJECT / "backend" / "data" / "processed" / "grace" / "grace_karnataka.nc")
    mas = ds["mascon"].values; lat0, lon0 = 11.0, 73.5
    ds.close()
    st = wells.groupby("station_id")[["lat", "lon"]].first()
    i = np.floor((st.lat.values - lat0) / 0.5).astype(int); j = np.floor((st.lon.values - lon0) / 0.5).astype(int)
    ok = (i >= 0) & (i < mas.shape[0]) & (j >= 0) & (j < mas.shape[1])
    ids = np.full(len(st), -1)
    ids[ok] = mas[i[ok], j[ok]]
    ids = np.where(np.isin(ids, list(VALID_MASCONS)), ids, -1)
    return pd.Series(np.where(ids >= 0, ["M" + str(x) for x in ids], None), index=st.index)


def load_test_frame() -> pd.DataFrame:
    w = pd.read_csv(PROJECT / "backend" / "data" / "processed" / "wells" / "wells_monthly.csv")
    return w[w.split == "test"].copy(), w


def aggregate_nse(df: pd.DataFrame, group_col, min_n: int):
    if group_col is None:
        g = df.groupby("month").agg(o=("obs", "mean"), s=("pred", "mean"), n=("station_id", "nunique")).reset_index()
    else:
        g = df.dropna(subset=[group_col]).groupby([group_col, "month"]).agg(o=("obs", "mean"), s=("pred", "mean"), n=("station_id", "nunique")).reset_index()
    g = g[g.n >= min_n]
    return nse(g.o.values, g.s.values), int(len(g))


def score_frame(df: pd.DataFrame) -> dict:
    """df columns: station_id, month, obs, pred, district, basin, mascon"""
    o, s = df.obs.values, df.pred.values
    k, kab = kge(o, s)
    per = []
    for _, g in df.groupby("station_id"):
        if len(g) >= 3 and g.obs.var() > 0:
            per.append(nse(g.obs.values, g.pred.values))
    out = {"pooled_nse": nse(o, s), "pooled_kge": k, "pooled_kge_abs": kab, "rmse": float(np.sqrt(np.mean((o - s) ** 2))),
           "per_well_median_nse": float(np.nanmedian(per)) if per else float("nan"), "n_points": int(len(o)), "n_wells": int(df.station_id.nunique())}
    for name, col in (("district", "district"), ("basin", "basin"), ("mascon", "mascon"), ("state", None)):
        for rule, mn in (("min1", 1), ("min3", 3)):
            v, n = aggregate_nse(df, col, mn)
            out[f"agg_{name}_{rule}"] = v
            out[f"agg_{name}_{rule}_cells"] = n
    mm = df.month.str[5:]
    for code, lab in READ_MONTHS.items():
        m = mm == code
        out[f"read_{lab}"] = nse(df.obs[m].values, df.pred[m].values) if m.sum() > 10 else float("nan")
    m = ~mm.isin(list(READ_MONTHS))
    out["read_other"] = nse(df.obs[m].values, df.pred[m].values) if m.sum() > 10 else float("nan")
    return out


def paired_bootstrap(frames: dict, a: str, b: str, n_boot: int = 1000, seed: int = 0) -> dict:
    """Resample test WELLS; diff = pooled NSE(a) - pooled NSE(b) on the same resample."""
    da, db = frames[a], frames[b]
    m = da.merge(db[["station_id", "month", "pred"]], on=["station_id", "month"], suffixes=("_a", "_b"))
    groups = {sid: g for sid, g in m.groupby("station_id")}
    sids = np.array(list(groups))
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n_boot):
        pick = rng.choice(sids, size=len(sids), replace=True)
        g = pd.concat([groups[s] for s in pick])
        diffs.append(nse(g.obs, g.pred_a) - nse(g.obs, g.pred_b))
    diffs = np.array(diffs)
    return {"diff_mean": float(diffs.mean()), "ci95": [float(np.quantile(diffs, 0.025)), float(np.quantile(diffs, 0.975))],
            "prob_a_better": float((diffs > 0).mean())}


def build_frames(pred_path: Path, models=None):
    te, w = load_test_frame()
    meta = te.groupby("station_id").agg(district=("district", "first"), basin=("basin", "first")).reset_index()
    mas = load_mascon_assignment(w)
    meta["mascon"] = meta.station_id.map(mas)
    obs = te[["station_id", "month", "dh_m"]].rename(columns={"dh_m": "obs"}).merge(meta, on="station_id")
    pr = pd.read_csv(pred_path)
    pr = pr[pr.task.str.startswith("simulation_ungauged")]
    frames = {}
    for name, g in pr.groupby("model"):
        if models and name not in models:
            continue
        f = obs.merge(g[["station_id", "month", "value"]].rename(columns={"value": "pred"}), on=["station_id", "month"], how="left")
        if f.pred.isna().any():
            raise ValueError(f"{name}: {int(f.pred.isna().sum())} missing predictions")
        frames[name] = f
    return frames, meta


def summarise(frames: dict, baseline: str | None = None, n_boot: int = 1000) -> dict:
    scores = {n: score_frame(f) for n, f in frames.items()}
    fam: dict = {}
    for n in scores:
        mt = re.match(r"^(.*)_s(\d+)$", n)
        if mt:
            fam.setdefault(mt.group(1), []).append(n)
    seed_summary = {}
    for f, names in fam.items():
        seed_summary[f] = {"n_seeds": len(names)}
        for k in scores[names[0]]:
            if isinstance(scores[names[0]][k], float):
                vals = np.array([scores[x][k] for x in names], float)
                seed_summary[f][k] = {"mean": float(np.nanmean(vals)), "std": float(np.nanstd(vals, ddof=1)) if len(vals) > 1 else 0.0}
    out = {"scores": scores, "seed_summary": seed_summary,
           "protocol": "251 test wells, target dh_m; see module docstring for definitions; aggregate rule min1 = plan reference, min3 = >=3 wells per cell"}
    if baseline:
        out["bootstrap_vs_" + baseline] = {n: paired_bootstrap(frames, n, baseline, n_boot) for n in frames if n != baseline}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", default=str(PROJECT / "backend" / "results" / "predictions_wells_v2.csv"))
    ap.add_argument("--models", default="")
    ap.add_argument("--baseline", default="trees_ens")
    ap.add_argument("--out", default=str(PROJECT / "reports" / "protocol_scores.json"))
    ap.add_argument("--boot", type=int, default=1000)
    a = ap.parse_args()
    models = [m for m in a.models.split(",") if m] or None
    frames, meta = build_frames(Path(a.pred), models)
    res = summarise(frames, a.baseline if a.baseline in frames else None, a.boot)
    res["mascon_assignment"] = {"rule": "0.5-degree GRACE cell containing the well -> mascon id from grace_karnataka.nc; only mascons 2,3,5,6,8,9 scored",
                                "wells_per_mascon": meta.mascon.fillna("excluded").value_counts().to_dict()}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=2)
    cols = ["pooled_nse", "pooled_kge_abs", "per_well_median_nse", "agg_district_min1", "agg_basin_min1", "agg_mascon_min1", "agg_state_min1"]
    print(f"{'model':28s}" + "".join(f"{c[:14]:>15s}" for c in cols))
    for n, s in res["scores"].items():
        if re.match(r".*_s\d+$", n):
            continue
        print(f"{n:28s}" + "".join(f"{s[c]:15.3f}" for c in cols))


if __name__ == "__main__":
    main()
