"""Site-calibrated ("semi-gauged") use of the telemetry network.

Two questions:

1. Where does the CGWB-only skill actually live in time?  The 6,351 test rows
   span 2013-2021; a single pooled number can hide a collapse in the recent
   period.
2. If a telemetry station sits next to a CGWB well and the well is read for a
   short warm-up, how good is the calibrated transfer?  This is *not* the
   ungauged protocol: it uses a few target labels, as a deployed system would.

Run: python3.13 src/analysis/telemetry_semigauged.py
Out: reports/telemetry/telemetry_semigauged.json
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

sys.path.insert(0, "src")
from analysis import telemetry_ungauged as U  # noqa: E402
from analysis.telemetry_transfer import attach_nearest, telemetry_monthly  # noqa: E402

OUT = "reports/telemetry"


def main():
    os.makedirs(OUT, exist_ok=True)
    dem = U.load_dem()
    sto = pd.read_csv(U.STATIONS)
    cg = U.cgwb_panel(sto)
    cg = U.add_static(cg, dem)
    cg = U.add_grace(cg)
    cg = U.add_power(cg)
    cg = U.calendar(cg)
    cg = cg[cg.month <= pd.Period("2022-04", freq="M")].reset_index(drop=True)
    cg = attach_nearest(cg, telemetry_monthly())

    tr = cg[cg.split == "train"].dropna(subset=U.FEATS)
    te = cg[cg.split == "test"].dropna(subset=U.FEATS)
    model = HistGradientBoostingRegressor(
        max_iter=400, learning_rate=0.04, max_leaf_nodes=31,
        min_samples_leaf=160, l2_regularization=1.0, random_state=0,
    ).fit(tr[U.FEATS], tr.y)
    te = te.assign(pred=model.predict(te[U.FEATS]))
    # NSE denominator: each station's own mean over the whole test period
    te["station_mean"] = te.groupby("station_code").y.transform("mean")

    def pooled(g):
        if len(g) < 20:
            return None
        return float(1 - ((g.y - g.pred) ** 2).sum()
                     / ((g.y - g.station_mean) ** 2).sum())

    te["year"] = te.month.dt.year
    by_year = {int(y): {"n": int(len(g)), "stations": int(g.station_code.nunique()),
                        "pooled_nse": pooled(g)}
               for y, g in te.groupby("year") if len(g) > 50}
    print("per-year:", json.dumps(by_year))

    # ---- signal check on the covered subset --------------------------------
    cov = te[(te.tel_km < 5) & te.tel_y.notna()]
    corr = float(cov.tel_y.corr(cov.y))
    within = cov.copy()
    within["ty"] = within.tel_y - within.groupby("station_code").tel_y.transform("mean")
    within["yy"] = within.y - within.station_mean
    corr_within = float(within.ty.corr(within.yy))
    print("covered test rows", len(cov), "corr(tel_y, y)", round(corr, 3),
          "| within-station corr", round(corr_within, 3))

    # ---- warm-up calibration ----------------------------------------------
    out = {"per_year_base": by_year,
           "covered_corr": {"n": int(len(cov)), "raw_corr": corr,
                            "within_station_corr": corr_within,
                            "within_implied_r2": corr_within ** 2}}

    results = []
    for k in (3, 4, 6):
        yy, pp, n_wells = [], [], 0
        for sid, g in cov.groupby("station_code"):
            g = g.sort_values("month")
            if len(g) < k + 4:
                continue
            cal, ev = g.iloc[:k], g.iloc[k:]
            slope, intercept = np.polyfit(cal.tel_y, cal.y, 1)
            yy.append(ev.y.values)
            pp.append(slope * ev.tel_y.values + intercept)
            n_wells += 1
        if not yy:
            continue
        y = np.concatenate(yy)
        p = np.concatenate(pp)
        sst = np.sum((y - y.mean()) ** 2)
        results.append({"warmup_rows": k, "wells": n_wells, "rows": int(len(y)),
                        "pooled_nse": float(1 - np.sum((y - p) ** 2) / sst),
                        "rmse": float(np.sqrt(np.mean((y - p) ** 2)))})
        print(results[-1])
    out["warmup_calibrated"] = results

    # ---- global slope + per-site level from the warm-up -------------------
    # The per-site slope is what the oracle fit exploits; here only the level is
    # learned from the warm-up and the slope is the pooled within-station slope
    # estimated on *training* wells that have a telemetry neighbour.
    trow = cg[(cg.split == "train") & (cg.tel_km < 5) & cg.tel_y.notna()].copy()
    trow["ty"] = trow.tel_y - trow.groupby("station_code").tel_y.transform("mean")
    trow["yy"] = trow.y - trow.groupby("station_code").y.transform("mean")
    beta = float(np.polyfit(trow.ty, trow.yy, 1)[0])
    print("train within-station slope beta =", round(beta, 3), "rows", len(trow))

    gres = []
    for k in (3, 4, 6):
        yy, pp, per_well = [], [], []
        for sid, g in cov.groupby("station_code"):
            g = g.sort_values("month")
            if len(g) < k + 4:
                continue
            cal, ev = g.iloc[:k], g.iloc[k:]
            offset = cal.y.mean() - beta * cal.tel_y.mean()
            p = beta * ev.tel_y.values + offset
            yy.append(ev.y.values)
            pp.append(p)
            per_well.append((sid, 1 - ((ev.y.values - p) ** 2).sum()
                             / ((ev.y.values - ev.y.mean()) ** 2).sum()))
        y = np.concatenate(yy); p = np.concatenate(pp)
        gres.append({"warmup_rows": k, "wells": len(per_well), "rows": int(len(y)),
                     "pooled_nse": float(1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2)),
                     "median_well_nse": float(np.median([q for _, q in per_well])),
                     "rmse": float(np.sqrt(np.mean((y - p) ** 2)))})
        print("global-slope", gres[-1])
    out["global_slope_warmup"] = gres
    out["train_within_slope"] = beta
    out["baseline_test_pooled"] = pooled(te)
    out["baseline_on_covered"] = pooled(te[te.tel_km < 5])
    with open(f"{OUT}/telemetry_semigauged.json", "w") as fh:
        json.dump(out, fh, indent=1)


if __name__ == "__main__":
    main()
