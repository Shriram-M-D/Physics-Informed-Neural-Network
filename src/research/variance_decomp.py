"""Variance decomposition of dh_m — the decisive Track A diagnostic.

dh_m is the anomaly vs each station's own 2013-2019 baseline, so the station mean
is ~0 by construction.  The pooled NSE denominator is the GLOBAL variance of dh_m.
We ask: of that global variance, how much is between-station (a level offset we
could interpolate spatially) vs within-station (a temporal response we must model
from forcing)?

If within-station dominates -> the win must come from a station-agnostic temporal
response function (forcing -> anomaly), NOT from spatial interpolation.

Also measures: how much of within-station variance a *shared* (pooled) linear
response to forcing explains vs a per-station response (the overfit ceiling).

Run: python3.13 src/research/variance_decomp.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parents[2]
OUT = PROJECT / "reports" / "research"

FORCING = ["g2", "g3", "g5", "g6", "g8", "g9", "greg", "gl90", "gl180",
           "gwetroot", "gwettop", "t2m", "rh2m", "rain_s3", "gr_rain_3m",
           "gr_rain_6m", "gr_anom"]
HARM = ["sin1", "cos1", "sin2", "cos2"]


def main():
    d = pd.read_parquet(OUT / "features.parquet")
    tr = d.split == "train"
    for c in d.columns:
        if d[c].dtype.kind in "fi" and d[c].isna().any():
            d[c] = d[c].fillna(d.loc[tr, c].median())

    y = d.dh_m.values
    gmean = y.mean()
    tot = ((y - gmean) ** 2).sum()

    # between-station: station means
    sm = d.groupby("station_id").dh_m.transform("mean").values
    between = ((sm - gmean) ** 2).sum()
    within = ((y - sm) ** 2).sum()
    print("=== variance decomposition of dh_m (all 39,052 rows) ===")
    print(f"  total SS            : {tot:12.1f}")
    print(f"  between-station SS  : {between:12.1f}  ({between/tot*100:5.1f}%)")
    print(f"  within-station SS   : {within:12.1f}  ({within/tot*100:5.1f}%)")
    print(f"  pooled NSE if you predict each station's own mean: {1-within/tot:.4f}")

    # Same split on the TEST wells only
    te = d[d.split == "test"]
    yte = te.dh_m.values
    gte = yte.mean()
    tott = ((yte - gte) ** 2).sum()
    smt = te.groupby("station_id").dh_m.transform("mean").values
    bt = ((smt - gte) ** 2).sum()
    wt = ((yte - smt) ** 2).sum()
    print("\n=== same, TEST wells only ===")
    print(f"  between-station SS  : {bt/tott*100:5.1f}%")
    print(f"  within-station SS   : {wt/tott*100:5.1f}%")
    print(f"  pooled NSE if you predict each test station's own mean: {1-wt/tott:.4f}")

    # pooled linear response to forcing (station-agnostic)
    from sklearn.linear_model import Ridge
    trd = d[d.split == "train"]
    for name, feats in (("forcing", FORCING), ("forcing+harm", FORCING + HARM)):
        r = Ridge(alpha=10.0).fit(trd[feats], trd.dh_m)
        # within-station R2: demean both by station
        pred = r.predict(d[feats])
        predm = pd.Series(pred, index=d.index).groupby(d.station_id).transform("mean")
        ym = pd.Series(y, index=d.index).groupby(d.station_id).transform("mean")
        predw = pred - predm.values
        yw = y - ym.values
        r2w = 1 - ((yw - predw) ** 2).sum() / (yw ** 2).sum()
        # per-station response ceiling: fit a separate ridge per station on train rows
        print(f"\n=== shared linear response ({name}) ===")
        print(f"  within-station R2 (demeaned) : {r2w:.4f}")

    # per-station response ceiling: how much within-station variance is linearly
    # explainable by forcing if each station got its OWN coefficients (overfit ceiling)
    from sklearn.linear_model import Ridge
    resid_ss = 0.0; base_ss = 0.0; nst = 0
    for sid, g in trd.groupby("station_id"):
        if len(g) < 20:
            continue
        X = g[FORCING + HARM].values; yy = g.dh_m.values
        r = Ridge(alpha=1.0).fit(X, yy)
        resid_ss += ((yy - r.predict(X)) ** 2).sum()
        base_ss += ((yy - yy.mean()) ** 2).sum()
        nst += 1
    print(f"\n=== per-station linear response ceiling (train wells, n={nst}) ===")
    print(f"  within-station R2 (per-station fit) : {1-resid_ss/base_ss:.4f}")
    print("  (this is the overfit ceiling; gap to the shared R2 above = station-specific overfit)")

    res = {
        "all": {"between_frac": between/tot, "within_frac": within/tot,
                "nse_station_mean": 1-within/tot},
        "test": {"between_frac": bt/tott, "within_frac": wt/tott,
                 "nse_station_mean": 1-wt/tott},
    }
    json.dump(res, open(OUT / "variance_decomp.json", "w"), indent=1)
    print(f"\nsaved {OUT/'variance_decomp.json'}")


if __name__ == "__main__":
    main()
