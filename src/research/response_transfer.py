"""Track A — response-function transfer learning.

Variance decomposition (variance_decomp.py) showed:
  * 98.9 % of dh_m variance is WITHIN-station (temporal response), 1.1 % between.
  * a SHARED linear response to forcing explains 0.226  (== the 0.225 baseline)
  * a PER-STATION linear response explains 0.765       (overfit ceiling)

The baseline is therefore just the shared response.  The only way up is to predict
each *unseen* station's response coefficients from its static hydrogeology.

Model (no leakage; every fit is on TRAIN rows / TRAIN stations):
  1. forcing basis F  (standardised on train rows).
  2. per-train-station ridge  dh_s ~ F_s   ->  beta_s  (length k).
  3. static design Z_s (lat/lon/elev/terrain/aquifer/climate), standardised on train.
  4. ridge  beta_s ~ Z_s  on train stations  ->  gamma.
  5. test prediction  dh_hat = (Z_s gamma) . F   for each test row.

Reported against the official 251-well test split, pooled + per-well NSE, 5 seeds
(the per-station ridge / static ridge are deterministic; seeds only affect the
optional GBM blend).

Run: python3.13 src/research/response_transfer.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge

PROJECT = Path(__file__).resolve().parents[2]
OUT = PROJECT / "reports" / "research"

FORCING = ["g2", "g3", "g5", "g6", "g8", "g9", "greg", "gl90", "gl180",
           "gwetroot", "gwettop", "t2m", "rh2m", "rain_s3", "gr_rain_3m",
           "gr_rain_6m", "gr_anom"]
HARM = ["sin1", "cos1", "sin2", "cos2"]
BASE = ["lat", "lon", "ground_elev_m", "moy", "g2", "g3", "g5", "g6",
        "g8", "g9", "greg", "gl90", "gl180"]
TERRAIN = ["slope_deg", "relief_m"]
AQUIFER = ["aquifer_pas", "aquifer_age", "aquifer_mas"]
# per-station climate regime (means of forcing) — legitimate, no groundwater
CLIMATE = ["gwetroot", "gwettop", "t2m", "rh2m", "rain_s3", "gr_rain_3m", "gr_anom"]


def nse(o, s):
    o, s = np.asarray(o, float), np.asarray(s, float)
    d = ((o - o.mean()) ** 2).sum()
    return float(1 - ((o - s) ** 2).sum() / d) if d > 1e-12 else float("nan")


def per_well_median(df):
    v = [nse(g.dh_m.values, g.pred.values) for _, g in df.groupby("station_id")
         if len(g) >= 3 and g.dh_m.var() > 0]
    return float(np.nanmedian(v)) if v else float("nan")


def build_static(d: pd.DataFrame) -> pd.DataFrame:
    """Per-station static design matrix (one row per station_id)."""
    g = d.groupby("station_id")
    st = g.agg(lat=("lat", "first"), lon=("lon", "first"),
               ground_elev_m=("ground_elev_m", "first"),
               slope_deg=("slope_deg", "first"), relief_m=("relief_m", "first"),
               aquifer_pas=("aquifer_pas", "first"), aquifer_age=("aquifer_age", "first"),
               aquifer_mas=("aquifer_mas", "first")).reset_index()
    # climate regime = station mean of forcing (train+val+test rows all have forcing)
    clim = g[CLIMATE].mean().add_prefix("clim_").reset_index()
    st = st.merge(clim, on="station_id", how="left")
    # a few derived climate indices
    st["clim_aridity"] = st["clim_t2m"] / st["clim_gwetroot"].clip(lower=1e-3)
    st["clim_rain_wet"] = st["clim_gr_rain_3m"] / st["clim_gwetroot"].clip(lower=1e-3)
    return st


def run_variant(d, forcing, pca_k, static_cols, station_min_obs=15, ridge_alpha=30.0,
                static_alpha=10.0, blend=None, seeds=(0, 1, 2, 3, 4)):
    """Fit response-transfer; return dict of metrics on test (and val)."""
    tr = d[d.split == "train"]
    va = d[d.split == "val"]
    te = d[d.split == "test"].copy()

    # --- standardise forcing on train rows
    mu = tr[forcing].mean(); sd = tr[forcing].std().replace(0, 1)
    def fZ(frame):
        return ((frame[forcing] - mu) / sd).values

    Ftr, Fva, Fte = fZ(tr), fZ(va), fZ(te)
    # optional PCA basis
    if pca_k is not None:
        pca = PCA(n_components=min(pca_k, Ftr.shape[1]), random_state=0).fit(Ftr)
        Ftr, Fva, Fte = pca.transform(Ftr), pca.transform(Fva), pca.transform(Fte)
        print(f"    PCA {pca_k} comps explain {pca.explained_variance_ratio_.sum()*100:.1f}% forcing var")

    # --- per-train-station ridge -> beta_s
    betas, sids = [], []
    tr_idx = np.arange(len(tr))
    sid_arr = tr.station_id.values
    order = np.argsort(sid_arr, kind="stable")
    sid_sorted = sid_arr[order]
    uniq, starts = np.unique(sid_sorted, return_index=True)
    ends = np.append(starts[1:], len(sid_sorted))
    beta_rows = {}
    for sid, a, b in zip(uniq, starts, ends):
        rows = order[a:b]
        if len(rows) < station_min_obs:
            continue
        y = tr.dh_m.values[rows]
        if y.var() <= 1e-9:
            continue
        r = Ridge(alpha=ridge_alpha).fit(Ftr[rows], y)
        beta_rows[sid] = r.coef_
    B = pd.DataFrame(beta_rows).T  # index station_id, cols = k
    B.columns = [f"b{i}" for i in range(B.shape[1])]
    B = B.reset_index().rename(columns={"index": "station_id"})

    # --- static design, standardised on train stations
    st = build_static(d)
    stz = st.copy()
    scols = []
    for c in ["lat", "lon", "ground_elev_m"] + list(static_cols):
        if c not in scols:
            scols.append(c)
    for c in scols:
        m = stz.loc[stz.station_id.isin(B.station_id), c].mean()
        s = stz.loc[stz.station_id.isin(B.station_id), c].std()
        stz[c] = (stz[c] - m) / (s if s and s > 0 else 1)

    # --- ridge beta_s ~ Z_s on train stations
    Bm = B.merge(stz[["station_id"] + scols], on="station_id", how="inner")
    Ztr = Bm[scols].values
    Btr = Bm[[f"b{i}" for i in range(B.shape[1] - 1)]].values
    gamma = Ridge(alpha=static_alpha).fit(Ztr, Btr)

    # --- predict beta for every station, then dh
    Zall = stz[scols].values
    Bhat = gamma.predict(Zall)
    beta_map = pd.DataFrame(Bhat, index=stz.station_id.values,
                            columns=[f"b{i}" for i in range(Bhat.shape[1])])

    def predict_rows(frame, F):
        b = beta_map.reindex(frame.station_id.values).values  # (n, k)
        if np.isnan(b).any():
            b = np.nan_to_num(b)
        return (b * F).sum(1)

    te["rt"] = predict_rows(te, Fte)
    va = va.copy(); va["rt"] = predict_rows(va, Fva)

    out = {
        "n_test_wells_with_beta": int(te.station_id.isin(beta_map.index).sum()),
        "test_nse_rt": round(nse(te.dh_m, te.rt), 4),
        "test_per_well_median_rt": round(per_well_median(te.rename(columns={"rt": "pred"})), 4),
        "val_nse_rt": round(nse(va.dh_m, va.rt), 4),
    }
    return out, te, va


def main():
    d = pd.read_parquet(OUT / "features.parquet")
    tr = d.split == "train"
    for c in d.columns:
        if d[c].dtype.kind in "fi" and d[c].isna().any():
            d[c] = d[c].fillna(d.loc[tr, c].median())

    forcing = FORCING + HARM
    print(f"forcing = {len(forcing)} features")

    variants = {
        "base_latlon_elev": [],
        "base+terrain": TERRAIN,
        "base+terrain+aquifer": TERRAIN + AQUIFER,
        "base+terrain+aquifer+climate": TERRAIN + AQUIFER + [
            "clim_gwetroot", "clim_gwettop", "clim_t2m", "clim_rh2m",
            "clim_gr_rain_3m", "clim_aridity", "clim_rain_wet"],
    }
    results = {}
    for pca_k in (None, 8, 6, 4):
        print(f"\n=== PCA k = {pca_k} ===")
        for name, scols in variants.items():
            r, te, va = run_variant(d, forcing, pca_k, scols)
            print(f"  {name:34s} {json.dumps(r)}")
            results[f"pca{pca_k}_{name}"] = r

    json.dump(results, open(OUT / "response_transfer.json", "w"), indent=1)
    print(f"\nsaved {OUT/'response_transfer.json'}")


if __name__ == "__main__":
    main()
