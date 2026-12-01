"""Track B — semi-gauged prediction with explicit monitoring radii.

Semi-gauged = the TARGET well is unobserved, but nearby wells are monitored.  We use
same-month (and lagged) observations of *other* wells within radius r as auxiliaries,
via inverse-distance weighting.

Two protocols, reported separately:

  strict   auxiliaries come from TRAIN wells only, for BOTH train rows (leave-one-
           station-out) and test rows.  No test/val observation is ever used.
           -> honest operational result for an existing train monitoring network.

  inregion auxiliaries for TEST rows come from ALL other wells (the in-region
           monitoring network, including other test-block wells).  The model is still
           TRAINED only on train rows with train-well auxiliaries (no test obs enter
           training).  This is the mission's semi-gauged allowance: predict an
           unmonitored well from its monitored neighbours.  Upper-bound-ish.

Coverage is reported because the test blocks are spatially isolated from train wells
(test->train median 18 km), so small radii have almost no legitimate coverage.

Run: python3.13 src/research/track_b_semigauged.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from sklearn.ensemble import HistGradientBoostingRegressor

PROJECT = Path(__file__).resolve().parents[2]
OUT = PROJECT / "reports" / "research"

BASE = ["lat", "lon", "ground_elev_m", "moy", "g2", "g3", "g5", "g6",
        "g8", "g9", "greg", "gl90", "gl180"]
NB = ["nb_dh", "nb_dh_l1", "nb_n", "nb_dist"]


def nse(o, s):
    o, s = np.asarray(o, float), np.asarray(s, float)
    d = ((o - o.mean()) ** 2).sum()
    return float(1 - ((o - s) ** 2).sum() / d) if d > 1e-12 else float("nan")


def per_well_median(df):
    v = [nse(g.dh_m.values, g.pred.values) for _, g in df.groupby("station_id")
         if len(g) >= 3 and g.dh_m.var() > 0]
    return float(np.nanmedian(v)) if v else float("nan")


def add_neighbour_features(d: pd.DataFrame, radius_km: float, k: int = 3,
                           test_pool: str = "strict") -> pd.DataFrame:
    """Add nb_dh / nb_dh_l1 / nb_n / nb_dist.

    train rows : pool = TRAIN wells, leave-one-station-out.
    test rows  : pool = TRAIN wells ('strict') or ALL wells except self ('inregion').
    val rows   : pool = TRAIN wells (diagnostic only).
    """
    lat0 = d.lat.mean()

    def pr(lon, lat):
        return lon * 111.32 * np.cos(np.radians(lat0)), lat * 110.57

    d = d.copy()
    for c in NB:
        d[c] = np.nan
    d["nb_n"] = 0.0

    months = sorted(d.month.unique())
    prev = {m: months[i - 1] if i > 0 else None for i, m in enumerate(months)}

    tr = d[d.split == "train"]
    by_month_tr = {m: g for m, g in tr.groupby("month")}
    # for inregion, also index val/test wells per month
    all_by_month = {m: g for m, g in d.groupby("month")}

    def idw_for_targets(targets, pool, month_key):
        """pool: DataFrame of candidate wells with dh_m; returns (nb_dh, nb_n, nb_dist)."""
        if pool is None or len(pool) == 0:
            return np.full(len(targets), np.nan), np.zeros(len(targets)), np.full(len(targets), np.nan)
        px, py = pr(pool.lon.values, pool.lat.values)
        tree = cKDTree(np.column_stack([px, py]))
        qx, qy = pr(targets.lon.values, targets.lat.values)
        kk = min(k, len(pool))
        dist, idx = tree.query(np.column_stack([qx, qy]), k=kk,
                               distance_upper_bound=radius_km)
        if kk == 1:
            dist, idx = dist[:, None], idx[:, None]
        ok = np.isfinite(dist)
        # exclude self for train targets: self sits at distance 0
        sid_pool = pool.station_id.values
        for j, sid in enumerate(targets.station_id.values):
            if sid in set(sid_pool) and ok[j, 0] and dist[j, 0] < 1e-6:
                ok[j, 0] = False
                dist[j, 0] = np.inf
        w = np.where(ok, 1.0 / np.maximum(dist, 1.0) ** 2, 0.0)
        vals = np.where(ok, pool.dh_m.values[np.where(ok, idx, 0)], 0.0)
        num = (w * vals).sum(1)
        den = w.sum(1)
        nb = np.where(den > 0, num / np.maximum(den, 1e-9), np.nan)
        n = ok.sum(1).astype(float)
        mind = np.where(ok, dist, np.nan)
        mind = np.nanmin(np.where(ok, dist, np.nan), axis=1)
        return nb, n, mind

    for m in months:
        tr_m = by_month_tr.get(m)
        prev_m = prev[m]
        tr_prev = by_month_tr.get(prev_m) if prev_m else None

        # ---- train targets: LOO within train
        if tr_m is not None and len(tr_m):
            nb, n, mind = idw_for_targets(tr_m, tr_m, m)
            d.loc[tr_m.index, "nb_dh"] = nb
            d.loc[tr_m.index, "nb_n"] = n
            d.loc[tr_m.index, "nb_dist"] = mind
            if tr_prev is not None:
                nbp, _, _ = idw_for_targets(tr_m, tr_prev, prev_m)
                d.loc[tr_m.index, "nb_dh_l1"] = nbp

        # ---- val targets: pool = train
        va_m = d[(d.split == "val") & (d.month == m)]
        if len(va_m) and tr_m is not None:
            nb, n, mind = idw_for_targets(va_m, tr_m, m)
            d.loc[va_m.index, "nb_dh"] = nb
            d.loc[va_m.index, "nb_n"] = n
            d.loc[va_m.index, "nb_dist"] = mind
            if tr_prev is not None:
                nbp, _, _ = idw_for_targets(va_m, tr_prev, prev_m)
                d.loc[va_m.index, "nb_dh_l1"] = nbp

        # ---- test targets
        te_m = d[(d.split == "test") & (d.month == m)]
        if len(te_m):
            if test_pool == "strict":
                pool_m, pool_prev = tr_m, tr_prev
            else:  # inregion: all wells that month except the target itself (handled by LOO at d=0)
                pool_m = all_by_month.get(m)
                pool_prev = all_by_month.get(prev_m) if prev_m else None
            if pool_m is not None:
                nb, n, mind = idw_for_targets(te_m, pool_m, m)
                d.loc[te_m.index, "nb_dh"] = nb
                d.loc[te_m.index, "nb_n"] = n
                d.loc[te_m.index, "nb_dist"] = mind
            if pool_prev is not None:
                nbp, _, _ = idw_for_targets(te_m, pool_prev, prev_m)
                d.loc[te_m.index, "nb_dh_l1"] = nbp
    return d


def impute_nb(d: pd.DataFrame) -> pd.DataFrame:
    """No-median imputation for neighbours: missing -> 0 level, sentinel distance."""
    d = d.copy()
    d["nb_dh"] = d["nb_dh"].fillna(0.0)
    d["nb_dh_l1"] = d["nb_dh_l1"].fillna(0.0)
    d["nb_dist"] = d["nb_dist"].fillna(999.0)
    d["nb_n"] = d["nb_n"].fillna(0.0)
    return d


def run(d, feats, tag, seeds=(0, 1, 2, 3, 4)):
    tr = d[d.split == "train"]; te = d[d.split == "test"].copy()
    preds = []
    for s in seeds:
        m = HistGradientBoostingRegressor(
            max_iter=800, learning_rate=0.03, max_depth=6,
            l2_regularization=10.0, min_samples_leaf=40, random_state=s)
        m.fit(tr[feats], tr.dh_m)
        preds.append(m.predict(te[feats]))
    te["pred"] = np.mean(preds, 0)
    covered = te.nb_n.gt(0) if "nb_n" in te else pd.Series(False, index=te.index)
    res = {"pooled_nse": round(nse(te.dh_m, te.pred), 4),
           "per_well_median_nse": round(per_well_median(te), 4),
           "rmse": round(float(np.sqrt(np.mean((te.dh_m - te.pred) ** 2))), 4),
           "coverage_rows": round(float(covered.mean()), 3),
           "nse_covered_only": round(nse(te.dh_m[covered], te.pred[covered]), 4) if covered.sum() > 20 else None}
    print(f"{tag:34s} {json.dumps(res)}", flush=True)
    return res


def main():
    d0 = pd.read_parquet(OUT / "features.parquet")
    tr = d0.split == "train"
    for c in d0.columns:
        if d0[c].dtype.kind in "fi" and d0[c].isna().any():
            d0[c] = d0[c].fillna(d0.loc[tr, c].median())

    results = {}
    # Track A reference
    results["trackA_baseline"] = run(d0, BASE, "Track A (no neighbours)")

    for protocol in ("strict", "inregion"):
        for r in (2, 5, 10, 20, 50):
            dn = add_neighbour_features(d0, r, k=3, test_pool=protocol)
            dn = impute_nb(dn)
            results[f"{protocol}_{r}km"] = run(
                dn, BASE + NB, f"Track B {protocol} r={r}km")
    json.dump(results, open(OUT / "track_b_semigauged.json", "w"), indent=1)
    print(f"\nsaved {OUT/'track_b_semigauged.json'}")


if __name__ == "__main__":
    main()
