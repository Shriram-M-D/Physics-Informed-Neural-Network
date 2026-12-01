"""Diagnostic: how much legitimate semi-gauged coverage do TEST wells have?

Track B strict = auxiliary observations come from TRAIN wells only (never test/val).
The oracle ceiling (full_network.py) counts *any* co-located well, including other
test wells in the same held-out block.  This script measures the gap.

Also measures the "within-block auxiliary" scenario: inside each test spatial block,
if we are allowed to observe a small number of wells, how well can we transfer to
the rest?

Run: python3.13 src/research/track_b_coverage.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

PROJECT = Path(__file__).resolve().parents[2]
OUT = PROJECT / "reports" / "research"


def project(lat, lon, lat0):
    return lon * 111.32 * np.cos(np.radians(lat0)), lat * 110.57


def main():
    d = pd.read_parquet(OUT / "features.parquet")
    lat0 = d.lat.mean()

    # station-level table
    st = d.groupby("station_id").agg(lat=("lat", "first"), lon=("lon", "first"),
                                     split=("split", "first")).reset_index()
    tr = st[st.split == "train"].reset_index(drop=True)
    va = st[st.split == "val"].reset_index(drop=True)
    te = st[st.split == "test"].reset_index(drop=True)
    tx, ty = project(tr.lat.values, tr.lon.values, lat0)
    vx, vy = project(va.lat.values, va.lon.values, lat0)
    ex, ey = project(te.lat.values, te.lon.values, lat0)

    # distance from each test well to nearest TRAIN well
    ttree = cKDTree(np.column_stack([tx, ty]))
    dtr, _ = ttree.query(np.column_stack([ex, ey]), k=1)
    # to nearest VAL well
    vtree = cKDTree(np.column_stack([vx, vy]))
    dva, _ = vtree.query(np.column_stack([ex, ey]), k=1)
    # to nearest OTHER test well (same block)
    etree = cKDTree(np.column_stack([ex, ey]))
    dte, _ = etree.query(np.column_stack([ex, ey]), k=2)
    dte = dte[:, 1]

    print("=== distance from each TEST well to nearest TRAIN well (km) ===")
    for q in (10, 25, 50, 75, 90):
        print(f"  p{q:02d} = {np.percentile(dtr, q):6.2f}")
    print("  min/median/max = %.2f / %.2f / %.2f" % (dtr.min(), np.median(dtr), dtr.max()))

    print("\n=== TEST well coverage by TRAIN wells (fraction of 251 wells) ===")
    cov_train = {r: float((dtr <= r).mean()) for r in (2, 5, 10, 20, 30, 50)}
    for r, v in cov_train.items():
        print(f"  within {r:2d} km : {v*100:5.1f}%")

    print("\n=== TEST well coverage by nearest VAL well ===")
    for r in (2, 5, 10, 20):
        print(f"  within {r:2d} km : {float((dva <= r).mean())*100:5.1f}%")

    print("\n=== nearest OTHER TEST well (same held-out block) ===")
    for q in (10, 25, 50, 75, 90):
        print(f"  p{q:02d} = {np.percentile(dte, q):6.2f} km")
    print("  fraction with another test well within:")
    for r in (2, 5, 10, 20):
        print(f"    {r:2d} km : {float((dte <= r).mean())*100:5.1f}%")

    # ---- within-block auxiliary scenario ----
    # Cluster test wells into blocks by single-linkage at 5 km; for each block, if we
    # observe ONE well (the "monitoring station"), how close are the rest?
    print("\n=== within-test-block auxiliary (single-linkage 5 km blocks) ===")
    from scipy.sparse.csgraph import connected_components
    from scipy.sparse import csr_matrix
    pairs = etree.query_pairs(r=5.0, output_type="ndarray")
    n = len(te)
    if len(pairs):
        adj = csr_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n))
        ncomp, labels = connected_components(adj, directed=False)
    else:
        labels = np.arange(n)
        ncomp = n
    sizes = pd.Series(labels).value_counts()
    print(f"  {ncomp} blocks, sizes: median {sizes.median():.0f}, max {sizes.max()}")
    print(f"  blocks with >1 well: {int((sizes > 1).sum())} covering {int(sizes[sizes>1].sum())} wells")

    res = {
        "test_to_train_km": {"p10": float(np.percentile(dtr, 10)),
                             "p25": float(np.percentile(dtr, 25)),
                             "median": float(np.median(dtr)),
                             "p75": float(np.percentile(dtr, 75)),
                             "p90": float(np.percentile(dtr, 90))},
        "test_coverage_by_train": cov_train,
        "test_coverage_by_val": {r: float((dva <= r).mean()) for r in (2, 5, 10, 20)},
        "test_to_test_km": {"p10": float(np.percentile(dte, 10)),
                            "median": float(np.median(dte))},
        "test_coverage_by_other_test": {r: float((dte <= r).mean()) for r in (2, 5, 10, 20)},
        "blocks_5km": {"n": int(ncomp), "median_size": float(sizes.median()),
                       "max_size": int(sizes.max())},
    }
    json.dump(res, open(OUT / "track_b_coverage.json", "w"), indent=1)
    print(f"\nsaved {OUT/'track_b_coverage.json'}")


if __name__ == "__main__":
    main()
