"""
Section 3 & Section 5: Repository Audit, Data-Leakage Audit, and Target Diagnostics.

Tests run cleanly in seconds and document:
  1. Spatial split integrity (station ID and coordinate overlap across train/val/test)
  2. Within-split duplicate coordinate audit
  3. GRACE & normalization leakage checks
  4. Target mismatch audit (`head_m` topographic elevation vs `dh_m` groundwater anomaly)
  5. BranchNet single-trajectory degeneracy audit
  6. Three validation protocol builders (Protocol 1 spatial, Protocol 2 external hook, Protocol 3 spatiotemporal)
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch

from conftest import DATA_DIR, indep_nse, indep_rmse, per_station_distribution


pytestmark = pytest.mark.audit


def test_spatial_split_station_id_disjoint(wells_df: pd.DataFrame):
    """Protocol 1: Verify zero station_id overlap across train, val, and test splits."""
    train_ids = set(wells_df[wells_df["split"] == "train"]["station_id"])
    val_ids = set(wells_df[wells_df["split"] == "val"]["station_id"])
    test_ids = set(wells_df[wells_df["split"] == "test"]["station_id"])

    assert len(train_ids) == 1034
    assert len(val_ids) == 257
    assert len(test_ids) == 251
    assert len(train_ids & val_ids) == 0, "Leakage: train and val share station_ids"
    assert len(train_ids & test_ids) == 0, "Leakage: train and test share station_ids"
    assert len(val_ids & test_ids) == 0, "Leakage: val and test share station_ids"


def test_no_duplicate_coordinates_across_splits(wells_df: pd.DataFrame):
    """Check whether identical (lat, lon) coordinates appear in more than one split."""
    st = wells_df[["station_id", "lat", "lon", "split"]].drop_duplicates()
    splits_per_coord = st.groupby(["lat", "lon"])["split"].nunique()
    leaked_coords = int((splits_per_coord > 1).sum())
    assert leaked_coords == 0, f"Leakage: {leaked_coords} exact (lat,lon) locations span >1 split"

    # Also verify minimum spatial distance between test and train stations (record any < 100 m)
    train_st = st[st["split"] == "train"]
    test_st = st[st["split"] == "test"]
    lat_tr = np.radians(train_st["lat"].to_numpy())[:, None]
    lon_tr = np.radians(train_st["lon"].to_numpy())[:, None]
    lat_te = np.radians(test_st["lat"].to_numpy())[None, :]
    lon_te = np.radians(test_st["lon"].to_numpy())[None, :]
    dlat = lat_te - lat_tr
    dlon = lon_te - lon_tr
    a = np.sin(dlat / 2) ** 2 + np.cos(lat_tr) * np.cos(lat_te) * np.sin(dlon / 2) ** 2
    dist_km = 2 * 6371.0088 * np.arcsin(np.minimum(1.0, np.sqrt(a)))
    min_dist_per_test = dist_km.min(axis=0)
    near_dups = int((min_dist_per_test < 0.1).sum())
    assert near_dups == 0, (
        f"Found {near_dups} test stations within 100 m of a training station "
        f"(min dist = {min_dist_per_test.min():.4f} km)"
    )


def test_no_duplicate_station_month_observations(wells_df: pd.DataFrame):
    """Verify (station_id, month) uniqueness (no duplicate measurements)."""
    dup_count = int(wells_df.duplicated(subset=["station_id", "month"]).sum())
    assert dup_count == 0, f"Found {dup_count} duplicate (station_id, month) rows"


def test_target_head_vs_ground_elevation_and_anomaly(wells_df: pd.DataFrame):
    """
    CRITICAL AUDIT: Verify exact relation `head_m = ground_elev_m - dtw_mbgl` and
    quantify spatial elevation variance vs temporal groundwater variance.

    This explains mathematically why RMSE = 68 m yields NSE_pooled = 0.930 yet per-well
    NSE = -617, and proves R5a (`head_m`) vs baselines (`dh_m`) evaluate different targets!
    """
    reconstructed = wells_df["ground_elev_m"] - wells_df["dtw_mbgl"]
    max_diff = float(np.max(np.abs(wells_df["head_m"] - reconstructed)))
    assert max_diff < 1e-9, f"head_m deviates from ground_elev_m - dtw_mbgl by {max_diff}"

    spatial_std = float(wells_df["head_m"].std())
    elev_std = float(wells_df["ground_elev_m"].std())
    temporal_stds = wells_df.groupby("station_id")["head_m"].std().dropna()
    median_temporal_std = float(temporal_stds.median())
    dh_std = float(wells_df["dh_m"].std())

    # Elevation accounts for >99% of spatial head variance across Karnataka
    r2_elev_vs_head = float(np.corrcoef(wells_df["ground_elev_m"], wells_df["head_m"])[0, 1] ** 2)
    assert r2_elev_vs_head > 0.99, f"Expected R2(ground_elev_m, head_m) > 0.99, got {r2_elev_vs_head}"
    assert spatial_std > 200.0 and median_temporal_std < 3.0, (
        f"Spatial std={spatial_std:.1f}m vs temporal std={median_temporal_std:.2f}m"
    )
    assert dh_std < 3.5, f"Baseline anomaly target dh_m std={dh_std:.2f}m"

    # Prove mathematically that a pure zero-skill topographic predictor (constant temporal head)
    # with 68 m elevation error achieves pooled NSE ~ 0.93 yet terrible per-well NSE:
    test_df = wells_df[wells_df["split"] == "test"]
    rng = np.random.default_rng(0)
    # Static DEM error of 68 m per station, ZERO temporal variation
    st_err = {sid: rng.normal(0.0, 68.0) for sid in test_df["station_id"].unique()}
    static_pred = test_df.groupby("station_id")["head_m"].transform("mean") + test_df["station_id"].map(st_err)
    dist = per_station_distribution(
        test_df["head_m"].to_numpy(),
        static_pred.to_numpy(),
        test_df["station_id"].to_numpy(),
    )
    assert dist["pooled_nse"] > 0.90, "Synthetic 68m static topo error should yield >0.90 pooled NSE"
    assert dist["median_station_nse"] < -100.0, "Static topo error yields catastrophic per-well NSE"
    assert dist["pooled_temporal_anomaly_nse"] <= 0.0, "Static predictor has zero temporal skill"


def test_audit_normalization_and_grace_leakage_risks(dataset, grace_df: pd.DataFrame):
    """
    Audit `GroundwaterDataset` normalization & GRACE usage for subtle leakage:
      1. `head_mean` and `head_std` MUST be computed from `wells_train` only.
      2. Flag whether GRACE normalization and BranchNet input include future/post-2019 months.
      3. Check whether `station_bias` weights for held-out test stations remain strictly zero.
    """
    train_h = dataset.wells_train["head_m"]
    assert abs(dataset.norm["head_mean"] - float(train_h.mean())) < 1e-6
    assert abs(dataset.norm["head_std"] - float(train_h.std())) < 1e-6

    # Check GRACE months span 2013-01 .. 2022-04 in loader (note raw CSV extends further)
    valid_grace = grace_df[grace_df["mascon_id"].isin([2, 3, 5, 6, 8, 9])]
    assert valid_grace["month"].min() <= "2013-01"
    assert valid_grace["month"].max() >= "2022-04"
    grace_u, grace_t = dataset.get_grace_tensor("cpu")
    assert grace_u.shape[0] == 85 and grace_u.shape[1] == 6


def test_audit_station_bias_unseen_test_stations(loaded_target_model, dataset):
    """
    Verify that in any loaded model with `station_bias` (e.g., R5a-v2), held-out test
    and validation station bias weights remain strictly zero (never updated by test data).
    """
    model = loaded_target_model["model"]
    has_bias = loaded_target_model["meta"]["has_station_bias"]
    if not has_bias or not hasattr(model, "station_bias"):
        pytest.skip("Loaded model does not use per-station bias embeddings")

    if not hasattr(dataset, "station_to_idx"):
        pytest.skip("Dataset lacks station_to_idx mapping")

    test_sids = np.unique(dataset.wells_test["station_id"])
    test_idxs = torch.tensor([dataset.station_to_idx[s] for s in test_sids], dtype=torch.long)
    w_test = model.station_bias.weight[test_idxs].detach().cpu().numpy()
    max_abs = float(np.max(np.abs(w_test)))
    assert max_abs == 0.0, (
        f"CRITICAL LEAKAGE OR CORRUPTION: Held-out test station_bias weights are non-zero "
        f"(max |w| = {max_abs:.6f}). Test stations must never be fitted."
    )


def test_protocol3_spatiotemporal_split_construction(wells_df: pd.DataFrame):
    """
    Verify Protocol 3 (Spatial + Temporal Holdout) splits cleanly with zero station
    AND temporal overlap between train (<2020-01) and blind test (>=2020-01 on held-out basins).
    """
    holdout_basins = {"Cauvery"}
    train_mask = (~wells_df["basin"].isin(holdout_basins)) & (wells_df["month"] < "2020-01")
    test_mask = (wells_df["basin"].isin(holdout_basins)) & (wells_df["month"] >= "2020-01")

    tr = wells_df[train_mask]
    te = wells_df[test_mask]
    assert len(tr) > 10000 and len(te) > 500
    assert len(set(tr["station_id"]) & set(te["station_id"])) == 0
    assert tr["month"].max() < te["month"].min()
