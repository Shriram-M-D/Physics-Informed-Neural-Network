"""
Suite J – Physics-informed evaluation metrics (P1..P8) for the R6 PirateNet-PINN.

Writes reports/physics_metrics.json for the validated run and enforces the pass rules that define "physically consistent":
  P1 PDE residual RMS < 1.0 (units of 0.1 mm/day), P5 monsoon/dry recharge ratio > 1.5, P6 Sy in [0.005, 0.05] with plausible mean,
  P7 temporal-anomaly NSE > 0.195 (the physics-consistent skill; computed with the independent helpers).
P2, P3, P4, P8 are reported (finite) so they appear in the evaluation statistics, but not used as pass/fail rules because there is no
published threshold for them; their values are in the report and the dashboard-facing JSON.
"""

from __future__ import annotations

import json

import numpy as np
import pytest
import torch

from conftest import REPORTS_DIR, per_station_distribution, target_denorm, target_truth

pytestmark = pytest.mark.physics


@pytest.fixture(scope="module")
def physics_metrics(loaded_target_model, dataset):
    model = loaded_target_model["model"].cpu()
    if not hasattr(model, "pde_terms"):
        pytest.skip("Physics metrics P1..P8 need an R6 model (pde_terms)")
    from physics.metrics import physics_report

    rep = physics_report(model, dataset)
    meta = loaded_target_model["meta"]
    te = dataset.wells_test
    with torch.no_grad():
        h = model(torch.tensor(te["lat_n"]).float(), torch.tensor(te["lon_n"]).float(), torch.tensor(te["t_norm"]).float())
        pred = target_denorm(dataset, model, h, meta).numpy()
    dist = per_station_distribution(target_truth(te, meta), pred, te["station_id"])
    rep["P7_temporal_anomaly_nse_pooled"] = dist["pooled_temporal_anomaly_nse"]
    rep["P7_temporal_anomaly_nse_median"] = dist["median_temporal_anomaly_nse"]
    out = {"run": loaded_target_model["run_dir"].name, "metrics": rep}
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(REPORTS_DIR / "physics_metrics.json", "w") as f:
        json.dump(out, f, indent=2)
    return rep


def test_all_physics_metrics_finite(physics_metrics):
    bad = {k: v for k, v in physics_metrics.items() if not np.isfinite(v)}
    assert not bad, bad


def test_P1_pde_residual_below_gate(physics_metrics):
    assert physics_metrics["P1_pde_rmse_nd"] < 1.0, physics_metrics["P1_pde_rmse_nd"]


def test_P5_recharge_monsoon_seasonality(physics_metrics):
    assert physics_metrics["P5_monsoon_over_dry_ratio"] > 1.5, physics_metrics["P5_monsoon_over_dry_ratio"]


def test_P6_specific_yield_plausible(physics_metrics):
    assert 0.005 <= physics_metrics["P6_sy_min"] and physics_metrics["P6_sy_max"] <= 0.05
    assert 0.008 < physics_metrics["P6_sy_mean"] < 0.045


def test_P7_physics_consistent_skill(physics_metrics):
    assert physics_metrics["P7_temporal_anomaly_nse_pooled"] > 0.195
    assert physics_metrics["P7_temporal_anomaly_nse_median"] > 0.195


def test_P3_P8_grace_consistency_is_reported_and_positive(physics_metrics):
    """GRACE consistency is a diagnostic: the storage curve should at least correlate positively with GWS."""
    assert physics_metrics["P3_corr_storage_vs_gws"] > 0.0
    assert physics_metrics["P3_eta_storage_amplification"] >= 1.0
