"""
Suite I – Acceptance gate for the R6 PirateNet-PINN (project hand-over criteria).

All numbers are recomputed from the checkpoint with the independent metric helpers in conftest.py
(never from the trainer's own metrics.py). Applies to any run whose config declares target = dh_m.
The frozen R5a baseline (target = head_m) is expected to FAIL this gate – that is the point.

Criteria (simulation_ungauged, 251 spatially held-out stations, target dh_m):
  - pooled_temporal_anomaly_nse  > 0.195
  - median_temporal_anomaly_nse  > 0.195
  - pooled RMSE                  < 2.328 m          (LSTM reference)
  - raw-protocol (benchmark) scores beat LSTM: median-station NSE > 0.1945, pooled NSE > 0.1853,
    KGE > -0.7839 and RMSE < 2.3276 m
  - recharge is monsoon-seasonal (Jun-Sep mean > Feb-May mean), Sy plausible, PDE gradient NOT clamped
  - multi-seed: mean over seeds of the temporal-anomaly NSEs exceeds the thresholds (reports/r6_multiseed.json)
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from conftest import (
    REPORTS_DIR,
    RUNS_DIR,
    indep_kge,
    indep_nse,
    indep_rmse,
    per_station_distribution,
    target_denorm,
    target_truth,
)

pytestmark = pytest.mark.benchmark

LSTM = {"nse": 0.1945, "nse_pooled": 0.1853, "kge": -0.7839, "rmse": 2.3276}
ANOM_THRESH = 0.195
RMSE_THRESH = 2.328


def _require_dh_target(loaded_target_model):
    meta = loaded_target_model["meta"]
    assert meta.get("target") == "dh_m", (
        f"Run {loaded_target_model['run_dir'].name} predicts '{meta.get('target')}', not the dh_m anomaly "
        f"that the LSTM/XGBoost baselines are scored on -> apples-to-oranges, gate FAILS by definition."
    )
    return meta


def _predict_test(loaded_target_model, dataset):
    model = loaded_target_model["model"].cpu()
    meta = loaded_target_model["meta"]
    te = dataset.wells_test
    with torch.no_grad():
        h = model(
            torch.tensor(te["lat_n"], dtype=torch.float32),
            torch.tensor(te["lon_n"], dtype=torch.float32),
            torch.tensor(te["t_norm"], dtype=torch.float32),
        )
        return target_denorm(dataset, model, h, meta).numpy(), target_truth(te, meta), te["station_id"]


def test_temporal_anomaly_skill_beats_lstm_threshold(loaded_target_model, dataset):
    _require_dh_target(loaded_target_model)
    pred, obs, sid = _predict_test(loaded_target_model, dataset)
    dist = per_station_distribution(obs, pred, sid)
    assert dist["n_stations"] == 251
    assert dist["pooled_temporal_anomaly_nse"] > ANOM_THRESH, dist["pooled_temporal_anomaly_nse"]
    assert dist["median_temporal_anomaly_nse"] > ANOM_THRESH, dist["median_temporal_anomaly_nse"]
    assert dist["pooled_rmse_m"] < RMSE_THRESH, dist["pooled_rmse_m"]


def test_raw_benchmark_protocol_beats_lstm_on_all_four_metrics(loaded_target_model, dataset):
    """Same protocol as backend/results/metrics.json: per-station median NSE & KGE, pooled NSE, pooled RMSE on dh_m."""
    _require_dh_target(loaded_target_model)
    pred, obs, sid = _predict_test(loaded_target_model, dataset)
    kges = [indep_kge(obs[sid == s], pred[sid == s]) for s in np.unique(sid)]
    dist = per_station_distribution(obs, pred, sid)
    got = {
        "nse": dist["median_station_nse"],
        "nse_pooled": dist["pooled_nse"],
        "kge": float(np.nanmedian(kges)),
        "rmse": dist["pooled_rmse_m"],
    }
    assert got["nse"] > LSTM["nse"], got
    assert got["nse_pooled"] > LSTM["nse_pooled"], got
    assert got["kge"] > LSTM["kge"], got
    assert got["rmse"] < LSTM["rmse"], got


def test_sy_plausible_and_recharge_is_monsoon_seasonal(loaded_target_model):
    model = loaded_target_model["model"].cpu()
    if not hasattr(model, "pde_terms"):
        pytest.skip("Not an R6 model")
    g = torch.linspace(0.15, 0.85, 8)
    LAT, LON = torch.meshgrid(g, g, indexing="ij")
    lat, lon = LAT.reshape(-1), LON.reshape(-1)
    t_max = float(model.g_t_max_days)

    def mean_cr(doys):
        vals = []
        for yr in (2015, 2016, 2017, 2018):
            for doy in doys:
                t = torch.full_like(lat, ((yr - 2013) * 365.25 + doy) / t_max)
                with torch.no_grad():
                    sy, cr, cp = model.params(lat, lon, t)
                vals.append(float(cr.mean()))
        return float(np.mean(vals))

    monsoon = mean_cr([165, 195, 225, 255])      # Jun-Sep
    dry = mean_cr([45, 75, 105, 135])            # Feb-May
    with torch.no_grad():
        sy, _, _ = model.params(lat, lon, torch.full_like(lat, 0.5))
    assert 0.005 <= float(sy.min()) and float(sy.max()) <= 0.05
    assert 0.008 < float(sy.mean()) < 0.045, float(sy.mean())
    assert monsoon > 1.5 * dry, f"recharge not monsoon-seasonal: monsoon={monsoon:.4f} dry={dry:.4f} mm/day"


def test_pde_loss_gradient_is_never_clamped(loaded_target_model):
    """Regression test for audit finding 5: physics gradients must be non-zero even when the residual is large."""
    model = loaded_target_model["model"].cpu()
    if not hasattr(model, "pde_terms"):
        pytest.skip("Not an R6 model")
    torch.manual_seed(3)
    lat, lon, t = torch.rand(256) * 0.8 + 0.1, torch.rand(256) * 0.8 + 0.1, torch.rand(256)
    model.zero_grad()
    res, _, _, _ = model.compute_pde_residual(lat, lon, t)
    loss = (res ** 2).mean() * 1e6            # force a hugely "saturated" loss
    loss.backward()
    gn = sum(float(p.grad.norm()) for p in model.parameters() if p.grad is not None)
    assert np.isfinite(gn) and gn > 0.0
    model.zero_grad()


def test_normalisation_and_geometry_use_train_only_and_metric_scales(loaded_target_model, dataset):
    model = loaded_target_model["model"].cpu()
    if not hasattr(model, "pde_terms"):
        pytest.skip("Not an R6 model")
    assert abs(float(model.g_dh_mean) - float(np.mean(dataset.wells_train["dh_m"]))) < 1e-5
    assert abs(float(model.g_dh_std) - float(np.std(dataset.wells_train["dh_m"], ddof=1))) < 1e-3
    # metric (anisotropy-free) geometry: zonal span carries the cos(latitude) factor
    ratio = float(model.g_lat_span_m) / float(model.g_lon_span_m)
    assert 1.4 < ratio < 1.6, ratio


def test_multi_seed_statistical_validation_report():
    path = REPORTS_DIR / "r6_multiseed.json"
    if not path.exists():
        pytest.skip("reports/r6_multiseed.json not generated yet (python src/training/ensemble_eval.py)")
    rep = json.load(open(path))
    assert rep["n_seeds"] >= 3
    s = rep["per_seed_summary"]
    assert s["pooled_temporal_anomaly_nse"]["mean"] > ANOM_THRESH
    assert s["median_temporal_anomaly_nse"]["mean"] > ANOM_THRESH
    assert s["rmse"]["mean"] < RMSE_THRESH
    assert rep["ensemble"]["pooled_temporal_anomaly_nse"] > ANOM_THRESH
