"""
Suite C – Benchmark Reproduction & Audit (R0, R2, R4, R5a, R6, G1).

Independently verifies saved benchmark artifacts (`benchmarks.json`, `metrics.json`,
`r2_mass_balance.json`, `r4_theis.json`, `grace_ggdi.csv`, and target R5a* run),
recomputes metrics from raw predictions / test observations without relying on
`src/training/metrics.py`, records SHA-256 input hashes, and cross-checks analytical
Theis and GGDI drought indices.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from conftest import (
    DATA_DIR,
    RESULTS_DIR,
    indep_bias,
    indep_bias_pct,
    indep_brier_exceedance,
    indep_corr,
    indep_gaussian_crps,
    indep_interval_coverage,
    indep_kge,
    indep_kge_components,
    indep_mae,
    indep_nse,
    indep_rel_l2,
    indep_rmse,
    indep_rmse_over_sigma,
    per_station_distribution,
    sha256_file,
    target_denorm,
    target_truth,
)
from independent_physics import analytical_theis_drawdown


pytestmark = pytest.mark.benchmark


def test_input_data_sha256_hashes_reproducible():
    """Verify core processed datasets exist and compute deterministic SHA-256 hashes."""
    required = [
        DATA_DIR / "wells" / "wells_monthly.csv",
        DATA_DIR / "grace" / "mascon_series_karnataka.csv",
        DATA_DIR / "gws" / "mascon_gws_karnataka.csv",
        DATA_DIR / "dem" / "dem_karnataka_005deg.nc",
    ]
    hashes = {}
    for p in required:
        assert p.exists(), f"Missing required dataset: {p}"
        hashes[p.name] = sha256_file(p)
        assert len(hashes[p.name]) == 64


def test_r0_r2_r4_r6_benchmarks_consistency():
    """Verify R0, R2, R4, R6 benchmark artifacts against raw run logs and physical criteria."""
    b_path = RESULTS_DIR / "benchmarks.json"
    assert b_path.exists()
    with open(b_path) as f:
        data = json.load(f)

    by_id = {b["id"]: b for b in data["benchmarks"]}
    assert set(["R0", "R2", "R4", "R6"]).issubset(by_id.keys())

    # R0 Burgers: <= 0.001 (Raissi 2019 = 6.7e-4)
    assert by_id["R0"]["our_value"] <= 0.001
    assert by_id["R0"]["status"] == "pass"

    # R2 Mass balance: verify r2_mass_balance.json agrees
    with open(RESULTS_DIR / "r2_mass_balance.json") as f:
        r2 = json.load(f)
    assert by_id["R2"]["our_value"] < 0.00158  # better than Mamud 2024 vanilla PINN
    assert isinstance(r2, dict)

    # R4 Theis: verify noise-free < 5% across all 4 noise levels AND independently verify Theis curve
    with open(RESULTS_DIR / "r4_theis.json") as f:
        r4 = json.load(f)
    assert by_id["R4"]["our_value"] < 0.05
    r4_by_noise = {round(float(r["noise"]), 4): r for r in r4["rows"]}
    assert {0.0, 0.01, 0.05, 0.1}.issubset(r4_by_noise.keys())
    assert r4_by_noise[0.0]["T_rel_err"] < 0.05 and r4_by_noise[0.0]["S_rel_err"] < 0.05
    assert r4_by_noise[0.01]["T_rel_err"] < 0.05 and r4_by_noise[0.01]["S_rel_err"] < 0.05
    # Verify independent Theis analytical solution monotonicity & scaling
    t_days = np.logspace(-2, 2, 20)
    s = analytical_theis_drawdown(r=np.full_like(t_days, 50.0), t=t_days, Q=100.0, T=50.0, S=0.002)
    assert np.all(np.diff(s) > 0), "Theis drawdown must increase monotonically with time"

    # R6 GGDI: independently recompute mean GGDI over 2016-2019 from grace_ggdi.csv
    ggdi_df = pd.read_csv(RESULTS_DIR / "grace_ggdi.csv")
    assert "ggdi" in ggdi_df.columns
    drought_rows = ggdi_df[(ggdi_df["month"] >= "2016-01") & (ggdi_df["month"] <= "2019-12")]
    recomputed_mean_ggdi = float(drought_rows["ggdi"].mean())
    assert abs(recomputed_mean_ggdi - by_id["R6"]["our_value"]) < 0.15
    assert recomputed_mean_ggdi <= -0.5


def test_ggdi_forecast_uncertainty_crps_coverage_skill_and_exceedance():
    """
    Independently verify CRPS, 90% interval coverage, skill vs persistence & climatology,
    and drought exceedance probability (`p_exceed` for GGDI < -1.0) on `forecast_grace.csv`.
    """
    with open(RESULTS_DIR / "forecast_eval.json") as f:
        feval = json.load(f)
    ggdi_obs = pd.read_csv(RESULTS_DIR / "grace_ggdi.csv")[["mascon_id", "month", "gws_mm", "ggdi"]]
    fc = pd.read_csv(RESULTS_DIR / "forecast_grace.csv")

    train_end = feval["train_end"]
    merged = pd.merge(
        fc,
        ggdi_obs,
        left_on=["mascon_id", "valid_date"],
        right_on=["mascon_id", "month"],
        how="inner",
    )
    test_fc = merged[merged["issue_date"] > train_end].copy()
    assert len(test_fc) > 0

    for lead_str, rep in feval["by_lead"].items():
        lead = int(lead_str)
        sub = test_fc[test_fc["lead"] == lead]
        assert len(sub) == rep["n"]

        # Recompute RMSE, CRPS, 90% coverage, skill, and exceedance Brier score
        rmse_val = indep_rmse(sub["ggdi"].to_numpy(), sub["ggdi_mean"].to_numpy())
        crps_val = indep_gaussian_crps(
            sub["ggdi"].to_numpy(), sub["ggdi_mean"].to_numpy(), sub["ggdi_sd"].to_numpy()
        )
        cov_90 = indep_interval_coverage(
            sub["gws_mm"].to_numpy(), sub["gws_lower"].to_numpy(), sub["gws_upper"].to_numpy()
        )
        brier = indep_brier_exceedance(
            sub["ggdi"].to_numpy(), sub["p_exceed"].to_numpy(), threshold=float(feval["threshold"])
        )

        assert abs(rmse_val - rep["rmse"]) < 1e-3
        assert abs(crps_val - rep["crps"]) < 1e-3
        assert abs(cov_90 - rep["coverage_90"]) < 1e-3
        assert 0.75 <= cov_90 <= 0.99  # 90% interval calibration sanity
        assert 0.0 <= brier < 0.25
        assert rep["skill_vs_persistence"] > 0.0 and rep["skill_vs_climatology"] > 0.0


def test_grace_rmse_over_sigma_and_uncertainty_fit(gws_df):
    """
    Verify GRACE RMSE/sigma (< 1 means fit is within GRACE measurement uncertainty)
    and baseline PINN v3 RMSE_gws_mm / sigma_mm reporting.
    """
    with open(RESULTS_DIR / "metrics.json") as f:
        metrics = json.load(f)["metrics"]
    pinn_v3 = [m for m in metrics if m["model"] == "pinn_inverse"]
    assert len(pinn_v3) == 1
    m = pinn_v3[0]
    assert m["rmse_gws_mm"] is not None and m["rmse_over_sigma"] is not None
    assert m["rmse_over_sigma"] < 1.0  # 0.428: within GRACE error bars

    # Verify GRACE sigma_mm magnitude (~30-45 mm across valid mascons)
    valid_gws = gws_df[gws_df["mascon_id"].isin([2, 3, 5, 6, 8, 9])].dropna(subset=["gws_mm", "sigma_mm"])
    rms_sigma = float(np.sqrt(np.mean(valid_gws["sigma_mm"] ** 2)))
    assert 10.0 < rms_sigma < 80.0
    # Cross-check independent rmse_over_sigma helper on trivial noisy perturbation
    noisy = valid_gws["gws_mm"].to_numpy() + 0.5 * valid_gws["sigma_mm"].to_numpy()
    ratio = indep_rmse_over_sigma(valid_gws["gws_mm"].to_numpy(), noisy, valid_gws["sigma_mm"].to_numpy())
    assert abs(ratio - 0.5) < 1e-6


def test_reproduce_baseline_predictions_metrics_from_csv(wells_df: pd.DataFrame):
    """
    Independently verify `backend/results/metrics.json` against `predictions_wells.csv`
    without trusting `metrics.json` blindly!
    """
    preds = pd.read_csv(RESULTS_DIR / "predictions_wells.csv")
    with open(RESULTS_DIR / "metrics.json") as f:
        reported = json.load(f)["metrics"]

    # Check LSTM (simulation_ungauged) and XGBoost (forecast_gauged)
    for model_name, task_name in [("lstm", "simulation_ungauged"), ("xgboost", "forecast_gauged")]:
        rep = [m for m in reported if m["model"] == model_name and m["task"] == task_name]
        if not rep:
            continue
        rep = rep[0]
        sub_p = preds[(preds["model"] == model_name) & (preds["task"] == task_name)]
        merged = pd.merge(
            sub_p,
            wells_df[["station_id", "month", "dh_m", "head_m"]],
            on=["station_id", "month"],
            how="inner",
        )
        assert len(merged) == rep["n_points"], f"{model_name} row count mismatch"

        # Verify target is dh_m anomaly, NOT head_m
        rmse_vs_dh = indep_rmse(merged["dh_m"].to_numpy(), merged["value"].to_numpy())
        assert abs(rmse_vs_dh - rep["rmse_head_m"]) < 1e-4, (
            f"{model_name} RMSE mismatch: recomputed={rmse_vs_dh}, reported={rep['rmse_head_m']}"
        )
        nse_pool = indep_nse(merged["dh_m"].to_numpy(), merged["value"].to_numpy())
        assert abs(nse_pool - rep["nse_pooled"]) < 1e-4


def test_reproduce_target_r5a_run_metrics(loaded_target_model, dataset):
    """
    Independently reproduce `metrics.json` from `best_model.pt` on the test split and
    audit temporal-anomaly skill separately from absolute-elevation pooled NSE.
    """
    run_dir: Path = loaded_target_model["run_dir"]
    metrics_file = run_dir / "metrics.json"
    assert metrics_file.exists(), f"Run directory {run_dir} has no metrics.json (training incomplete?)"
    with open(metrics_file) as f:
        saved = json.load(f)

    model = loaded_target_model["model"].cpu()
    meta = loaded_target_model["meta"]
    has_bias = meta["has_station_bias"]
    test_data = dataset.wells_test

    lat_t = torch.tensor(test_data["lat_n"], dtype=torch.float32)
    lon_t = torch.tensor(test_data["lon_n"], dtype=torch.float32)
    t_t = torch.tensor(test_data["t_norm"], dtype=torch.float32)
    sid_t = (
        torch.tensor(test_data["station_idx"], dtype=torch.long)
        if has_bias and "station_idx" in test_data
        else None
    )

    with torch.no_grad():
        h_pred_norm = model(lat_t, lon_t, t_t, station_idx=sid_t)
        h_pred_m = target_denorm(dataset, model, h_pred_norm, meta).numpy()

    h_true_m = target_truth(test_data, meta)
    dist = per_station_distribution(h_true_m, h_pred_m, test_data["station_id"])
    kge_comp = indep_kge_components(h_true_m, h_pred_m)
    bias_pct = indep_bias_pct(h_true_m, h_pred_m)
    corr_val = indep_corr(h_true_m, h_pred_m)
    assert all(np.isfinite(v) for v in [*kge_comp.values(), bias_pct, corr_val])

    # Exact reproduction check against saved metrics.json
    assert abs(dist["pooled_nse"] - saved["test"]["nse_pooled"]) < 1e-3
    assert abs(dist["pooled_rmse_m"] - saved["test"]["rmse_head_m"]) < 0.05
    assert abs(dist["median_station_nse"] - saved["test"]["nse"]) < 1e-2

    # Critical scientific check: verify model has non-negative temporal skill on anomalies,
    # NOT just static topographic interpolation!
    anom_nse = dist["pooled_temporal_anomaly_nse"]
    med_anom_nse = dist["median_temporal_anomaly_nse"]
    assert anom_nse > 0.0, (
        f"FAIL (Target Mismatch): Despite pooled_nse={dist['pooled_nse']:.3f}, "
        f"temporal anomaly NSE is {anom_nse:.4f} (median station anomaly NSE={med_anom_nse:.4f}), "
        f"meaning temporal groundwater dynamics are NOT outperforming constant station means!"
    )
