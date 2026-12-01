"""
Master Validation & Report/Visualization Runner for the Main Coding Agent.

Usage once training finishes:
  /opt/homebrew/Caskroom/miniforge/base/bin/python3.13 tests/run_full_validation.py --latest
  # Or target a specific run directory:
  /opt/homebrew/Caskroom/miniforge/base/bin/python3.13 tests/run_full_validation.py --run-dir backend/runs/20261130-221827_r5a_deeponet_pinn

Generates:
  - reports/test_results.json
  - reports/metrics.csv
  - reports/experiment_config.yaml
  - reports/dataset_manifest.json
  - reports/external_dataset_inventory.md
  - reports/figures/*.png (diagnostic visualizations)
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

# Avoid writable ~/.matplotlib warning inside sandbox/headless runs
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib_cache")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import yaml

TESTS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = TESTS_DIR.parent
sys.path.insert(0, str(TESTS_DIR))
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from conftest import (
    DATA_DIR,
    EXTERNAL_DATA_DIR,
    REPORTS_DIR,
    RESULTS_DIR,
    indep_bias,
    indep_bias_pct,
    indep_corr,
    indep_kge,
    indep_kge_components,
    indep_mae,
    indep_nse,
    indep_rel_l2,
    indep_rmse,
    indep_rmse_over_sigma,
    load_deeponet_from_run,
    per_station_distribution,
    resolve_target_run_dir,
    sha256_file,
    target_denorm,
    target_truth,
)
from data.loader import GroundwaterDataset
from external_data_utils import DATASET_CATALOG, scan_external_directory
from independent_physics import (
    TwinDomain,
    recharge_pumping_identifiability_svd,
    solve_2d_boussinesq_fv,
)
from test_suite_d_synthetic_twin import _generate_synthetic_twin, _invert_net_balance_linear


def run_pytest_suite(run_dir: Path, fast: bool = False) -> dict:
    cmd = [sys.executable, "-m", "pytest", str(TESTS_DIR), f"--run-dir={run_dir}", "-v",
           f"--junitxml={REPORTS_DIR / 'junit.xml'}"]
    if fast:
        cmd.append("--fast")
    proc = subprocess.run(cmd, cwd=str(PROJECT_ROOT), capture_output=True, text=True)
    return {
        "returncode": proc.returncode,
        "stdout": proc.stdout,
        "stderr": proc.stderr,
    }


def write_dataset_manifest_and_inventory(wells_df: pd.DataFrame) -> dict:
    core_files = [
        DATA_DIR / "wells" / "wells_monthly.csv",
        DATA_DIR / "wells" / "stations.csv",
        DATA_DIR / "grace" / "mascon_series_karnataka.csv",
        DATA_DIR / "grace" / "mascons_karnataka.csv",
        DATA_DIR / "gws" / "mascon_gws_karnataka.csv",
        DATA_DIR / "dem" / "dem_karnataka_005deg.nc",
    ]
    manifest = {
        "generated_at": datetime.now().isoformat(),
        "core_datasets": {
            str(p.relative_to(PROJECT_ROOT)): {
                "exists": p.exists(),
                "size_bytes": p.stat().st_size if p.exists() else None,
                "sha256": sha256_file(p) if p.exists() else None,
            }
            for p in core_files
        },
        "wells_summary": {
            "n_rows": int(len(wells_df)),
            "n_stations": int(wells_df["station_id"].nunique()),
            "n_unique_coords": int(wells_df[["lat", "lon"]].drop_duplicates().shape[0]),
            "splits": wells_df.groupby("split")["station_id"].nunique().to_dict(),
            "sources": wells_df[["station_id", "source"]].drop_duplicates()["source"].value_counts().to_dict(),
        },
        "external_datasets": scan_external_directory(EXTERNAL_DATA_DIR),
    }

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(REPORTS_DIR / "dataset_manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)

    lines = [
        "# External Dataset Inventory",
        f"> Generated: {manifest['generated_at']}",
        "",
        "| Key | Provider | Official URL | Status | Overlap Note |",
        "|---|---|---|---|---|",
    ]
    for k, v in manifest["external_datasets"].items():
        m = v["metadata"]
        lines.append(f"| `{k}` | {m['provider']} | {m['url']} | **{v['status']}** | {m['notes']} |")
    with open(REPORTS_DIR / "external_dataset_inventory.md", "w") as f:
        f.write("\n".join(lines) + "\n")

    return manifest


def evaluate_and_plot(run_dir: Path) -> dict:
    fig_dir = REPORTS_DIR / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    ds = GroundwaterDataset(device="cpu")
    grace_u, grace_t = ds.get_grace_tensor("cpu")
    model, raw_cfg, meta = load_deeponet_from_run(
        run_dir, n_mascons=int(grace_u.shape[1]), n_grace_months=int(grace_u.shape[0])
    )
    with torch.no_grad():
        model.encode_branch(grace_u)

    te = ds.wells_test
    sid_t = (
        torch.tensor(te["station_idx"], dtype=torch.long)
        if meta["has_station_bias"] and "station_idx" in te
        else None
    )
    with torch.no_grad():
        y_pred = target_denorm(
            ds,
            model,
            model(
                torch.tensor(te["lat_n"], dtype=torch.float32),
                torch.tensor(te["lon_n"], dtype=torch.float32),
                torch.tensor(te["t_norm"], dtype=torch.float32),
                station_idx=sid_t,
            ),
            meta,
        ).numpy()
    y_true = target_truth(te, meta)
    tgt_label = "dh_m (anomaly m)" if meta.get("target") == "dh_m" else "head_m (m a.s.l.)"
    dist = per_station_distribution(y_true, y_pred, te["station_id"])
    st_df = pd.DataFrame(dist["station_rows"])

    # Export YAML config
    with open(REPORTS_DIR / "experiment_config.yaml", "w") as f:
        yaml.safe_dump({"validated_run_dir": str(run_dir), "run_config": raw_cfg, "model_meta": meta}, f)

    # Export metrics.csv combining target run + saved baselines
    kge_c = indep_kge_components(y_true, y_pred)
    rows = [
        {
            "model": raw_cfg.get("name", run_dir.name),
            "target": tgt_label,
            "pooled_nse": dist["pooled_nse"],
            "median_station_nse": dist["median_station_nse"],
            "pooled_temporal_anomaly_nse": dist["pooled_temporal_anomaly_nse"],
            "median_temporal_anomaly_nse": dist["median_temporal_anomaly_nse"],
            "pooled_rmse_m": dist["pooled_rmse_m"],
            "pooled_temporal_anomaly_rmse_m": dist["pooled_temporal_anomaly_rmse_m"],
            "kge": kge_c["kge"],
            "kge_r": kge_c["r"],
            "kge_alpha": kge_c["alpha"],
            "kge_beta": kge_c["beta"],
            "bias_m": indep_bias(y_true, y_pred),
            "bias_pct": indep_bias_pct(y_true, y_pred),
            "corr": indep_corr(y_true, y_pred),
        }
    ]
    if (RESULTS_DIR / "metrics.json").exists():
        with open(RESULTS_DIR / "metrics.json") as f:
            for m in json.load(f)["metrics"]:
                if m.get("task") == "simulation_ungauged":
                    rows.append(
                        {
                            "model": m["model"],
                            "target": "dh_m (anomaly m)",
                            "pooled_nse": m.get("nse_pooled"),
                            "median_station_nse": m.get("nse"),
                            "pooled_temporal_anomaly_nse": m.get("nse_pooled"),
                            "median_temporal_anomaly_nse": m.get("nse"),
                            "pooled_rmse_m": m.get("rmse_head_m"),
                            "pooled_temporal_anomaly_rmse_m": m.get("rmse_head_m"),
                            "kge": m.get("kge"),
                            "bias_m": None,
                            "corr": None,
                        }
                    )
    pd.DataFrame(rows).to_csv(REPORTS_DIR / "metrics.csv", index=False)

    # 1. Observed vs Predicted scatter
    plt.figure(figsize=(6, 5))
    plt.scatter(y_true, y_pred, s=4, alpha=0.35)
    lims = [min(y_true.min(), y_pred.min()), max(y_true.max(), y_pred.max())]
    plt.plot(lims, lims, "r--", lw=1.5, label="1:1 line")
    plt.xlabel(f"Observed {tgt_label}")
    plt.ylabel(f"Predicted {tgt_label}")
    plt.title(f"{run_dir.name}: Pooled NSE={dist['pooled_nse']:.3f}, RMSE={dist['pooled_rmse_m']:.1f}m")
    plt.legend()
    plt.tight_layout()
    plt.savefig(fig_dir / "01_observed_vs_predicted_head.png", dpi=150)
    plt.close()

    # 2. Station-level temporal anomaly NSE distribution
    plt.figure(figsize=(6, 4))
    clipped = np.clip(st_df["temporal_anomaly_nse"].dropna(), -5.0, 1.0)
    plt.hist(clipped, bins=30, edgecolor="black", alpha=0.8)
    plt.axvline(0.0, color="red", linestyle="--", label="Zero-skill baseline")
    plt.xlabel("Per-Station Temporal Anomaly NSE (clipped at -5)")
    plt.ylabel("Number of Test Stations")
    plt.title(f"Station Temporal Anomaly NSE (Median={dist['median_temporal_anomaly_nse']:.3f})")
    plt.legend()
    plt.tight_layout()
    plt.savefig(fig_dir / "02_station_temporal_anomaly_nse_hist.png", dpi=150)
    plt.close()

    # 3. Spatial error map
    te_coords = (
        pd.DataFrame({"station_id": te["station_id"], "lat": te["lat"], "lon": te["lon"]})
        .drop_duplicates()
        .merge(st_df, on="station_id")
    )
    plt.figure(figsize=(6, 6))
    sc = plt.scatter(te_coords["lon"], te_coords["lat"], c=np.clip(te_coords["rmse_m"], 0, 200), cmap="viridis", s=18)
    plt.colorbar(sc, label="Station RMSE (m, clipped at 200m)")
    plt.xlabel("Longitude")
    plt.ylabel("Latitude")
    plt.title("Spatial Test Error Map (251 Held-out Stations)")
    plt.tight_layout()
    plt.savefig(fig_dir / "03_spatial_error_map.png", dpi=150)
    plt.close()

    # 4. Training convergence if losses.json exists
    if (run_dir / "losses.json").exists():
        with open(run_dir / "losses.json") as f:
            losses = pd.DataFrame(json.load(f))
        if not losses.empty:
            fig, ax1 = plt.subplots(figsize=(7, 4))
            ax1.plot(losses["iter"], losses["wells"], label="Wells MSE (norm)")
            ax1.plot(losses["iter"], losses["pde"], label="PDE loss (unclamped, non-dimensional)")
            ax1.set_xlabel("Iteration")
            ax1.set_ylabel("Loss")
            ax1.legend(loc="upper left")
            if "val_nse" in losses.columns:
                ax2 = ax1.twinx()
                ax2.plot(losses["iter"], losses["val_nse"], color="green", linestyle="--", label="Val Pooled NSE")
                ax2.set_ylabel("Val Pooled NSE")
            plt.title(f"Training & PDE Convergence: {run_dir.name}")
            plt.tight_layout()
            plt.savefig(fig_dir / "04_loss_and_pde_convergence.png", dpi=150)
            plt.close()

    # 5. Synthetic twin error vs noise + SVD spectrum
    dom, sim, rain_series, true_cr, true_cp, true_sy, _ = _generate_synthetic_twin(seed=1)
    h_clean = np.mean(sim["h"], axis=(1, 2))
    noises = [0.0, 0.25, 0.5, 1.0, 2.0]
    cr_med, cp_med = [], []
    for nm in noises:
        ec, ep = [], []
        for s in range(15):
            rng = np.random.default_rng(s)
            h_obs = h_clean + rng.normal(0.0, nm / np.sqrt(30.0), size=h_clean.shape)
            c_r, c_p = _invert_net_balance_linear(sim["times_days"], h_obs, rain_series, true_sy)
            ec.append(abs(c_r - true_cr) / true_cr * 100.0)
            ep.append(abs(c_p - true_cp) / true_cp * 100.0)
        cr_med.append(float(np.median(ec)))
        cp_med.append(float(np.median(ep)))

    plt.figure(figsize=(6, 4))
    plt.plot(noises, cr_med, "o-", label="Recharge (cr) median rel. err %")
    plt.plot(noises, cp_med, "s-", label="Pumping (cp) median rel. err %")
    plt.xlabel("Well Measurement Noise Sigma (m)")
    plt.ylabel("Relative Recovery Error (%)")
    plt.title("Synthetic Twin (30 wells): Recovery Error vs Noise")
    plt.legend()
    plt.tight_layout()
    plt.savefig(fig_dir / "05_synthetic_twin_noise_sweep.png", dpi=150)
    plt.close()

    svd = recharge_pumping_identifiability_svd(sim["times_days"][:-1], rain_series)
    plt.figure(figsize=(5, 3.5))
    plt.bar(range(len(svd["singular_values_normalized"])), svd["singular_values_normalized"])
    plt.yscale("log")
    plt.xlabel("Singular Mode Index")
    plt.ylabel("Normalized Singular Value")
    plt.title(f"Recharge/Pumping Design SVD (cond={svd['condition_number']:.1f})")
    plt.tight_layout()
    plt.savefig(fig_dir / "06_identifiability_svd.png", dpi=150)
    plt.close()

    return {
        "run_dir": str(run_dir),
        "test_summary": {k: v for k, v in dist.items() if k != "station_rows"},
        "synthetic_twin_noise_sweep": dict(zip([str(n) for n in noises], list(zip(cr_med, cp_med)))),
        "svd_identifiability": svd,
    }


def main():
    parser = argparse.ArgumentParser(description="Run full research-grade validation suite.")
    parser.add_argument("--run-dir", default=None, help="Specific backend/runs/<id> directory")
    parser.add_argument("--latest", action="store_true", help="Pick latest non-smoke R5* run")
    parser.add_argument("--fast", action="store_true", help="Skip slow tests")
    args = parser.parse_args()

    if args.run_dir:
        os.environ["PINN_RUN_DIR"] = args.run_dir
    if args.latest:
        os.environ["PINN_USE_LATEST"] = "1"
    run_dir = resolve_target_run_dir(None)
    print(f"[validate] Target run: {run_dir}")

    wells_df = pd.read_csv(DATA_DIR / "wells" / "wells_monthly.csv")
    manifest = write_dataset_manifest_and_inventory(wells_df)
    summary = evaluate_and_plot(run_dir)
    pytest_out = run_pytest_suite(run_dir, fast=args.fast)

    results = {
        "generated_at": datetime.now().isoformat(),
        "run_dir": str(run_dir),
        "pytest_returncode": pytest_out["returncode"],
        "summary": summary,
        "manifest_core_count": len(manifest["core_datasets"]),
        "pytest_stdout_tail": pytest_out["stdout"].splitlines()[-40:],
    }
    with open(REPORTS_DIR / "test_results.json", "w") as f:
        json.dump(results, f, indent=2)

    print(pytest_out["stdout"])
    if pytest_out["stderr"]:
        print(pytest_out["stderr"], file=sys.stderr)
    print(f"[validate] Reports written to: {REPORTS_DIR}")
    sys.exit(pytest_out["returncode"])


if __name__ == "__main__":
    main()
