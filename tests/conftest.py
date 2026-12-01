"""
Shared pytest fixtures and independent model/metric helpers.

Supports auditing BOTH:
  - The frozen R5a baseline (`backend/runs/20261130-221827_r5a_deeponet_pinn`)
  - Any newly trained model run passed via `--run-dir`, `PINN_RUN_DIR`, or `--latest`

Crucially, metric calculations and checkpoint inspection here are implemented
independently of `src/training/metrics.py` so bugs in project code cannot hide.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Dict, Optional, Tuple

from scipy.special import erf
import numpy as np
import pandas as pd
import pytest
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
BACKEND_DIR = PROJECT_ROOT / "backend"
RUNS_DIR = BACKEND_DIR / "runs"
DATA_DIR = BACKEND_DIR / "data" / "processed"
RESULTS_DIR = BACKEND_DIR / "results"
REPORTS_DIR = PROJECT_ROOT / "reports"
EXTERNAL_DATA_DIR = DATA_DIR.parent / "external"
DEFAULT_BASELINE_RUN = RUNS_DIR / "20261130-221827_r5a_deeponet_pinn"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--run-dir",
        action="store",
        default=None,
        help="Path to a training run directory under backend/runs/ to validate.",
    )
    parser.addoption(
        "--latest",
        action="store_true",
        default=False,
        help="Automatically select the newest R5* run directory containing best_model.pt.",
    )
    parser.addoption(
        "--fast",
        action="store_true",
        default=False,
        help="Skip slow multi-seed / retraining tests.",
    )


def pytest_configure(config: pytest.Config) -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (REPORTS_DIR / "figures").mkdir(parents=True, exist_ok=True)


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    if config.getoption("--fast"):
        skip_slow = pytest.mark.skip(reason="Skipped in --fast mode")
        for item in items:
            if "slow" in item.keywords:
                item.add_marker(skip_slow)


def resolve_target_run_dir(config: Optional[pytest.Config] = None) -> Path:
    """Resolve which run directory to validate (explicit, env var, --latest, or frozen R5a)."""
    explicit = None
    use_latest = False
    if config is not None:
        explicit = config.getoption("--run-dir")
        use_latest = config.getoption("--latest")
    explicit = explicit or os.environ.get("PINN_RUN_DIR")

    if explicit:
        p = Path(explicit)
        if not p.is_absolute():
            p = PROJECT_ROOT / p
        return p

    if use_latest or os.environ.get("PINN_USE_LATEST") == "1":
        # A run picked by VALIDATION score (never by test score) can be pinned in backend/runs/CURRENT_BEST.txt
        marker = RUNS_DIR / "CURRENT_BEST.txt"
        if marker.exists():
            pinned = RUNS_DIR / marker.read_text().strip()
            if (pinned / "best_model.pt").exists() and (pinned / "metrics.json").exists():
                return pinned
        candidates = sorted(
            [
                d
                for d in RUNS_DIR.iterdir()
                if d.is_dir()
                and ("_r5" in d.name or "_r6" in d.name)
                and "smoke" not in d.name
                and "abl" not in d.name
                and "forecast" not in d.name
                and "oof" not in d.name
                and "synth" not in d.name
                and "tune" not in d.name
                and (d / "best_model.pt").exists()
                and (d / "metrics.json").exists()
            ],
            key=lambda p: p.name,
        )
        if candidates:
            return candidates[-1]

    return DEFAULT_BASELINE_RUN


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


# ── Independent evaluation metrics (never call src/training/metrics.py) ────────

def indep_nse(obs: np.ndarray, sim: np.ndarray) -> float:
    obs = np.asarray(obs, dtype=np.float64).ravel()
    sim = np.asarray(sim, dtype=np.float64).ravel()
    mask = np.isfinite(obs) & np.isfinite(sim)
    obs, sim = obs[mask], sim[mask]
    if obs.size == 0:
        return float("nan")
    denom = float(np.sum((obs - np.mean(obs)) ** 2))
    if denom <= 1e-12:
        return float("nan")
    return float(1.0 - np.sum((obs - sim) ** 2) / denom)


def indep_kge(obs: np.ndarray, sim: np.ndarray) -> float:
    obs = np.asarray(obs, dtype=np.float64).ravel()
    sim = np.asarray(sim, dtype=np.float64).ravel()
    mask = np.isfinite(obs) & np.isfinite(sim)
    obs, sim = obs[mask], sim[mask]
    if obs.size < 2:
        return float("nan")
    std_o, std_s = float(np.std(obs)), float(np.std(sim))
    mean_o, mean_s = float(np.mean(obs)), float(np.mean(sim))
    if std_o <= 1e-12 or std_s <= 1e-12 or abs(mean_o) <= 1e-12:
        return float("nan")
    r = float(np.corrcoef(obs, sim)[0, 1])
    alpha = std_s / std_o
    beta = mean_s / mean_o
    return float(1.0 - np.sqrt((r - 1.0) ** 2 + (alpha - 1.0) ** 2 + (beta - 1.0) ** 2))


def indep_rmse(obs: np.ndarray, sim: np.ndarray) -> float:
    obs = np.asarray(obs, dtype=np.float64).ravel()
    sim = np.asarray(sim, dtype=np.float64).ravel()
    mask = np.isfinite(obs) & np.isfinite(sim)
    return float(np.sqrt(np.mean((obs[mask] - sim[mask]) ** 2)))


def indep_mae(obs: np.ndarray, sim: np.ndarray) -> float:
    obs = np.asarray(obs, dtype=np.float64).ravel()
    sim = np.asarray(sim, dtype=np.float64).ravel()
    mask = np.isfinite(obs) & np.isfinite(sim)
    return float(np.mean(np.abs(obs[mask] - sim[mask])))


def indep_bias(obs: np.ndarray, sim: np.ndarray) -> float:
    obs = np.asarray(obs, dtype=np.float64).ravel()
    sim = np.asarray(sim, dtype=np.float64).ravel()
    mask = np.isfinite(obs) & np.isfinite(sim)
    return float(np.mean(sim[mask] - obs[mask]))


def indep_corr(obs: np.ndarray, sim: np.ndarray) -> float:
    obs = np.asarray(obs, dtype=np.float64).ravel()
    sim = np.asarray(sim, dtype=np.float64).ravel()
    mask = np.isfinite(obs) & np.isfinite(sim)
    obs, sim = obs[mask], sim[mask]
    if obs.size < 2 or np.std(obs) <= 1e-12 or np.std(sim) <= 1e-12:
        return float("nan")
    return float(np.corrcoef(obs, sim)[0, 1])


def indep_kge_components(obs: np.ndarray, sim: np.ndarray) -> Dict[str, float]:
    """Return KGE along with its 3 components: r (correlation), alpha (variability), beta (bias)."""
    obs = np.asarray(obs, dtype=np.float64).ravel()
    sim = np.asarray(sim, dtype=np.float64).ravel()
    mask = np.isfinite(obs) & np.isfinite(sim)
    obs, sim = obs[mask], sim[mask]
    if obs.size < 2 or np.std(obs) <= 1e-12 or np.std(sim) <= 1e-12 or abs(np.mean(obs)) <= 1e-12:
        return {"kge": float("nan"), "r": float("nan"), "alpha": float("nan"), "beta": float("nan")}
    r = float(np.corrcoef(obs, sim)[0, 1])
    alpha = float(np.std(sim) / np.std(obs))
    beta = float(np.mean(sim) / np.mean(obs))
    kge_val = float(1.0 - np.sqrt((r - 1.0) ** 2 + (alpha - 1.0) ** 2 + (beta - 1.0) ** 2))
    return {"kge": kge_val, "r": r, "alpha": alpha, "beta": beta}


def indep_bias_pct(obs: np.ndarray, sim: np.ndarray) -> float:
    """Percent bias: 100 * mean(sim - obs) / mean(|obs|)."""
    obs = np.asarray(obs, dtype=np.float64).ravel()
    sim = np.asarray(sim, dtype=np.float64).ravel()
    mask = np.isfinite(obs) & np.isfinite(sim)
    obs, sim = obs[mask], sim[mask]
    denom = float(np.mean(np.abs(obs)))
    if denom <= 1e-12:
        return float("nan")
    return float(100.0 * np.mean(sim - obs) / denom)


def indep_rel_l2(truth: np.ndarray, guess: np.ndarray) -> float:
    """Relative L2 error: ||guess - truth||_2 / ||truth||_2."""
    t = np.asarray(truth, dtype=np.float64).ravel()
    g = np.asarray(guess, dtype=np.float64).ravel()
    mask = np.isfinite(t) & np.isfinite(g)
    t, g = t[mask], g[mask]
    denom = float(np.linalg.norm(t))
    if denom <= 1e-12:
        return float("nan")
    return float(np.linalg.norm(g - t) / denom)


def indep_rmse_over_sigma(obs: np.ndarray, sim: np.ndarray, sigma: np.ndarray) -> float:
    """Error relative to measurement uncertainty sigma: RMSE(obs, sim) / rms(sigma)."""
    o = np.asarray(obs, dtype=np.float64).ravel()
    s = np.asarray(sim, dtype=np.float64).ravel()
    sig = np.asarray(sigma, dtype=np.float64).ravel()
    mask = np.isfinite(o) & np.isfinite(s) & np.isfinite(sig) & (sig > 1e-12)
    if not np.any(mask):
        return float("nan")
    err_rms = float(np.sqrt(np.mean((o[mask] - s[mask]) ** 2)))
    sig_rms = float(np.sqrt(np.mean(sig[mask] ** 2)))
    return float(err_rms / sig_rms)


def indep_gaussian_crps(y: np.ndarray, mu: np.ndarray, sd: np.ndarray) -> float:
    """Closed-form Continuous Ranked Probability Score for Gaussian predictive N(mu, sd^2)."""
    y = np.asarray(y, dtype=np.float64).ravel()
    mu = np.asarray(mu, dtype=np.float64).ravel()
    sd = np.asarray(sd, dtype=np.float64).ravel()
    mask = np.isfinite(y) & np.isfinite(mu) & np.isfinite(sd) & (sd > 1e-12)
    y, mu, sd = y[mask], mu[mask], sd[mask]
    z = (y - mu) / sd
    phi = np.exp(-0.5 * z**2) / np.sqrt(2.0 * np.pi)
    Phi = 0.5 * (1.0 + erf(z / np.sqrt(2.0)))
    crps = sd * (z * (2.0 * Phi - 1.0) + 2.0 * phi - 1.0 / np.sqrt(np.pi))
    return float(np.mean(crps))


def indep_interval_coverage(y: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> float:
    """Empirical coverage fraction of prediction interval [lower, upper]."""
    y = np.asarray(y, dtype=np.float64).ravel()
    lo = np.asarray(lower, dtype=np.float64).ravel()
    hi = np.asarray(upper, dtype=np.float64).ravel()
    mask = np.isfinite(y) & np.isfinite(lo) & np.isfinite(hi)
    return float(np.mean((y[mask] >= lo[mask]) & (y[mask] <= hi[mask])))


def indep_brier_exceedance(y: np.ndarray, p_exceed: np.ndarray, threshold: float = -1.0) -> float:
    """Brier score for exceedance event (y < threshold) vs predicted p_exceed."""
    y = np.asarray(y, dtype=np.float64).ravel()
    p = np.asarray(p_exceed, dtype=np.float64).ravel()
    mask = np.isfinite(y) & np.isfinite(p)
    event = (y[mask] < threshold).astype(np.float64)
    return float(np.mean((p[mask] - event) ** 2))


def per_station_distribution(
    obs: np.ndarray, sim: np.ndarray, station_ids: np.ndarray
) -> Dict[str, object]:
    """Compute per-station NSE, temporal-anomaly NSE, RMSE, and bias distributions."""
    obs = np.asarray(obs, dtype=np.float64)
    sim = np.asarray(sim, dtype=np.float64)
    station_ids = np.asarray(station_ids)

    nses, anomaly_nses, rmses, biases = [], [], [], []
    obs_anom_all, sim_anom_all = [], []
    per_station_rows = []

    for sid in np.unique(station_ids):
        m = station_ids == sid
        o = obs[m]
        s = sim[m]
        val_nse = indep_nse(o, s)
        o_anom = o - np.mean(o)
        s_anom = s - np.mean(s)
        val_anom_nse = indep_nse(o_anom, s_anom)
        val_rmse = indep_rmse(o, s)
        val_bias = indep_bias(o, s)

        obs_anom_all.append(o_anom)
        sim_anom_all.append(s_anom)

        if np.isfinite(val_nse):
            nses.append(val_nse)
        if np.isfinite(val_anom_nse):
            anomaly_nses.append(val_anom_nse)
        rmses.append(val_rmse)
        biases.append(val_bias)
        per_station_rows.append(
            {
                "station_id": str(sid),
                "n_obs": int(m.sum()),
                "nse": val_nse,
                "temporal_anomaly_nse": val_anom_nse,
                "rmse_m": val_rmse,
                "bias_m": val_bias,
            }
        )

    obs_anom_cat = np.concatenate(obs_anom_all)
    sim_anom_cat = np.concatenate(sim_anom_all)

    return {
        "n_stations": int(len(np.unique(station_ids))),
        "pooled_nse": indep_nse(obs, sim),
        "pooled_rmse_m": indep_rmse(obs, sim),
        "pooled_mae_m": indep_mae(obs, sim),
        "pooled_temporal_anomaly_nse": indep_nse(obs_anom_cat, sim_anom_cat),
        "pooled_temporal_anomaly_rmse_m": indep_rmse(obs_anom_cat, sim_anom_cat),
        "median_station_nse": float(np.median(nses)) if nses else float("nan"),
        "mean_station_nse": float(np.mean(nses)) if nses else float("nan"),
        "median_temporal_anomaly_nse": float(np.median(anomaly_nses)) if anomaly_nses else float("nan"),
        "pct_positive_nse": float(np.mean(np.array(nses) > 0.0) * 100.0) if nses else 0.0,
        "pct_positive_anomaly_nse": (
            float(np.mean(np.array(anomaly_nses) > 0.0) * 100.0) if anomaly_nses else 0.0
        ),
        "station_nse_quantiles": (
            {
                "q05": float(np.quantile(nses, 0.05)),
                "q25": float(np.quantile(nses, 0.25)),
                "q50": float(np.quantile(nses, 0.50)),
                "q75": float(np.quantile(nses, 0.75)),
                "q95": float(np.quantile(nses, 0.95)),
            }
            if nses
            else {}
        ),
        "station_rows": per_station_rows,
    }


def load_deeponet_from_run(
    run_dir: Path, n_mascons: int = 6, n_grace_months: int = 85
) -> Tuple[torch.nn.Module, dict, dict]:
    """
    Safely load any DeepONetPINN checkpoint (both frozen R5a without `station_bias`
    and R5a-v2 with `station_bias`) without modifying `src/`.
    """
    cfg_file = run_dir / "config.json"
    ckpt_file = run_dir / "best_model.pt"
    if not cfg_file.exists() or not ckpt_file.exists():
        raise FileNotFoundError(f"Missing config.json or best_model.pt in {run_dir}")

    with open(cfg_file) as f:
        raw_cfg = json.load(f)
    mcfg = raw_cfg.get("config", {}).get("model", {})
    arch = raw_cfg.get("config", {}).get("arch", "deeponet")

    state = torch.load(ckpt_file, map_location="cpu", weights_only=True)

    if arch == "pirate_gw":
        # R6 PirateNet-PINN: rebuild from the dataset geometry + run config; strict load.
        from data.loader import GroundwaterDataset
        from models.pirate_pinn import PirateGWPINN

        ds = GroundwaterDataset(device="cpu")
        mcfg = dict(mcfg)
        abl = set(raw_cfg.get("config", {}).get("ablate", []))
        if "no_grace_input" in abl:
            mcfg["use_grace"] = False
        if "no_dem" in abl:
            mcfg["use_dem"] = False
        model = PirateGWPINN.from_dataset(ds, mcfg, seed=int(raw_cfg["config"].get("seed", 0)))
        model.load_state_dict(state, strict=True)
        model.eval()
        return model, raw_cfg, {
            "has_station_bias": False,
            "n_stations": 0,
            "arch": arch,
            "target": raw_cfg["config"].get("target", "dh_m"),
        }

    from models.deeponet_pinn import DeepONetPINN

    has_station_bias = "station_bias.weight" in state
    n_stations = int(state["station_bias.weight"].shape[0]) if has_station_bias else 1542

    model = DeepONetPINN(
        n_mascons=n_mascons,
        n_grace_months=n_grace_months,
        p=mcfg.get("p", 128),
        trunk_fourier=mcfg.get("trunk_fourier", 32),
        trunk_sigma=mcfg.get("trunk_sigma", 0.5),
        trunk_width=mcfg.get("trunk_width", 256),
        trunk_depth=mcfg.get("trunk_depth", 5),
        conv_channels=mcfg.get("conv_channels", 32),
        param_fourier=mcfg.get("param_fourier", 16),
        n_stations=n_stations,
    )
    missing, unexpected = model.load_state_dict(state, strict=False)
    # Only permissible missing key is station_bias.weight when loading frozen R5a baseline
    bad_missing = [k for k in missing if k != "station_bias.weight"]
    if bad_missing or unexpected:
        raise RuntimeError(
            f"State dict mismatch loading {ckpt_file}: missing={bad_missing}, unexpected={unexpected}"
        )
    model.eval()
    return model, raw_cfg, {"has_station_bias": has_station_bias, "n_stations": n_stations,
                            "arch": "deeponet", "target": "head_m"}


# ── target-aware helpers (legacy DeepONet predicts head_m; R6 predicts dh_m) ────────────

def target_truth(split_dict: dict, meta: dict) -> np.ndarray:
    return split_dict["dh_m"] if meta.get("target") == "dh_m" else split_dict["head_m"]


def target_denorm(dataset, model, h_norm: torch.Tensor, meta: dict) -> torch.Tensor:
    if meta.get("target") == "dh_m":
        return model.denorm(h_norm)
    return dataset.denorm_head(h_norm)


# ── Pytest Fixtures ────────────────────────────────────────────────────────────

@pytest.fixture(scope="session")
def project_root() -> Path:
    return PROJECT_ROOT


@pytest.fixture(scope="session")
def target_run_dir(request: pytest.FixtureRequest) -> Path:
    return resolve_target_run_dir(request.config)


@pytest.fixture(scope="session")
def baseline_r5a_dir() -> Path:
    return DEFAULT_BASELINE_RUN


@pytest.fixture(scope="session")
def wells_df() -> pd.DataFrame:
    return pd.read_csv(DATA_DIR / "wells" / "wells_monthly.csv")


@pytest.fixture(scope="session")
def grace_df() -> pd.DataFrame:
    return pd.read_csv(DATA_DIR / "grace" / "mascon_series_karnataka.csv")


@pytest.fixture(scope="session")
def gws_df() -> pd.DataFrame:
    return pd.read_csv(DATA_DIR / "gws" / "mascon_gws_karnataka.csv")


@pytest.fixture(scope="session")
def dataset():
    from data.loader import GroundwaterDataset

    return GroundwaterDataset(device="cpu")


@pytest.fixture(scope="session")
def loaded_target_model(target_run_dir: Path, dataset):
    grace_u, grace_t = dataset.get_grace_tensor("cpu")
    model, raw_cfg, meta = load_deeponet_from_run(
        target_run_dir,
        n_mascons=int(grace_u.shape[1]),
        n_grace_months=int(grace_u.shape[0]),
    )
    with torch.no_grad():
        model.encode_branch(grace_u)
    return {
        "model": model,
        "config": raw_cfg,
        "meta": meta,
        "run_dir": target_run_dir,
        "grace_u": grace_u,
        "grace_t": grace_t,
    }


@pytest.fixture(scope="session")
def loaded_baseline_model(baseline_r5a_dir: Path, dataset):
    grace_u, grace_t = dataset.get_grace_tensor("cpu")
    model, raw_cfg, meta = load_deeponet_from_run(
        baseline_r5a_dir,
        n_mascons=int(grace_u.shape[1]),
        n_grace_months=int(grace_u.shape[0]),
    )
    with torch.no_grad():
        model.encode_branch(grace_u)
    return {
        "model": model,
        "config": raw_cfg,
        "meta": meta,
        "run_dir": baseline_r5a_dir,
        "grace_u": grace_u,
        "grace_t": grace_t,
    }
