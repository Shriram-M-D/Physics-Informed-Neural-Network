"""Synthetic twin for the regional inverse PINN (Phase 6.4, gap G1): known pumping, known S_y, known recharge.

Truth model = the same anomaly-form aquifer equation the PINN uses (physics/boussinesq.py):

    S_y ∂Δh/∂t = ∇·(T ∇Δh) + N',   N' = c_R (f_R − f̄_R) − c_P (g/ḡ − 1)

solved by explicit finite differences on the ERA5-Land 0.1° land grid (no-flow at the coast), daily steps,
forced by the *real* ERA5-Land recharge driver. Observations are sampled exactly where and when the real
ones exist (well locations × observed months; GRACE mascons × available months through the real operator),
so the twin has the real data's coverage. Because the truth uses the PINN's own equation, this tests
identifiability, not model error (a MODFLOW twin with a different structure is the harder, later test).

Truth fields are analytic in (lon, lat) so they can be evaluated at any point for scoring.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from aquifer_pinn.data.assemble import EPOCH, M_PER_DEG_LAT, RegionalData, month_mid_days

MM_PER_YR = 1.0 / 1000.0 / 365.25  # mm/yr -> m/day


# ---------------------------------------------------------------- truth fields
def sy_true(lon, lat):
    """Specific yield: smooth pattern in [0.013, 0.037] (inside the PINN prior range [0.005, 0.05])."""
    return 0.025 + 0.012 * np.sin(2 * np.pi * (lon - 74.0) / 4.5) * np.cos(2 * np.pi * (lat - 11.5) / 7.0)


def cr_true(lon, lat):
    """Recharge coefficient (fraction of the P − ET surplus): 0.08 west -> 0.16 east, plus a northern bump.
    Max ~0.18 < cr_max 0.2. Sized so the twin's GRACE amplitude matches the real data's (see make_twin.py)."""
    return 0.08 + 0.08 * np.clip((lon - 74.0) / 4.6, 0, 1) + 0.02 * np.exp(-((lat - 16.5) ** 2) / 2.0)


def cp_true_mm_yr(lon, lat):
    """Baseline-mean pumping [mm/yr]: 50 mm/yr background + two irrigation hot spots (peaks ~300 mm/yr)."""
    return (50.0
            + 250.0 * np.exp(-((lon - 76.8) ** 2 + (lat - 14.5) ** 2) / (2 * 1.0**2))
            + 80.0 * np.exp(-((lon - 77.5) ** 2 + (lat - 13.0) ** 2) / (2 * 0.6**2)))


def cp_true(lon, lat):
    return cp_true_mm_yr(lon, lat) * MM_PER_YR


def g_true(days):
    """Pumping time profile (unnormalised): peak ~1 March (rabi irrigation), low in the monsoon (JJAS)."""
    doy = (EPOCH + pd.to_timedelta(np.asarray(days, float), unit="D")).dayofyear.to_numpy()
    return 0.15 + (1 + np.cos(2 * np.pi * (doy - 60) / 365.25)) ** 2 / 4


def relative_profile_true(days, baseline_days):
    """g/ḡ with ḡ = mean of g over the baseline months' mid-days (the PINN's normalisation)."""
    return g_true(days) / g_true(baseline_days).mean()


# ---------------------------------------------------------------- forward solver
def simulate(D: RegionalData, T: float = 50.0) -> dict:
    """Daily explicit FD solution of the truth model over the PINN period, on the ERA5 land grid.

    Returns h (n_days+1, ny, nx) [m] as an anomaly vs its own baseline-month mean per cell, plus grid info.
    """
    lat, lon = D.forcing_lat, D.forcing_lon
    LON, LAT = np.meshgrid(lon, lat)
    land = np.zeros(LON.shape, bool)
    j = np.round((D.land_xy[:, 1] - lat[0]) / (lat[1] - lat[0])).astype(int)
    i = np.round((D.land_xy[:, 0] - lon[0]) / (lon[1] - lon[0])).astype(int)
    land[j, i] = True

    sy, cr, cp = sy_true(LON, LAT), cr_true(LON, LAT), cp_true(LON, LAT)
    dx = np.abs(lon[1] - lon[0]) * 111_320.0 * np.cos(np.deg2rad(LAT))
    dy = np.abs(lat[1] - lat[0]) * M_PER_DEG_LAT
    fr = D.forcing_fr.cpu().numpy()                      # (n_months, ny, nx) m/day anomaly
    f0 = pd.Period(D.forcing_months[0], freq="M")

    t0, t1 = int(D.meta["t_start"]), int(D.meta["t_end"])
    days = np.arange(t0, t1 + 1)
    base_days = month_mid_days([m for m in pd.period_range("2013-01", "2019-12", freq="M").strftime("%Y-%m")])
    rel = relative_profile_true(days, base_days)
    dates = EPOCH + pd.to_timedelta(days, unit="D")
    k_month = np.array([(pd.Period(d, freq="M") - f0).n for d in dates])

    # stability of the explicit scheme: dt <= S_y min(dx², dy²) / (4 T); here ~10³ days >> 1 day
    assert (sy[land] * np.minimum(dx[land], dy) ** 2 / (4 * T)).min() > 1.0

    h = np.zeros(LON.shape)
    out = np.empty((len(days), *LON.shape), np.float32)
    for n in range(len(days)):
        out[n] = h
        N = cr * fr[k_month[n]] - cp * (rel[n] - 1.0)
        # no-flow between land and non-land cells: flux only across land-land faces
        lap = np.zeros_like(h)
        for axis, d in ((0, dy), (1, dx)):
            hp, hm = np.roll(h, -1, axis), np.roll(h, 1, axis)
            lp, lm = np.roll(land, -1, axis), np.roll(land, 1, axis)
            if axis == 0:
                lp[-1, :], lm[0, :] = False, False
            else:
                lp[:, -1], lm[:, 0] = False, False
            lap += (np.where(lp, hp - h, 0.0) + np.where(lm, hm - h, 0.0)) / d**2
        h = np.where(land, h + (T * lap + N) / sy, 0.0)

    base = np.isin(days, np.round(base_days).astype(int))
    out -= out[base].mean(0, keepdims=True)  # anomaly vs 2013–2019 mean, as for the real wells and GRACE
    out[:, ~land] = np.nan
    return {"h": out, "days": days, "lat": lat, "lon": lon, "land": land, "rel": rel}


def _sample(sim: dict, lon, lat, t_days) -> np.ndarray:
    """Nearest-cell, nearest-day sample of the simulated anomaly (the PINN's forcing lookup is nearest-cell too)."""
    from scipy.spatial import cKDTree

    lat_a, lon_a = sim["lat"], sim["lon"]
    j = np.clip(np.round((np.asarray(lat) - lat_a[0]) / (lat_a[1] - lat_a[0])).astype(int), 0, len(lat_a) - 1)
    i = np.clip(np.round((np.asarray(lon) - lon_a[0]) / (lon_a[1] - lon_a[0])).astype(int), 0, len(lon_a) - 1)
    sea = ~sim["land"][j, i]
    if sea.any():  # coastal points whose nearest 0.1° cell is sea in ERA5-Land: snap to the nearest land cell
        jl, il = np.nonzero(sim["land"])
        _, k = cKDTree(np.c_[lat_a[jl], lon_a[il]]).query(np.c_[np.asarray(lat)[sea], np.asarray(lon)[sea]])
        j[sea], i[sea] = jl[k], il[k]
    n = np.clip(np.round(np.asarray(t_days) - sim["days"][0]).astype(int), 0, len(sim["days"]) - 1)
    return sim["h"][n, j, i]


def synthetic_observations(D: RegionalData, sim: dict) -> dict:
    """Noise-free synthetic wells (same rows as D.well_frames) and GRACE ΔGWS (same months/mascons as D)."""
    wells = {}
    for split, f in D.well_frames.items():
        wells[split] = _sample(sim, f.lon.to_numpy(), f.lat.to_numpy(), month_mid_days(f.month)).astype(np.float32)

    g = D.geo
    xy = D.grace_xy.cpu().numpy()
    plon = xy[:, 0] * g.Lx / g.m_per_deg_lon + g.lon_c
    plat = xy[:, 1] * g.Ly / M_PER_DEG_LAT + g.lat_c
    sy = sy_true(plon, plat)
    grace = np.full(tuple(D.grace_obs.shape), np.nan, np.float32)
    import torch

    real_ok = torch.isfinite(D.grace_obs).cpu().numpy()
    for k, m in enumerate(D.grace_months):
        dh = _sample(sim, plon, plat, np.full(len(plon), month_mid_days([m])[0]))
        field = torch.tensor(np.nan_to_num(1000.0 * sy * dh), dtype=torch.float32, device=D.grace_obs.device)
        grace[k] = D.operator(field).cpu().numpy()
    grace[~real_ok] = np.nan
    return {"wells": wells, "grace": grace}


# ---------------------------------------------------------------- scoring
def _rel_l2(pred, true) -> float:
    return float(np.linalg.norm(pred - true) / np.linalg.norm(true))


def _corr(a, b) -> float:
    return float(np.corrcoef(a, b)[0, 1]) if np.std(a) > 0 and np.std(b) > 0 else float("nan")


def _labels(D: RegionalData):
    import xarray as xr

    from aquifer_pinn.config import KARNATAKA, PROCESSED_DIR

    return xr.open_dataset(PROCESSED_DIR / "grace" / f"grace_{KARNATAKA.id}.nc")["mascon"].load()


def score_recovery(model, D: RegionalData, prior_cp_mm_yr: float, prior_cr: float) -> dict:
    """Recovered vs true fields on all ERA5 land cells. Baselines for context:
    `prior`: the PINN's prior centre everywhere; `mean`: the true spatial mean everywhere (perfect level,
    no pattern), so beating `mean` means the spatial pattern was learned, not just the level."""
    import torch

    dev = next(model.parameters()).device
    lon, lat = D.land_xy[:, 0], D.land_xy[:, 1]
    xy = torch.tensor(D.geo.to_hat(lon, lat, np.zeros(len(lon)))[:, :2], device=dev)
    months = pd.period_range(*D.meta["period"], freq="M").strftime("%Y-%m").tolist()
    days = month_mid_days(months)
    base_days = month_mid_days([m for m in pd.period_range("2013-01", "2019-12", freq="M").strftime("%Y-%m")])
    with torch.no_grad():
        cp = model.pumping_intensity(xy)[:, 0].cpu().numpy() / MM_PER_YR
        sy = model.specific_yield(xy)[:, 0].cpu().numpy()
        cr = model.recharge_coef(xy)[:, 0].cpu().numpy()
        tm = torch.tensor(D.geo.t_hat(days), device=dev)[:, None]
        rel = model.relative_profile(tm, D.baseline_t)[:, 0].cpu().numpy()
    t_cp, t_sy, t_cr = cp_true_mm_yr(lon, lat), sy_true(lon, lat), cr_true(lon, lat)
    t_rel = relative_profile_true(days, base_days)

    def field(pred, true, prior):
        return {"rel_l2": _rel_l2(pred, true), "corr": _corr(pred, true),
                "mean_bias_pct": float(100 * (pred.mean() - true.mean()) / true.mean()),
                "pred_mean": float(pred.mean()), "true_mean": float(true.mean()),
                "rel_l2_prior": _rel_l2(np.full_like(true, prior), true),
                "rel_l2_mean_only": _rel_l2(np.full_like(true, true.mean()), true)}

    P, P_true = cp[None] * rel[:, None], t_cp[None] * t_rel[:, None]   # (months, cells) mm/yr

    # What the data can identify (S_y Δh = ∫N is invariant to scaling S_y, c_R, c_P by the same λ(x)):
    # ratios source/S_y at every point (wells), and absolute pumping only as a mascon mean (GRACE).
    from aquifer_pinn.data.gws import cell_to_mascon

    kept = D.operator.mascon_ids  # the mascons GRACE constrains (coastal ones excluded)
    mid = cell_to_mascon(lat, lon, _labels(D))
    w = np.cos(np.deg2rad(lat))
    masc = [m for m in kept if (mid == m).sum() >= 10]
    cp_m = np.array([np.average(cp[mid == m], weights=w[mid == m]) for m in masc])
    tcp_m = np.array([np.average(t_cp[mid == m], weights=w[mid == m]) for m in masc])

    def ratio(pred, true):
        return {"rel_l2": _rel_l2(pred, true), "corr": _corr(pred, true),
                "median_ratio": float(np.median(pred / true))}

    identifiable = {
        "pumping_over_sy": ratio(cp / sy, t_cp / t_sy),
        "recharge_over_sy": ratio(cr / sy, t_cr / t_sy),
        "pumping_mascon_mean_mm_yr": {"mascons": [int(m) for m in masc], "pred": cp_m.round(1).tolist(),
                                      "true": tcp_m.round(1).tolist(), "rel_l2": _rel_l2(cp_m, tcp_m),
                                      "mean_bias_pct": float(100 * (cp_m.mean() - tcp_m.mean()) / tcp_m.mean())},
    }
    return {
        "identifiable": identifiable,
        "pumping_intensity_mm_yr": field(cp, t_cp, prior_cp_mm_yr),
        "pumping_profile": {"rel_l2": _rel_l2(rel, t_rel), "corr": _corr(rel, t_rel),
                            "jjas_mean_pred": float(rel[np.isin([int(m[5:]) for m in months], [6, 7, 8, 9])].mean()),
                            "jjas_mean_true": float(t_rel[np.isin([int(m[5:]) for m in months], [6, 7, 8, 9])].mean())},
        "pumping_xt": {"rel_l2": _rel_l2(P, P_true), "corr": _corr(P.ravel(), P_true.ravel())},
        "specific_yield": field(sy, t_sy, 0.0275),
        "recharge_coef": field(cr, t_cr, prior_cr),
    }


# ---------------------------------------------------------------- diagnostic oracles (twin only)
def apply_oracles(model, D: RegionalData, physics: dict) -> list[str]:
    """Replace learned parts of the PINN by the twin's truth, for ablations. Config keys (physics.*):
      pumping_profile: twin_truth  -> g/ḡ is the true profile (only spatial fields are learned)
      recharge_coef:   twin_truth  -> c_R(x) is the true field (recharge split given; tests pumping alone)
    Returns the list of applied oracles. Never meaningful on real data."""
    import torch

    g = D.geo
    applied = []

    def lonlat(xy):
        x, y = xy[:, 0].detach().cpu().numpy(), xy[:, 1].detach().cpu().numpy()
        return x * g.Lx / g.m_per_deg_lon + g.lon_c, y * g.Ly / M_PER_DEG_LAT + g.lat_c

    if physics.get("pumping_profile", "learned") == "twin_truth":
        base = month_mid_days(pd.period_range("2013-01", "2019-12", freq="M").strftime("%Y-%m").tolist())

        def _profile(t_hat, baseline_t):
            d = t_hat[:, 0].detach().cpu().numpy() * g.tau + g.t_c
            return torch.tensor(relative_profile_true(d, base), dtype=t_hat.dtype, device=t_hat.device)[:, None]

        model.relative_profile = _profile
        applied.append("pumping_profile")
    if physics.get("recharge_coef", "learned") == "twin_truth":
        def _cr(xy):
            return torch.tensor(cr_true(*lonlat(xy)), dtype=xy.dtype, device=xy.device)[:, None]

        model.recharge_coef = _cr
        applied.append("recharge_coef")
    return applied
