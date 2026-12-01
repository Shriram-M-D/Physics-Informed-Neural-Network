"""
Physics-informed evaluation metrics for the R6 PirateNet-PINN (P1..P8).

The point of these metrics is that predictive skill alone can be bought with a physics-free regressor; a model that claims to be a
PINN must also be judged on whether its fields obey the water balance it was trained with. Everything is computed from the checkpoint
(no training-time bookkeeping).

  P1  PDE residual RMS            (non-dimensionalised by F0 = 0.1 mm/day)
  P2  storage flux explained by the physical R-P part vs the discrepancy flux E
  P3  GRACE consistency in water depth: corr(eta*S, GWS), amplitude ratio, RMSE [mm]
  P4  annual water-balance closure (domain mean): d(Sy*dh) over a year vs integral of the source
  P5  monsoon / dry-season recharge ratio
  P6  specific-yield plausibility
  P8  storage-change consistency: month-to-month d(eta*S) vs d(GWS) at mascon scale
(P7, physics-consistent skill = temporal-anomaly NSE, is computed by tests/conftest.py::per_station_distribution.)
"""

from __future__ import annotations

from typing import Dict

import numpy as np
import torch

from models.pirate_pinn import F0_M_PER_DAY


def _mascon_storage(model, grid, grace_t, n_pts: int = 40) -> torch.Tensor:
    """S[m, k] = mean_{x in mascon k} Sy*dh  [m of water] at every GRACE month (first n_pts points per mascon)."""
    las, los, counts = [], [], []
    for k in range(int(grid["mascon_idx"].max()) + 1):
        pts = torch.nonzero(grid["mascon_idx"] == k).squeeze(-1)[:n_pts]
        las.append(grid["lat_n"][pts]); los.append(grid["lon_n"][pts]); counts.append(len(pts))
    la, lo = torch.cat(las), torch.cat(los)
    M = grace_t.shape[0]
    LA, LO, T = la.repeat(M), lo.repeat(M), grace_t.repeat_interleave(la.shape[0])
    with torch.no_grad():
        h = model.denorm(model(LA, LO, T))
        sy, _, _ = model.params(LA, LO, T)
    sh = (sy * h).reshape(M, la.shape[0])
    cols, o = [], 0
    for n in counts:
        cols.append(sh[:, o:o + n].mean(1)); o += n
    return torch.stack(cols, 1)


def physics_report(model, dataset, n_collocation: int = 3000, seed: int = 0) -> Dict[str, float]:
    model = model.cpu().eval()
    torch.manual_seed(seed); np.random.seed(seed)
    out: Dict[str, float] = {}

    # P1 / P2 / P6 ------------------------------------------------------------------------------
    col = dataset.sample_collocation_masked(n_collocation, "cpu")
    d = model.pde_terms(col["lat_n"], col["lon_n"], col["t_norm"])
    res = ((d["storage"] - d["diffusion"] - d["source"]) / F0_M_PER_DAY).detach()
    stor = (d["storage"] / F0_M_PER_DAY).detach()
    phys = ((d["storage"] - d["source_physical"]) / F0_M_PER_DAY).detach()
    out["P1_pde_rmse_nd"] = float(res.pow(2).mean().sqrt())
    out["P2_storage_flux_rms_nd"] = float(stor.pow(2).mean().sqrt())
    out["P2_physical_RminusP_explains_frac"] = float(1.0 - phys.pow(2).mean().sqrt() / stor.pow(2).mean().sqrt().clamp_min(1e-12))
    out["P2_discrepancy_E_rms_nd"] = float((d["E"].detach() * 1e-3 / F0_M_PER_DAY).pow(2).mean().sqrt())
    out["P6_sy_min"] = float(d["sy"].min()); out["P6_sy_mean"] = float(d["sy"].mean()); out["P6_sy_max"] = float(d["sy"].max())
    out["P6_sy_spatial_std"] = float(d["sy"].std())

    # P3 / P8 -------------------------------------------------------------------------------------
    grid = dataset.get_mascon_grid("cpu")
    gws_m, sig_m = dataset.get_gws_tensor("cpu")
    _, grace_t = dataset.get_grace_tensor("cpu")
    eta = float(model.field.eta)
    S = (eta * _mascon_storage(model, grid, grace_t)).numpy()
    G = gws_m.numpy()
    out["P3_eta_storage_amplification"] = eta
    out["P3_corr_storage_vs_gws"] = float(np.corrcoef(S.ravel(), G.ravel())[0, 1])
    out["P3_amplitude_ratio_std_storage_over_std_gws"] = float(S.std() / G.std())
    out["P3_rmse_gws_mm"] = float(np.sqrt(np.mean((S - G) ** 2)) * 1000.0)
    out["P3_rmse_over_gws_sigma"] = float(np.sqrt(np.mean((S - G) ** 2)) / np.sqrt(np.mean(sig_m.numpy() ** 2)))
    dS, dG = np.diff(S, axis=0), np.diff(G, axis=0)
    out["P8_dstorage_corr_vs_dgws"] = float(np.corrcoef(dS.ravel(), dG.ravel())[0, 1])
    out["P8_dstorage_nse_vs_dgws"] = float(1.0 - np.sum((dS - dG) ** 2) / np.sum((dG - dG.mean()) ** 2))

    # P4: annual closure of the domain-mean balance ------------------------------------------------
    t_max = float(model.g_t_max_days)
    g = dataset.sample_collocation_masked(400, "cpu")
    lat, lon = g["lat_n"], g["lon_n"]
    errs = []
    for year in range(2014, 2021):
        t0 = ((year - 2013) * 365.25) / t_max
        ts = t0 + torch.arange(0, 13) * (365.25 / 12.0) / t_max
        with torch.no_grad():
            h_s, src_s, sy_s = [], [], []
            for t in ts:
                tt = t.expand_as(lat)
                h = model.denorm(model(lat, lon, tt))
                sy, cr, cp = model.params(lat, lon, tt)
                _, elev_n, g_reg, (X, Y, td) = model._features(lat, lon, tt)
                E = model.field.net_flux_E(X, Y, td, g_reg)
                h_s.append(h); sy_s.append(sy); src_s.append((cr - cp + E) * 1e-3)
        d_storage = float((sy_s[-1] * h_s[-1] - sy_s[0] * h_s[0]).mean())
        dts = (365.25 / 12.0)
        integ = float(sum(0.5 * (src_s[i] + src_s[i + 1]).mean() * dts for i in range(12)))
        denom = abs(d_storage) + abs(integ) + 1e-6
        errs.append(abs(d_storage - integ) / denom)
    out["P4_annual_balance_rel_err_mean"] = float(np.mean(errs))

    # P5: seasonal recharge ----------------------------------------------------------------------
    gg = torch.linspace(0.15, 0.85, 8)
    LAT, LON = torch.meshgrid(gg, gg, indexing="ij")
    la, lo = LAT.reshape(-1), LON.reshape(-1)

    def mean_cr(doys):
        vals = []
        for yr in (2015, 2016, 2017, 2018):
            for doy in doys:
                t = torch.full_like(la, ((yr - 2013) * 365.25 + doy) / t_max)
                with torch.no_grad():
                    _, cr, _ = model.params(la, lo, t)
                vals.append(float(cr.mean()))
        return float(np.mean(vals))

    mon, dry = mean_cr([165, 195, 225, 255]), mean_cr([45, 75, 105, 135])
    out["P5_recharge_monsoon_mm_day"] = mon
    out["P5_recharge_dry_mm_day"] = dry
    out["P5_monsoon_over_dry_ratio"] = float(mon / max(dry, 1e-9))
    return out
