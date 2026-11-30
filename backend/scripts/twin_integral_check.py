"""Network-free identifiability check on the synthetic twin (run after scripts/make_twin.py).

Usage:  python scripts/twin_integral_check.py

Between consecutive observations t_a < t_b at a well:
    Δh = (c_R/S_y) ∫ f_R dt  −  (c_P/S_y) ∫ (g/ḡ − 1) dt      (lateral flow negligible at this scale)
Unknowns per well: a = c_R/S_y, b = c_P/S_y. Wells alone can only identify these ratios.
"""
import numpy as np
import pandas as pd

from aquifer_pinn.config import BACKEND_DIR, PROCESSED_DIR, load_yaml
from aquifer_pinn.data import twin as TW
from aquifer_pinn.data.assemble import build, month_mid_days

cfg = load_yaml(BACKEND_DIR / "configs" / "pinn_inverse_v3.yaml")
D = build(period=tuple(cfg["period"]), device="cpu", **cfg["data"])
z = np.load(PROCESSED_DIR / "twin" / "twin_truth.npz")
sim_days = np.arange(int(D.meta["t_start"]), int(D.meta["t_end"]) + 1)
base_days = month_mid_days(pd.period_range("2013-01", "2019-12", freq="M").strftime("%Y-%m").tolist())
rel = TW.relative_profile_true(sim_days, base_days)
f0 = pd.Period(D.forcing_months[0], freq="M")
kmon = np.array([(pd.Period(d, freq="M") - f0).n for d in TW.EPOCH + pd.to_timedelta(sim_days, unit="D")])
fr = D.forcing_fr.numpy()
lat_a, lon_a = D.forcing_lat, D.forcing_lon

for noise in (0.0, 0.5, 2.0):
    rng = np.random.default_rng(1)
    rows = []
    for split in ("train", "val", "test"):
        f = D.well_frames[split].assign(h=z[f"wells_{split}"])
        f["h"] = f["h"] + noise * rng.standard_normal(len(f))
        f["day"] = month_mid_days(f.month)
        for sid, g in f.groupby("station_id"):
            g = g.sort_values("day")
            if len(g) < 8:
                continue
            j = int(np.clip(np.round((g.lat.iloc[0] - lat_a[0]) / (lat_a[1] - lat_a[0])), 0, len(lat_a) - 1))
            i = int(np.clip(np.round((g.lon.iloc[0] - lon_a[0]) / (lon_a[1] - lon_a[0])), 0, len(lon_a) - 1))
            d = np.round(g.day.to_numpy()).astype(int) - sim_days[0]
            F = np.cumsum(np.r_[0, fr[kmon, j, i]])        # ∫ f_R  (m)
            G = np.cumsum(np.r_[0, rel - 1.0])             # ∫ (g/ḡ − 1)  (days)
            X = np.c_[F[d[1:]] - F[d[:-1]], -(G[d[1:]] - G[d[:-1]])]
            y = np.diff(g.h.to_numpy())
            if np.linalg.matrix_rank(X) < 2:
                continue
            a, b = np.linalg.lstsq(X, y, rcond=None)[0]
            lon, lat = g.lon.iloc[0], g.lat.iloc[0]
            sy = TW.sy_true(lon, lat)
            rows.append((a, b, TW.cr_true(lon, lat) / sy, TW.cp_true(lon, lat) / sy, sy, TW.cp_true_mm_yr(lon, lat)))
    r = np.array(rows)
    for name, p, t in (("c_R/S_y", r[:, 0], r[:, 2]), ("c_P/S_y", r[:, 1], r[:, 3])):
        print(f"noise {noise:3.1f} m | {name}: wells {len(r)}, rel L2 {np.linalg.norm(p - t) / np.linalg.norm(t):.3f}, "
              f"corr {np.corrcoef(p, t)[0, 1]:+.3f}, median ratio {np.median(p / t):.3f}")
    # with the true S_y (what GRACE would have to supply), pumping in mm/yr:
    cp_hat = r[:, 1] * r[:, 4] * 365.25 * 1000
    print(f"           c_P [mm/yr] given true S_y: rel L2 {np.linalg.norm(cp_hat - r[:, 5]) / np.linalg.norm(r[:, 5]):.3f}, "
          f"corr {np.corrcoef(cp_hat, r[:, 5])[0, 1]:+.3f}")
