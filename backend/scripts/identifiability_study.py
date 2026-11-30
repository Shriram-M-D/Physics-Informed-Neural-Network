"""G1 identifiability study on the synthetic twin: what can GRACE + wells say about recharge vs pumping?

Usage:  python scripts/identifiability_study.py        (after scripts/make_twin.py; ~2 min CPU)
Writes  results/identifiability_deg<DEG>.json   (pooled basis degree via env ID_DEG, default 4)

Network-free estimators on the twin's noise-free truth + Gaussian noise, sampled exactly like the real data
(real wells × observed months; GRACE mascons × available months). Between consecutive readings of a well:

    Δh = a(x) ∫ f_R' dt − b(x) ∫ (g/ḡ − 1) dt ,     a = c_R/S_y ,  b = c_P/S_y      (lateral flow ≈ 2.5%, ignored)

E1  per-well least squares, known timing g            (2 unknowns per well)
E2  pooled: a(x), b(x) smooth (2-D polynomial basis), known timing g
E3  pooled with unknown timing: g/ḡ − 1 from annual + semi-annual harmonics (zero mean over the baseline),
    estimated jointly by alternating least squares (bilinear in b and g)
GR  GRACE only, per mascon: ΔGWS = c̄_R ∫ f̄_R' − c̄_P ∫ (g/ḡ − 1), known timing, real σ noise → absolute
    mascon-mean recharge coefficient and pumping (the only route to absolute pumping)

Scores against the truth at the well locations (E1–E3; pooled fields are not scored where no wells
constrain them, which would measure polynomial extrapolation) or per mascon (GR).
"""

from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd

from aquifer_pinn.config import BACKEND_DIR, PROCESSED_DIR, RESULTS_DIR, load_yaml
from aquifer_pinn.data import twin as TW
from aquifer_pinn.data.assemble import EPOCH, build, month_mid_days
from aquifer_pinn.data.gws import cell_to_mascon

NOISES = (0.0, 0.25, 0.5, 1.0, 2.0)
SEEDS = (0, 1, 2)
DEG = int(os.environ.get("ID_DEG", "4"))  # polynomial degree of the pooled spatial basis (15 terms per field)


def rel_l2(p, t):
    return float(np.linalg.norm(p - t) / np.linalg.norm(t))


def corr(p, t):
    return float(np.corrcoef(p, t)[0, 1]) if np.std(p) > 0 else float("nan")


def basis(lon, lat):
    x, y = (np.asarray(lon) - 76.3) / 2.3, (np.asarray(lat) - 15.0) / 3.5
    return np.stack([x**i * y**j for i in range(DEG + 1) for j in range(DEG + 1 - i)], 1)


def main() -> None:
    cfg = load_yaml(BACKEND_DIR / "configs" / "pinn_inverse_v4.yaml")
    D = build(period=tuple(cfg["period"]), device="cpu", **cfg["data"])
    z = np.load(PROCESSED_DIR / "twin" / "twin_truth.npz")
    t0, t1 = int(D.meta["t_start"]), int(D.meta["t_end"])
    days = np.arange(t0, t1 + 1)
    base_days = month_mid_days(pd.period_range("2013-01", "2019-12", freq="M").strftime("%Y-%m").tolist())
    f0 = pd.Period(D.forcing_months[0], freq="M")
    kmon = np.array([(pd.Period(d, freq="M") - f0).n for d in EPOCH + pd.to_timedelta(days, unit="D")])
    fr = D.forcing_fr.numpy()
    lat_a, lon_a = D.forcing_lat, D.forcing_lon
    rel_true = TW.relative_profile_true(days, base_days)
    G_true = np.cumsum(np.r_[0, rel_true - 1.0])                     # ∫(g/ḡ−1) dt, days

    # harmonic basis for the unknown-timing estimator, zero-mean over the baseline months
    w = 2 * np.pi * (EPOCH + pd.to_timedelta(days, unit="D")).dayofyear.to_numpy() / 365.25
    H = np.stack([np.sin(w), np.cos(w), np.sin(2 * w), np.cos(2 * w)], 1)
    in_base = np.isin(days, np.round(base_days).astype(int))
    H = H - H[in_base].mean(0)
    Hcum = np.vstack([np.zeros((1, 4)), np.cumsum(H, 0)])              # ∫ harmonics dt

    # ---- well increments (same rows/order as the twin file)
    wells = []
    for split in ("train", "val", "test"):
        f = D.well_frames[split].assign(h=z[f"wells_{split}"], day=month_mid_days(D.well_frames[split].month))
        wells.append(f)
    W = pd.concat(wells, ignore_index=True)
    rows = []  # (well index, F increment, G increment, Hcum increment (4), true Δh, lon, lat, row_a, row_b)
    wl = []
    for k, (sid, g) in enumerate(W.groupby("station_id")):
        g = g.sort_values("day")
        if len(g) < 8:
            continue
        j = int(np.clip(np.round((g.lat.iloc[0] - lat_a[0]) / (lat_a[1] - lat_a[0])), 0, len(lat_a) - 1))
        i = int(np.clip(np.round((g.lon.iloc[0] - lon_a[0]) / (lon_a[1] - lon_a[0])), 0, len(lon_a) - 1))
        d = np.round(g.day.to_numpy()).astype(int) - t0
        F = np.cumsum(np.r_[0, fr[kmon, j, i]])
        rows.append(pd.DataFrame({"w": len(wl), "dF": F[d[1:]] - F[d[:-1]], "dG": G_true[d[1:]] - G_true[d[:-1]],
                                  **{f"dH{q}": Hcum[d[1:], q] - Hcum[d[:-1], q] for q in range(4)},
                                  "i0": np.arange(len(d) - 1)}))
        wl.append((sid, g.lon.iloc[0], g.lat.iloc[0], g.h.to_numpy()))
    R = pd.concat(rows, ignore_index=True)
    lon_w = np.array([x[1] for x in wl]); lat_w = np.array([x[2] for x in wl])
    a_true_w = TW.cr_true(lon_w, lat_w) / TW.sy_true(lon_w, lat_w)
    b_true_w = TW.cp_true(lon_w, lat_w) / TW.sy_true(lon_w, lat_w)
    land_lon, land_lat = D.land_xy[:, 0], D.land_xy[:, 1]
    Bw = basis(lon_w, lat_w)
    Bi = Bw[R.w.to_numpy()]
    widx = R.w.to_numpy()
    print(f"{len(wl)} wells, {len(R)} increments; pooled basis {Bw.shape[1]} terms per field")
    # how well can the basis represent the truth at all? (lower bound for E2/E3 errors)
    proj = {k: rel_l2(Bw @ np.linalg.lstsq(Bw, t, rcond=None)[0], t) for k, t in (("a", a_true_w), ("b", b_true_w))}
    print(f"basis best fit to truth: c_R/S_y relL2 {proj['a']:.3f}, c_P/S_y relL2 {proj['b']:.3f}")

    out = {"basis_degree": DEG, "basis_best_fit_rel_l2": proj, "n_wells": len(wl), "n_increments": len(R), "noises_m": list(NOISES), "seeds": list(SEEDS),
           "E1_per_well_known_g": [], "E2_pooled_known_g": [], "E3_pooled_unknown_g": [], "GR_grace_mascon": []}
    for noise in NOISES:
        acc = {k: [] for k in ("E1", "E2", "E3")}
        for seed in SEEDS:
            rng = np.random.default_rng(seed)
            # noisy heads -> increments (noise enters both ends of each increment, as in the data)
            dh = np.concatenate([np.diff(h + noise * rng.standard_normal(len(h))) for *_, h in wl])
            # E1 per well
            a1, b1 = np.full(len(wl), np.nan), np.full(len(wl), np.nan)
            for k in range(len(wl)):
                s = widx == k
                X = np.c_[R.dF.to_numpy()[s], -R.dG.to_numpy()[s]]
                if np.linalg.matrix_rank(X) == 2:  # wells whose readings can't separate the two terms are skipped
                    a1[k], b1[k] = np.linalg.lstsq(X, dh[s], rcond=None)[0]
            ok = np.isfinite(a1)
            acc["E1"].append((rel_l2(a1[ok], a_true_w[ok]), corr(a1[ok], a_true_w[ok]),
                              rel_l2(b1[ok], b_true_w[ok]), corr(b1[ok], b_true_w[ok])))
            # E2 pooled, known timing
            X = np.c_[Bi * R.dF.to_numpy()[:, None], -Bi * R.dG.to_numpy()[:, None]]
            coef = np.linalg.lstsq(X, dh, rcond=None)[0]
            # scored at the well locations (where data exist); land-wide scores mix in extrapolation
            a2, b2 = Bw @ coef[: Bw.shape[1]], Bw @ coef[Bw.shape[1]:]
            acc["E2"].append((rel_l2(a2, a_true_w), corr(a2, a_true_w), rel_l2(b2, b_true_w), corr(b2, b_true_w)))
            # E3 pooled, unknown timing: alternate (fields | g) and (g | fields); start from a generic profile
            dHg = R[[f"dH{q}" for q in range(4)]].to_numpy()
            gam = np.array([0.0, 1.0, 0.0, 0.0])  # initial guess: cos(annual), i.e. not the true shape
            for _ in range(50):
                dGh = dHg @ gam
                X = np.c_[Bi * R.dF.to_numpy()[:, None], -Bi * dGh[:, None]]
                coef = np.linalg.lstsq(X, dh, rcond=None)[0]
                aw, bw = Bi @ coef[: Bi.shape[1]], Bi @ coef[Bi.shape[1]:]
                gam = np.linalg.lstsq(-bw[:, None] * dHg, dh - aw * R.dF.to_numpy(), rcond=None)[0]
            # fix the b·g scale ambiguity: the true profile's harmonic fit sets the scale
            gam_true = np.linalg.lstsq(H, rel_true - 1.0, rcond=None)[0]
            scale = float(gam @ gam_true / (gam @ gam))
            a3, b3 = Bw @ coef[: Bw.shape[1]], Bw @ coef[Bw.shape[1]:] / scale
            prof_corr = corr(H @ gam, rel_true - 1.0)
            acc["E3"].append((rel_l2(a3, a_true_w), corr(a3, a_true_w), rel_l2(b3, b_true_w), corr(b3, b_true_w),
                              prof_corr))
        for key, name in (("E1", "E1_per_well_known_g"), ("E2", "E2_pooled_known_g"), ("E3", "E3_pooled_unknown_g")):
            v = np.array(acc[key])
            rec = {"noise_m": noise, "recharge_over_sy_rel_l2": float(v[:, 0].mean()),
                   "recharge_over_sy_corr": float(v[:, 1].mean()), "pumping_over_sy_rel_l2": float(v[:, 2].mean()),
                   "pumping_over_sy_corr": float(v[:, 3].mean())}
            if key == "E3":
                rec["profile_corr"] = float(v[:, 4].mean())
            out[name].append(rec)
        e = {k: np.array(v).mean(0) for k, v in acc.items()}
        print(f"noise {noise:4.2f} m | c_R/S_y relL2 E1 {e['E1'][0]:.2f} E2 {e['E2'][0]:.2f} E3 {e['E3'][0]:.2f} | "
              f"c_P/S_y relL2 E1 {e['E1'][2]:.2f} E2 {e['E2'][2]:.2f} E3 {e['E3'][2]:.2f} | E3 timing corr {e['E3'][4]:+.2f}",
              flush=True)

    # ---- GRACE only: absolute mascon-mean recharge coefficient and pumping (known timing)
    grace = z["grace"]                        # (months, mascons) mm, noise-free truth
    sig = D.grace_sigma.numpy()
    mids = D.operator.mascon_ids
    labels = TW._labels(D)
    cell_m = cell_to_mascon(land_lat, land_lon, labels)
    gm = np.round(month_mid_days(D.grace_months)).astype(int) - t0
    for noise_on in (False, True):
        res = []
        for seed in SEEDS:
            rng = np.random.default_rng(seed)
            gobs = grace + (sig * rng.standard_normal(grace.shape) if noise_on else 0.0)
            for c, m in enumerate(mids):
                sel = cell_m == m
                jj = np.round((land_lat[sel] - lat_a[0]) / (lat_a[1] - lat_a[0])).astype(int)
                ii = np.round((land_lon[sel] - lon_a[0]) / (lon_a[1] - lon_a[0])).astype(int)
                Fm = np.cumsum(np.r_[0, fr[kmon][:, jj, ii].mean(1)])     # mascon-mean ∫ f_R'
                ok = np.isfinite(gobs[:, c])
                d = gm[ok]
                y = np.diff(gobs[ok, c]) / 1000.0                          # m of water
                X = np.c_[Fm[d[1:]] - Fm[d[:-1]], -(G_true[d[1:]] - G_true[d[:-1]])]
                cr_hat, cp_hat = np.linalg.lstsq(X, y, rcond=None)[0]
                wts = np.cos(np.deg2rad(land_lat[sel]))
                res.append((m, cr_hat, np.average(TW.cr_true(land_lon[sel], land_lat[sel]), weights=wts),
                            cp_hat / TW.MM_PER_YR, np.average(TW.cp_true_mm_yr(land_lon[sel], land_lat[sel]), weights=wts)))
        r = np.array(res)
        rec = {"grace_noise": "real sigma" if noise_on else "none",
               "recharge_coef_rel_l2": rel_l2(r[:, 1], r[:, 2]), "recharge_coef_corr": corr(r[:, 1], r[:, 2]),
               "pumping_mm_yr_rel_l2": rel_l2(r[:, 3], r[:, 4]), "pumping_corr": corr(r[:, 3], r[:, 4]),
               "pumping_mean_bias_pct": float(100 * (r[:, 3].mean() - r[:, 4].mean()) / r[:, 4].mean()),
               "per_mascon_seed0": [{"mascon": int(x[0]), "cr_hat": round(float(x[1]), 3), "cr_true": round(float(x[2]), 3),
                                     "cp_hat": round(float(x[3]), 1), "cp_true": round(float(x[4]), 1)}
                                    for x in r[: len(mids)]]}
        out["GR_grace_mascon"].append(rec)
        print(f"GRACE only ({rec['grace_noise']}): mascon recharge coef relL2 {rec['recharge_coef_rel_l2']:.2f}, "
              f"pumping relL2 {rec['pumping_mm_yr_rel_l2']:.2f}, bias {rec['pumping_mean_bias_pct']:+.0f}%")

    path = RESULTS_DIR / f"identifiability_deg{DEG}.json"
    path.write_text(json.dumps(out, indent=2))
    print(f"saved {path.name}")


if __name__ == "__main__":
    main()
