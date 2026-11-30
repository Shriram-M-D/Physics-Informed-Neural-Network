"""Train the regional inverse aquifer PINN (Phase 6, gap G1) on real Karnataka data.

Usage:  python scripts/train_aquifer.py [--config configs/pinn_inverse.yaml] [--iters N]

Outputs
  runs/<run_id>/{config.json, losses.json, metrics.json, model.pt}
  results/predictions_wells.csv  (rows for model "pinn_inverse", task "simulation_ungauged")
  results/metrics.json           (row for "pinn_inverse", comparable with Task S baselines)
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from aquifer_pinn.config import BACKEND_DIR, PROCESSED_DIR, RESULTS_DIR, Run, load_yaml
from aquifer_pinn.data.assemble import build
from aquifer_pinn.evaluation import metrics as M
from aquifer_pinn.models.aquifer import AquiferPINN
from aquifer_pinn.physics.boussinesq import residual
from aquifer_pinn.physics.grace_operator import grace_loss

MODEL_ID = "pinn_inverse"
TASK = "simulation_ungauged"


def per_well_scores(frame: pd.DataFrame, pred: np.ndarray, min_obs: int = 8) -> pd.DataFrame:
    f = frame.assign(pred=pred)
    rows = []
    for sid, g in f.groupby("station_id"):
        if len(g) < min_obs or g.dh_m.std() == 0:
            continue
        rows.append({"station_id": sid, "nse": M.nse(g.pred, g.dh_m), "kge": M.kge(g.pred, g.dh_m),
                     "rmse": M.rmse(g.pred, g.dh_m)})
    return pd.DataFrame(rows)


def inject_twin(D, well_noise: float, rng: np.random.Generator) -> None:
    """Replace D's well and GRACE observations by the synthetic twin's. Train/val wells get noise
    (val drives early stopping, so it must be as noisy as train); test wells stay noise-free so test
    scores measure recovery of the true head field. GRACE gets N(0, real σ) noise when well_noise > 0."""
    z = np.load(PROCESSED_DIR / "twin" / "twin_truth.npz")
    for split in ("train", "val", "test"):
        v = z[f"wells_{split}"].astype(np.float64)
        if split != "test" and well_noise > 0:
            v = v + well_noise * rng.standard_normal(v.shape)
        D.well_frames[split] = D.well_frames[split].assign(dh_m=v)
        D.wells[split]["dh"] = torch.tensor(v[:, None], dtype=torch.float32, device=D.wells[split]["dh"].device)
    g = z["grace"].astype(np.float64)
    if well_noise > 0:
        g = g + D.grace_sigma.cpu().numpy() * rng.standard_normal(g.shape)
    D.grace_obs = torch.tensor(g, dtype=torch.float32, device=D.grace_obs.device)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(BACKEND_DIR / "configs" / "pinn_inverse.yaml"))
    ap.add_argument("--iters", type=int, default=None)
    ap.add_argument("--twin", action="store_true", help="train on the synthetic twin (scripts/make_twin.py)")
    ap.add_argument("--well-noise", type=float, default=0.0, help="twin: Gaussian well noise std [m]")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                    help="override a config value, e.g. --set weights.pde=10 (value parsed as YAML)")
    ap.add_argument("--tag", default="", help="suffix for the run name")
    a = ap.parse_args()
    cfg = load_yaml(a.config)
    for kv in a.set:
        import yaml

        key, val = kv.split("=", 1)
        *path, leaf = key.split(".")
        node = cfg
        for k in path:
            node = node[k]
        if leaf not in node:
            raise KeyError(f"--set {key}: no such config key")
        node[leaf] = yaml.safe_load(val)
    if a.set:
        cfg["overrides"] = a.set
    if a.tag:
        cfg["name"] = f"{cfg['name']}_{a.tag}"
    if a.iters:
        cfg["train"]["iters"] = a.iters
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(cfg["seed"])
    rng = np.random.default_rng(cfg["seed"])

    D = build(period=tuple(cfg["period"]), device=dev, **cfg["data"])
    print(f"device {dev} | wells {D.meta['n_wells']} | GRACE months {D.meta['n_grace_months']} "
          f"| mascons {D.meta['mascons']} | operator points {D.meta['n_operator_points']}", flush=True)
    if a.twin:
        cfg["name"] = f"{cfg['name']}_twin_n{a.well_noise:g}"
        cfg["twin"] = {"well_noise_m": a.well_noise, "grace_noise": "real sigma" if a.well_noise > 0 else "none"}
        inject_twin(D, a.well_noise, np.random.default_rng(cfg["seed"] + 1000))
    run = Run(cfg["name"], cfg | {"data_meta": D.meta})

    ph, mc, tr, wts = cfg["physics"], cfg["model"], cfg["train"], cfg["weights"]
    model = AquiferPINN(D.geo.tau, D.geo.t_c, mc["width"], mc["depth"], mc["fourier_sigma"], mc["n_fourier"],
                        tuple(ph["sy_range"]), ph["cr_max"], ph["cp_scale"], seed=cfg["seed"]).to(dev)
    s_h = D.scales.s_h
    T_const = ph["transmissivity"]
    if a.twin:
        from aquifer_pinn.data.twin import apply_oracles

        oracles = apply_oracles(model, D, ph)  # diagnostic ablations only; empty for normal twin runs
        if oracles:
            print(f"ORACLE (twin diagnostic): true {', '.join(oracles)} supplied", flush=True)
    elif ph.get("pumping_profile", "learned") != "learned" or ph.get("recharge_coef", "learned") != "learned":
        raise ValueError("twin_truth oracles are only meaningful with --twin")

    # JJAS months within the period, for the monsoon pumping prior
    t_all = torch.linspace(-1, 1, 400, device=dev)[:, None]
    days = t_all[:, 0].cpu().numpy() * D.geo.tau + D.geo.t_c
    mon = (pd.Timestamp("2013-01-01") + pd.to_timedelta(days, unit="D")).month
    t_jjas = t_all[torch.as_tensor(np.isin(mon, [6, 7, 8, 9]), device=dev)]

    wtr = D.wells["train"]
    grace_ok = torch.isfinite(D.grace_obs).any(1).nonzero()[:, 0]
    state = {}

    def resample():
        xyt = D.sample_collocation(tr["n_collocation"], rng, dev)
        state["col"], state["fr"] = xyt, D.lookup_fr(xyt)

    resample()

    integral = ph.get("residual", "pointwise") == "integral"
    if integral:  # G1 redesign: monthly integral water balance (physics/water_balance.py)
        from aquifer_pinn.physics.water_balance import MonthGrid, integral_residual

        mg = MonthGrid(tuple(cfg["period"]), D.geo.t_hat, device=dev)
        W = int(ph["window_months"])
        r_ref = ph["pde_scale_m_per_day"] * float(mg.days.mean()) * W  # 1 mm/day over the window, m

        def resample_integral():
            xyt = D.sample_collocation(tr["n_collocation"], rng, dev).detach()
            k0 = torch.tensor(rng.integers(0, mg.n - W + 1, len(xyt)), device=dev)
            idx = k0[:, None] + torch.arange(W, device=dev)[None]
            pts = torch.cat([xyt[:, :2].repeat_interleave(W, 0), mg.t_mid[idx].reshape(-1, 1)], 1)
            state["ixy"], state["k0"] = xyt[:, :2], k0
            state["ifr"] = D.lookup_fr(pts).reshape(len(xyt), W)

        resample_integral()

    well_balance = wts.get("well_balance", 0.0) > 0
    if well_balance:  # observation-anchored water balance on consecutive TRAIN-well readings
        if not integral:
            raise ValueError("weights.well_balance needs physics.residual: integral (uses the month grid)")
        from aquifer_pinn.physics.water_balance import ObservedIncrements

        incs = ObservedIncrements(D.well_frames["train"], D, mg, device=dev)
        inc_ref = ph["pde_scale_m_per_day"] * incs.span_days  # 1 mm/day over each interval, m
        print(f"well balance: {incs.n} increments from train wells", flush=True)

    def losses():
        out = {}
        out["wells"] = ((model.u(wtr["xyt"]) * s_h - wtr["dh"]) ** 2).mean() / s_h**2

        idx = grace_ok[torch.randint(len(grace_ok), (tr["grace_months_per_step"],), device=dev)]
        npts = len(D.grace_xy)
        xy = D.grace_xy.repeat(len(idx), 1)
        t = D.grace_t[idx].repeat_interleave(npts)[:, None]
        dh = model.u(torch.cat([xy, t], 1)) * s_h                       # m
        sy = model.specific_yield(D.grace_xy).repeat(len(idx), 1)
        field = (1000.0 * sy * dh).reshape(len(idx), npts).T            # (npts, k) mm
        pred = D.operator(field).T                                     # (k, M)
        out["grace"] = grace_loss(pred, D.grace_obs[idx], D.grace_sigma[idx])

        if integral:
            r = integral_residual(model, state["ixy"], state["k0"], W, mg, state["ifr"], D.baseline_t, s_h,
                                  T_const, D.geo.Lx, D.geo.Ly, lateral=ph.get("lateral", True))
            out["pde"] = (r / r_ref).pow(2).mean()
        else:
            col = state["col"]
            u = model.u(col)
            Sy = model.specific_yield(col[:, :2])
            N = model.net_source(col, state["fr"], D.baseline_t)
            T = torch.full_like(u, T_const)
            # normalise by the residual produced by a 1 mm/day source, so all losses start O(1)
            r_scale = D.scales.source * ph["pde_scale_m_per_day"]
            out["pde"] = (residual(u, col, Sy, T, N, D.scales) / r_scale).pow(2).mean()

        if well_balance:
            out["well_balance"] = (incs.residual(model, D.baseline_t) / inc_ref).pow(2).mean()
        out["monsoon_prior"] = model.relative_profile(t_jjas, D.baseline_t).pow(2).mean()
        if "source_prior" in wts:
            # weak log-space prior on recharge coefficient and pumping intensity, so the PDE cannot
            # explain the seasonal cycle by collapsing both sources to zero (v1 failure mode)
            xy = state["col"][:, :2].detach()
            cp_ref = ph["cp_ref_mm_per_yr"] / 1000.0 / 365.25
            out["source_prior"] = (torch.log(model.recharge_coef(xy) / ph["cr_ref"]).pow(2).mean()
                                   + torch.log(model.pumping_intensity(xy) / cp_ref).pow(2).mean())
        return out

    params = list(model.parameters())
    opt = torch.optim.Adam(params, lr=tr["lr"])
    sched = torch.optim.lr_scheduler.StepLR(opt, tr["lr_decay_every"], tr["lr_decay_gamma"])
    hist = {"iterations": [], "terms": list(wts), "losses": {k: [] for k in wts}, "weights": {k: [] for k in wts},
            "val_nse_pooled": []}
    wva = D.wells["val"]
    best = {"nse": -np.inf, "it": None, "state": None}
    t0 = time.time()
    for it in range(tr["iters"] + 1):
        if it and it % tr["resample_every"] == 0:
            resample()
            if integral:
                resample_integral()
        opt.zero_grad(set_to_none=True)
        L = losses()
        # curriculum: data-only warm-up, then ramp the physics + prior terms in linearly (avoids the
        # trivial flat-field / zero-source solution that a full-strength PDE term drives to)
        ramp = min(max((it - tr["warmup_iters"]) / max(tr["ramp_iters"], 1), 0.0), 1.0)
        eff = {k: wts[k] * (ramp if k in ("pde", "monsoon_prior", "source_prior", "well_balance") else 1.0)
               for k in wts}
        total = sum(eff[k] * v for k, v in L.items())
        total.backward()
        opt.step()
        sched.step()
        if it % tr["log_every"] == 0:
            with torch.no_grad():
                pv = (model.u(wva["xyt"]) * s_h).cpu().numpy().ravel()
            vn = M.nse(pv, wva["dh"].cpu().numpy().ravel())
            hist["iterations"].append(it)
            hist["val_nse_pooled"].append(vn)
            # early stopping on validation wells, only once the physics is fully on
            if tr.get("early_stopping") and ramp >= 1.0 and vn > best["nse"]:
                best.update(nse=vn, it=it, state={k: v.detach().clone() for k, v in model.state_dict().items()})
            for k, v in L.items():
                hist["losses"][k].append(float(v.detach()))
                hist["weights"][k].append(eff[k])
            print(f"[{it:>6}] total={float(total.detach()):.3e} " +
                  " ".join(f"{k}={float(v.detach()):.3e}" for k, v in L.items()) +
                  f" | val pooled NSE={vn:.3f} | {time.time()-t0:.0f}s", flush=True)
    hist["seconds"] = time.time() - t0
    if best["state"] is not None:
        model.load_state_dict(best["state"])
        print(f"early stopping: restored iter {best['it']} (val pooled NSE {best['nse']:.3f})", flush=True)
    hist["best_iter"] = best["it"]

    # ---------------- evaluation
    model.eval()
    res = {}
    for split in ("train", "val", "test"):
        w = D.wells[split]
        with torch.no_grad():
            p = (model.u(w["xyt"]) * s_h).cpu().numpy().ravel()
        f = D.well_frames[split]
        pw = per_well_scores(f, p)
        res[split] = {"rmse_head_m": M.rmse(p, f.dh_m), "nse_pooled": M.nse(p, f.dh_m),
                      "nse": float(pw.nse.median()) if len(pw) else None,
                      "kge": float(pw.kge.median()) if len(pw) else None, "n_wells_scored": int(len(pw)),
                      "n_points": int(len(f))}
        if split == "test":
            test_pred = f[["station_id", "month"]].assign(model=MODEL_ID, value=p, task=TASK)
    # GRACE fit over all months
    with torch.no_grad():
        npts = len(D.grace_xy)
        sy = model.specific_yield(D.grace_xy)
        preds = []
        for k in range(len(D.grace_t)):
            xyt = torch.cat([D.grace_xy, D.grace_t[k].repeat(npts)[:, None]], 1)
            preds.append(D.operator((1000 * sy * model.u(xyt) * s_h)[:, 0]))
        gp = torch.stack(preds).cpu().numpy()
    go, gs = D.grace_obs.cpu().numpy(), D.grace_sigma.cpu().numpy()
    ok = np.isfinite(go)
    res["grace"] = {"rmse_gws_mm": float(np.sqrt(np.mean((gp[ok] - go[ok]) ** 2))),
                    "rmse_over_sigma": float(np.sqrt(np.mean(((gp[ok] - go[ok]) / gs[ok]) ** 2))),
                    "nse_pooled": M.nse(gp[ok], go[ok])}
    with torch.no_grad():
        land = torch.tensor(D.geo.to_hat(D.land_xy[:, 0], D.land_xy[:, 1], np.zeros(len(D.land_xy)))[:, :2], device=dev)
        res["fields"] = {
            "specific_yield_median": float(model.specific_yield(land).median()),
            "recharge_coef_median": float(model.recharge_coef(land).median()),
            "pumping_mm_per_yr_median": float(model.pumping_intensity(land).median() * 365.25 * 1000),
        }
    if a.twin:
        from aquifer_pinn.data.twin import score_recovery

        res["twin"] = score_recovery(model, D, ph["cp_ref_mm_per_yr"], ph["cr_ref"])
    print("\n" + json.dumps(res, indent=2))

    run.save_json("losses.json", hist | {"run_id": run.run_id, "model": MODEL_ID, "config": Path(a.config).resolve().relative_to(BACKEND_DIR).as_posix()})
    run.save_json("metrics.json", res)
    torch.save(model.state_dict(), run.dir / "model.pt")
    if a.twin:  # synthetic data: never touch the shared real-data results
        print(f"saved run {run.run_id}")
        return

    # merge into shared results (replace previous rows for this model)
    pp = RESULTS_DIR / "predictions_wells.csv"
    old = pd.read_csv(pp) if pp.exists() else pd.DataFrame()
    if len(old):
        old = old[old.model != MODEL_ID]
    pd.concat([old, test_pred], ignore_index=True).to_csv(pp, index=False)
    mp = RESULTS_DIR / "metrics.json"
    m = json.loads(mp.read_text()) if mp.exists() else {"split": "test", "metrics": []}
    m["metrics"] = [r for r in m["metrics"] if r["model"] != MODEL_ID] + [{
        "model": MODEL_ID, "task": TASK, "run_id": run.run_id,
        "nse": res["test"]["nse"], "kge": res["test"]["kge"], "rmse_head_m": res["test"]["rmse_head_m"],
        "rmse_gws_mm": res["grace"]["rmse_gws_mm"], "rmse_over_sigma": res["grace"]["rmse_over_sigma"],
        "skill_vs_persistence": None, "e_loc": None, "e_glob": None, "violation_rate": 0.0,
        "crps": None, "coverage_90": None, "nse_pooled": res["test"]["nse_pooled"],
        "n_points": res["test"]["n_points"], "n_wells_scored": res["test"]["n_wells_scored"],
    }]
    mp.write_text(json.dumps(m, indent=2, default=float))
    print(f"saved run {run.run_id}")


if __name__ == "__main__":
    main()
