"""
Training loop for R6 PirateNet-PINN (dh_m anomaly target, physical-unit PDE, GRACE mass balance).

  python src/training/train_r6.py --seed 0 --name r6_pirate_pinn
  python src/training/train_r6.py --seed 1 --ablate no_pde      # ablations: no_pde, no_grace_loss, no_grace_input, no_dem
  python src/training/train_r6.py --mode forecast               # gauged 1-3 step forecast protocol (months > 2019-12)

Key properties
  * target is dh_m (anomaly), normalised with TRAIN statistics only
  * PDE residual is non-dimensionalised by a fixed flux scale and is NEVER clamped
  * data / PDE / GRACE terms balanced by gradient norms (adaptive, EMA-smoothed)
  * val stations (spatially disjoint) drive early stopping; test stations are touched only at the end
  * live state is written to src/dashboard/active_runs/<run_id>.json (removed on exit)
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

PROJECT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT / "src"))

from data.loader import GroundwaterDataset, VALID_MASCONS                     # noqa: E402
from models.pirate_pinn import PirateGWPINN, DEFAULT_R6_CONFIG, F0_M_PER_DAY   # noqa: E402
from training.metrics import evaluate, nse_pooled, per_station_nse, rmse      # noqa: E402

ACTIVE_DIR = PROJECT / "src" / "dashboard" / "active_runs"
RESEARCH_LOG = PROJECT / "documents" / "research_log.md"


# ── utilities ──────────────────────────────────────────────────────────────────

def set_seed(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)


def pick_device(pref: str) -> str:
    if pref != "auto":
        return pref
    return "cpu"       # measured faster than MPS for this model size (0.29 vs 0.45 s/iter)


def pde_ramp(it, warmup, ramp):
    if it < warmup:
        return 0.0
    return min(1.0, (it - warmup) / max(ramp, 1))


class ActiveRun:
    """Heartbeat file read by the dashboard. Exists only while this process is training."""

    def __init__(self, run_id, run_dir, cfg, n_params, stage="train"):
        ACTIVE_DIR.mkdir(parents=True, exist_ok=True)
        self.path = ACTIVE_DIR / f"{run_id}.json"
        self.info = {
            "run_id": run_id, "run_dir": str(run_dir), "pid": os.getpid(),
            "config": {"name": cfg["name"], "config": {"train": cfg["train"]}},
            "losses_path": str(Path(run_dir) / "losses.json"),
            "architecture": f"PirateNet-PINN ({cfg['model'].get('n_blocks', 3)} blocks, width {cfg['model'].get('width', 128)}), "
                            f"target={cfg.get('target', 'dh_m')}, mode={cfg.get('mode', 'simulation')}",
            "n_params": n_params, "seed": cfg["seed"], "stage": stage, "started": time.time(),
        }
        self.beat()

    def beat(self, stage=None):
        if stage:
            self.info["stage"] = stage
        self.info["mtime"] = time.time()
        tmp = self.path.with_suffix(".tmp")
        with open(tmp, "w") as f:
            json.dump(self.info, f)
        os.replace(tmp, self.path)

    def close(self):
        try:
            self.path.unlink()
        except FileNotFoundError:
            pass


def grad_norm(loss, params):
    g = torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True)
    return torch.sqrt(sum((x.detach() ** 2).sum() for x in g if x is not None) + 1e-30)


# ── GRACE mass-balance (physical water depth) ──────────────────────────────────

def grace_storage(model, grid, grace_t, n_pts, fixed=False):
    """S[m, k] = mean over n_pts points in mascon k of Sy(x) * dh(x, t_m)   [m of water], all GRACE months at once."""
    dev = grid["lat_n"].device
    las, los = [], []
    for k in range(len(VALID_MASCONS)):
        pts = torch.nonzero(grid["mascon_idx"] == k).squeeze(-1)
        sel = pts[:n_pts] if fixed else pts[torch.randperm(pts.shape[0], device=dev)[:n_pts]]
        las.append(grid["lat_n"][sel]); los.append(grid["lon_n"][sel])
    n_per = [x.shape[0] for x in las]
    la, lo = torch.cat(las), torch.cat(los)
    M = grace_t.shape[0]
    LA, LO = la.repeat(M), lo.repeat(M)
    T = grace_t.repeat_interleave(la.shape[0])
    h = model.denorm(model(LA, LO, T))
    sy, _, _ = model.params(LA, LO, T)
    sh = (sy * h).reshape(M, la.shape[0])
    cols, o = [], 0
    for n in n_per:
        cols.append(sh[:, o:o + n].mean(1)); o += n
    return torch.stack(cols, 1)                                                    # (M, K)


def grace_mass_loss(model, ds, grid, gws_m, grace_t, n_pts, mode="pattern", sigma0=0.10):
    """GRACE mass balance in PHYSICAL water depth: eta * mean_x[Sy(x) dh(x,t)] vs GWS [m].
    eta >= 1 is a learned storage-amplification factor (GRACE sees storage the shallow CGWB wells do not).
    mode 'pattern': Huber on the monthly misfit (sigma0 = 0.10 m ~ GWS std, i.e. a SOFT constraint).
    mode 'variance': only the temporal std of the mascon-mean storage is matched (no timing constraint)."""
    S = model.field.eta * grace_storage(model, grid, grace_t, n_pts)
    if mode == "variance":
        return (((S.std(0) - gws_m.std(0)) / 0.03) ** 2).mean()
    return F.huber_loss(S / sigma0, gws_m / sigma0, delta=1.0)


@torch.no_grad()
def grace_fit_diagnostics(model, ds, grid, gws_m, sig_m, grace_t):
    """RMSE (mm) of eta*mascon-mean(Sy*dh) vs GWS over all 85 months x 6 mascons, RMSE/sigma, correlation."""
    S = (model.field.eta * grace_storage(model, grid, grace_t, 10_000, fixed=True)).cpu().numpy()
    G, sg = gws_m.cpu().numpy(), sig_m.cpu().numpy()
    err = S - G
    corr = float(np.corrcoef(S.ravel(), G.ravel())[0, 1])
    return {"rmse_gws_mm": float(np.sqrt(np.mean(err ** 2)) * 1000.0),
            "rmse_over_sigma": float(np.sqrt(np.mean(err ** 2)) / np.sqrt(np.mean(sg ** 2))),
            "gws_std_mm": float(G.std() * 1000.0), "storage_std_mm": float(S.std() * 1000.0), "corr_storage_gws": corr,
            "eta_storage_amplification": float(model.field.eta)}


@torch.no_grad()
def predict(model, ds, split_dict, device, batch=20000):
    out = []
    n = len(split_dict["lat_n"])
    for i in range(0, n, batch):
        sl = slice(i, i + batch)
        la = torch.tensor(split_dict["lat_n"][sl], dtype=torch.float32, device=device)
        lo = torch.tensor(split_dict["lon_n"][sl], dtype=torch.float32, device=device)
        t = torch.tensor(split_dict["t_norm"][sl], dtype=torch.float32, device=device)
        out.append(model.denorm(model(la, lo, t)).cpu().numpy())
    return np.concatenate(out)


def pde_diagnostics(model, ds, device, n=3000):
    col = ds.sample_collocation_masked(n, device)
    d = model.pde_terms(col["lat_n"], col["lon_n"], col["t_norm"])
    res = ((d["storage"] - d["diffusion"] - d["source"]) / F0_M_PER_DAY).detach()
    stor = (d["storage"] / F0_M_PER_DAY).detach()
    return {
        "pde_rmse_nd": float(res.pow(2).mean().sqrt()),
        "pde_max_abs_nd": float(res.abs().max()),
        "storage_flux_rms_nd": float(stor.pow(2).mean().sqrt()),
        "pde_rmse_over_storage_rms": float(res.pow(2).mean().sqrt() / stor.pow(2).mean().sqrt().clamp_min(1e-12)),
        "E_rms_nd": float((d["E"].detach() * 1e-3 / F0_M_PER_DAY).pow(2).mean().sqrt()),
        "physical_RminusP_explains_storage_frac": float(1.0 - ((d["storage"] - d["source_physical"]).detach() / F0_M_PER_DAY).pow(2).mean().sqrt() / stor.pow(2).mean().sqrt().clamp_min(1e-12)),
        "diffusion_over_storage_rms": float((d["diffusion"].detach().pow(2).mean().sqrt() / d["storage"].detach().pow(2).mean().sqrt().clamp_min(1e-12))),
        "sy_mean": float(d["sy"].mean()), "sy_min": float(d["sy"].min()), "sy_max": float(d["sy"].max()),
        "recharge_mm_day_mean": float(d["cr"].mean()), "pumping_mm_day_mean": float(d["cp"].mean()),
        "T_m2_day_mean": float(d["T"].mean()),
    }


def rows_to_tensors(rows, device):
    f = lambda k, dt=torch.float32: torch.tensor(rows[k], dtype=dt, device=device)
    return {"lat_n": f("lat_n"), "lon_n": f("lon_n"), "t_norm": f("t_norm"), "dh_norm": f("dh_norm"), "dh_m": f("dh_m")}


def causal_grace(grace_u, grace_t, issue_t):
    """Freeze GRACE after the issue date (hold last known row): a forecast may not see future GRACE."""
    idx = int((grace_t <= issue_t + 1e-9).nonzero().max())
    g = grace_u.clone()
    g[idx + 1:] = grace_u[idx]
    return g


def month_t(ds, month):
    from data.loader import month_to_day
    return month_to_day(month) / ds.norm["t_scale"]


def forecast_scores(df):
    """Baseline protocol (verified against backend/results/metrics.json): pooled NSE/RMSE over all rows;
    median per-station NSE/KGE over stations that have all 3 forecast months."""
    from training.metrics import per_station_kge
    o, p, sid = df["obs"].values, df["pred"].values, df["station_id"].values
    cnt = df.groupby("station_id")["obs"].transform("count").values
    m3 = cnt >= 3
    return {"nse_pooled": float(nse_pooled(o, p)), "rmse_head_m": float(rmse(o, p)),
            "nse": float(per_station_nse(o[m3], p[m3], sid[m3])), "kge": float(per_station_kge(o[m3], p[m3], sid[m3])),
            "n_points": int(len(o)), "n_wells_scored": int(len(np.unique(sid[m3]))),
            **{k: v for k, v in __import__("training.metrics", fromlist=["x"]).temporal_anomaly_scores(o, p, sid).items()}}


def pretrain_on_synth(model, ds, synth_path, scfg, device, jitter_km=30.0):
    """Phase 1 of Experiment 2: data-only fit on synthetic wells (Huber + coordinate jitter), same normalisation as the real data."""
    z = np.load(synth_path)
    f = lambda k: torch.tensor(z[k], dtype=torch.float32, device=device)
    la, lo, t = f("lat_n"), f("lon_n"), f("t_norm")
    y = ((f("dh_m") - model.g_dh_mean) / model.g_dh_std)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=scfg.get("lr", 1e-3), weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=scfg["iters"])
    n = y.shape[0]
    for it in range(scfg["iters"]):
        idx = torch.randperm(n, device=device)[:8192]
        a = la[idx] + torch.randn(len(idx), device=device) * (jitter_km * 1e3 / float(ds.lat_span_m))
        b = lo[idx] + torch.randn(len(idx), device=device) * (jitter_km * 1e3 / float(ds.lon_span_m))
        loss = F.huber_loss(model(a, b, t[idx]), y[idx], delta=1.0)
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(params, 5.0); opt.step(); sched.step()
        if it % 200 == 0:
            print(f"[r6] synth pretrain {it}/{scfg['iters']} loss {float(loss):.4f}", flush=True)


# ── main ───────────────────────────────────────────────────────────────────────

def train(cfg: dict, device: str = "cpu", quiet: bool = False):
    seed = cfg["seed"]
    set_seed(seed)
    torch.set_num_threads(int(os.environ.get("R6_THREADS", "4")))
    tcfg, wcfg = cfg["train"], cfg["loss_weights"]
    ablate = set(cfg.get("ablate", []))
    mcfg = dict(cfg["model"])
    if "no_grace_input" in ablate:
        mcfg["use_grace"] = False
    if "no_dem" in ablate:
        mcfg["use_dem"] = False

    ds = GroundwaterDataset(device=device)
    mode = cfg.get("mode", "simulation")
    fc = cfg.get("forecast", {"train_end": "2018-12", "val_start": "2019-01", "val_end": "2019-12", "issue": "2019-12"})
    if mode == "forecast":
        ablate.add("no_grace_loss")        # GRACE loss would inject post-issue information
        mcfg["use_abs_time"] = False
        r0 = ds.get_rows(lambda d: d.month <= fc["train_end"])
        fnorm = (float(r0["dh_m"].mean()), float(r0["dh_m"].std()))
        tr_rows = ds.get_rows(lambda d: d.month <= fc["train_end"], norm=fnorm)
        wv = ds.get_rows(lambda d: (d.month >= fc["val_start"]) & (d.month <= fc["val_end"]), norm=fnorm)
        model = PirateGWPINN.from_dataset(ds, mcfg, seed=seed, norm_override=fnorm).to(device)
        wt = rows_to_tensors(tr_rows, device)
    else:
        model = PirateGWPINN.from_dataset(ds, mcfg, seed=seed).to(device)
        wt = ds.get_well_tensors("train", device)
        wv = ds.wells_val
    oof_rows = None
    fold = cfg.get("fold")
    if fold and mode == "simulation":
        # spatial K-fold over TRAIN stations: this run trains on the other folds and predicts the held-out fold (out-of-fold predictions)
        sids = ds.wells_train["station_id"]
        uniq = np.array(sorted(set(sids)))
        order = np.random.default_rng(fold.get("seed", 1234)).permutation(len(uniq))
        fmap = {u: int(i % fold["n"]) for i, u in zip(range(len(uniq)), uniq[order])}
        in_fold = np.array([fmap[x] == fold["k"] for x in sids])
        keep = torch.tensor(~in_fold, device=device)
        wt = {k: v[keep] for k, v in wt.items()}
        oof_rows = np.where(in_fold)[0]
        print(f"[r6] fold {fold['k']}/{fold['n']}: train rows {int((~in_fold).sum())}, held-out rows {len(oof_rows)}", flush=True)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    params = [p for p in model.parameters() if p.requires_grad]
    grid = ds.get_mascon_grid(device)
    gws_m, sig_m = ds.get_gws_tensor(device)
    _, grace_t = ds.get_grace_tensor(device)
    gws_ok = torch.isfinite(gws_m).all()
    gw_w = float(tcfg.get("gwells_weight", 0.0))
    gw_cells = None
    if gw_w > 0 and mode == "simulation":
        # Experiment 3: mascon-scale loss. For each (mascon, month) cell, the mean predicted anomaly over TRAIN wells in the mascon should match
        # c_k * GWS_k(month); c_k (m of head per m of GRACE water) is fitted on TRAIN observations only. Mascon assignment: protocol_eval rule.
        from training.protocol_eval import load_mascon_assignment
        import pandas as _pd
        mas = load_mascon_assignment(ds._df)
        sid_row = ds.wells_train["station_id"]
        k_row = np.array([(-1 if mas.get(sx) is None else VALID_MASCONS.index(int(str(mas.get(sx))[1:]))) for sx in sid_row])
        gt_np = grace_t.cpu().numpy()
        gi_row = np.array([int(np.argmin(np.abs(gt_np - tn))) for tn in ds.wells_train["t_norm"]])
        dh_row = ds.wells_train["dh_m"]
        G = gws_m.cpu().numpy()
        dfc = _pd.DataFrame({"k": k_row, "g": gi_row, "dh": dh_row, "r": np.arange(len(k_row))})
        dfc = dfc[dfc.k >= 0]
        agg = dfc.groupby(["k", "g"]).agg(dh=("dh", "mean"), n=("r", "size")).reset_index()
        agg = agg[agg.n >= 5]
        c = {}
        for k in range(len(VALID_MASCONS)):
            a = agg[agg.k == k]
            gk = G[a.g.values, k]
            c[k] = float((a.dh.values * gk).sum() / max((gk ** 2).sum(), 1e-9)) if len(a) else 0.0
        rows_by_cell = dfc.groupby(["k", "g"])["r"].apply(lambda x: x.values)
        gw_cells = [(torch.tensor(rows_by_cell[(int(r.k), int(r.g))], device=device), float(c[int(r.k)] * G[int(r.g), int(r.k)]))
                    for r in agg.itertuples()]
        print(f"[r6] gwells loss: {len(gw_cells)} (mascon,month) cells, scales c_k = {[round(v, 2) for v in c.values()]}, weight {gw_w}", flush=True)
    grace_u0 = model.grace_u.clone()
    grace_val = causal_grace(grace_u0, grace_t, month_t(ds, fc["train_end"])) if mode == "forecast" else grace_u0

    synth = cfg.get("synth")
    if synth:
        pretrain_on_synth(model, ds, synth["path"], synth, device)
        if synth.get("arm") == "B":
            tcfg = dict(tcfg); tcfg["lr"] = synth.get("finetune_lr", tcfg["lr"])
    opt = torch.optim.AdamW(params, lr=tcfg["lr"], weight_decay=tcfg["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=tcfg["iters"]) if tcfg["lr_schedule"] == "cosine" else None

    ts = datetime.now().strftime("%Y%m%d-%H%M%S")
    run_id = f"{ts}_{cfg['name']}_s{seed}"
    run_dir = PROJECT / "backend" / "runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    with open(run_dir / "config.json", "w") as f:
        json.dump({"run_id": run_id, "name": cfg["name"], "config": cfg}, f, indent=2)
    active = ActiveRun(run_id, run_dir, cfg, n_params)
    print(f"[r6] run={run_id} device={device} params={n_params:,}", flush=True)

    lam_pde, lam_gr = 1.0, 1.0
    best, best_state, bad = -1e18, None, 0
    all_losses, t0 = [], time.time()
    if synth and synth.get("arm") == "C":        # synthetic only: no fine-tuning on real wells
        best_state = copy.deepcopy(model.state_dict()); torch.save(best_state, run_dir / "best_model.pt")
        tcfg = dict(tcfg); tcfg["iters"] = 0
    n_train = wt["lat_n"].shape[0]
    col = None
    try:
        for it in range(tcfg["iters"]):
            model.train()
            opt.zero_grad(set_to_none=True)
            if col is None or it % tcfg["resample_every"] == 0:
                col = ds.sample_collocation_masked(tcfg["n_collocation"], device)

            idx = torch.randperm(n_train, device=device)[:tcfg["batch_wells"]]
            la_b, lo_b = wt["lat_n"][idx], wt["lon_n"][idx]
            jk = tcfg.get("coord_jitter_km", 0.0)
            if jk > 0:   # spatial kernel smoothing: jitter training coordinates (isotropic, km)
                la_b = la_b + torch.randn_like(la_b) * (jk * 1e3 / float(ds.lat_span_m))
                lo_b = lo_b + torch.randn_like(lo_b) * (jk * 1e3 / float(ds.lon_span_m))
            pred = model(la_b, lo_b, wt["t_norm"][idx])
            hd = tcfg.get("huber_delta", 0.0)
            l_data = F.huber_loss(pred, wt["dh_norm"][idx], delta=hd) if hd > 0 else F.mse_loss(pred, wt["dh_norm"][idx])

            ramp = pde_ramp(it, tcfg["warmup_iters"], tcfg["ramp_iters"])
            use_pde = ramp > 0 and "no_pde" not in ablate
            use_gr = ramp > 0 and "no_grace_loss" not in ablate and bool(gws_ok)
            l_pde = torch.zeros((), device=device)
            l_gr = torch.zeros((), device=device)
            if use_pde:
                res, sy, cr, cp = model.compute_pde_residual(col["lat_n"], col["lon_n"], col["t_norm"])
                l_pde = (res ** 2).mean()            # NOT clamped
            if use_gr:
                l_gr = grace_mass_loss(model, ds, grid, gws_m, grace_t, tcfg["n_grace_pts"], tcfg.get("grace_mode", "pattern"), tcfg.get("grace_sigma0", 0.10))

            # adaptive balancing: physics-gradient norm := ratio * data-gradient norm
            if (use_pde or use_gr) and it % tcfg["balance_every"] == 0:
                gd = grad_norm(l_data, params)
                if use_pde:
                    gp = grad_norm(l_pde, params)
                    lam_new = float(wcfg["pde_target_ratio"] * gd / gp)
                    lam_pde = 0.9 * lam_pde + 0.1 * float(np.clip(lam_new, 1e-8, 1e6)) if it > tcfg["warmup_iters"] else float(np.clip(lam_new, 1e-8, 1e6))
                if use_gr:
                    gg = grad_norm(l_gr, params)
                    lam_new = float(wcfg["grace_target_ratio"] * gd / gg)
                    lam_gr = 0.9 * lam_gr + 0.1 * float(np.clip(lam_new, 1e-8, 1e6)) if it > tcfg["warmup_iters"] else float(np.clip(lam_new, 1e-8, 1e6))

            l_gw = torch.zeros((), device=device)
            if gw_cells is not None and ramp > 0:
                pick = np.random.choice(len(gw_cells), size=min(40, len(gw_cells)), replace=False)
                means, tgts = [], []
                for ci in pick:
                    ridx, tgt = gw_cells[ci]
                    means.append(model(wt["lat_n"][ridx], wt["lon_n"][ridx], wt["t_norm"][ridx]).mean()); tgts.append(tgt)
                tg = torch.tensor(tgts, device=device) / model.g_dh_std                          # target anomaly [m] in std units
                m_ = torch.stack(means) + (model.g_dh_mean / model.g_dh_std)                    # predicted anomaly [m] in std units
                l_gw = ((m_ - tg) ** 2).mean()
            sy_prior = torch.zeros((), device=device)
            l_E = torch.zeros((), device=device)
            if use_pde:
                sy_prior = ((torch.log(sy) - math.log(0.02)) ** 2).mean()
                Ed = model.pde_terms(col["lat_n"][:512], col["lon_n"][:512], col["t_norm"][:512])["E"]
                l_E = ((Ed * 1e-3 / F0_M_PER_DAY) ** 2).mean()          # E in residual units
            eta_prior = (model.field.log_eta - math.log(3.0)) ** 2 * 0.01
            loss = (wcfg["wells"] * l_data + ramp * (lam_pde * (l_pde + wcfg["E_penalty"] * l_E) + lam_gr * l_gr)
                    + wcfg["sy_prior"] * sy_prior + eta_prior + ramp * gw_w * l_gw)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, tcfg["grad_clip"])
            opt.step()
            if sched:
                sched.step()

            if it % tcfg["log_every"] == 0 or it == tcfg["iters"] - 1:
                model.eval()
                model.encode_branch(grace_val)
                p_val = predict(model, ds, wv, device)
                model.encode_branch(grace_u0)
                o_val = wv["dh_m"]
                v_nse = nse_pooled(o_val, p_val)
                v_med = per_station_nse(o_val, p_val, wv["station_id"])
                v_rmse = rmse(o_val, p_val)
                el = time.time() - t0
                eta = el / (it + 1) * (tcfg["iters"] - it - 1)
                entry = {"iter": it, "loss": float(loss), "wells": float(l_data), "grace": float(l_gr), "pde": float(l_pde),
                         "pde_weight": round(ramp, 3), "lam_pde": lam_pde, "lam_grace": lam_gr,
                         "lr": opt.param_groups[0]["lr"], "elapsed_s": round(el, 1), "eta_s": round(eta, 1),
                         "val_nse": round(float(v_nse), 4), "val_nse_median": round(float(v_med), 4),
                         "val_rmse": round(float(v_rmse), 4)}
                all_losses.append(entry)
                with open(run_dir / "losses.json", "w") as f:
                    json.dump(all_losses, f)
                active.beat()
                if not quiet:
                    print(f"[{it:5d}/{tcfg['iters']}] data={float(l_data):.4f} pde={float(l_pde):.3e} gr={float(l_gr):.3e} "
                          f"lam_p={lam_pde:.2e} | val_nse={v_nse:.4f} med={v_med:.4f} rmse={v_rmse:.3f} | ETA {int(eta//60)}m", flush=True)
                # checkpoint selection: only checkpoints with the physics fully switched on are eligible
                # (it >= warmup+ramp unless the no_pde ablation); among them prefer those meeting the PDE gate.
                physics_on = ("no_pde" in ablate) or it >= tcfg["warmup_iters"] + tcfg["ramp_iters"]
                if physics_on:
                    pdiag = pde_diagnostics(model, ds, device, n=1000) if "no_pde" not in ablate else {"pde_rmse_nd": float("nan")}
                    ok = ("no_pde" in ablate) or pdiag["pde_rmse_nd"] <= tcfg.get("pde_gate", 0.8)
                    score = v_nse + (1.0 if ok else -1.0 * pdiag["pde_rmse_nd"])      # gate-satisfying checkpoints dominate
                    entry["val_pde_rmse_nd"] = round(float(pdiag["pde_rmse_nd"]), 3)
                    all_losses[-1] = entry
                else:
                    score = -1e9
                if tcfg.get("select_last"):
                    score = float(it)          # fixed-budget mode (no usable validation): take the last physics-on checkpoint
                if score > best:
                    best, bad = score, 0
                    best_state = copy.deepcopy(model.state_dict())
                    torch.save(best_state, run_dir / "best_model.pt")
                elif physics_on:
                    bad += tcfg["log_every"]
                    if bad >= tcfg["early_stop_patience"]:
                        print(f"[r6] early stop at {it}", flush=True)
                        break

        # ── final evaluation ────────────────────────────────────────────────────
        active.beat("final-evaluation")
        model.load_state_dict(best_state)
        model.eval()
        results = {"seed": seed, "run_id": run_id, "mode": mode, "best_selection_score": float(best), "target": "dh_m",
                   "iters_run": len(all_losses) * tcfg["log_every"], "n_params": n_params}
        if mode == "forecast":
            model.encode_branch(grace_val)
            pv = predict(model, ds, wv, device)
            results["val"] = evaluate(wv["dh_m"], pv, wv["station_id"], "val(2019 pseudo-forecast)")
            # protocol rows = exactly the (station, month) pairs the baselines were scored on
            bp = pd.read_csv(PROJECT / "backend" / "results" / "predictions_wells.csv")
            ref = bp[(bp.task == "forecast_gauged") & (bp.model == "xgboost")][["station_id", "month"]]
            keys = set(zip(ref.station_id, ref.month))
            prot = ds.get_rows(lambda d: np.array([(a, b) in keys for a, b in zip(d.station_id, d.month)]), norm=fnorm)
            issue_t = month_t(ds, fc["issue"])
            variants = {"test": causal_grace(grace_u0, grace_t, issue_t), "test_concurrent_grace": grace_u0}
            for name, gu in variants.items():
                model.encode_branch(gu)
                pp = predict(model, ds, prot, device)
                df = pd.DataFrame({"station_id": prot["station_id"], "month": prot["month"], "obs": prot["dh_m"], "pred": pp})
                results[name] = forecast_scores(df)
                df.rename(columns={"obs": "obs_dh_m", "pred": "pred_dh_m"}).to_csv(
                    run_dir / ("predictions_test.csv" if name == "test" else "predictions_test_concurrent_grace.csv"), index=False)
            # baselines re-scored with the identical function on identical rows (verifies protocol)
            results["baselines_same_protocol"] = {}
            for bm in ("xgboost", "persistence", "climatology"):
                b = bp[(bp.task == "forecast_gauged") & (bp.model == bm)][["station_id", "month", "value"]]
                dfb = pd.DataFrame({"station_id": prot["station_id"], "month": prot["month"], "obs": prot["dh_m"]}).merge(
                    b, on=["station_id", "month"]).rename(columns={"value": "pred"})
                results["baselines_same_protocol"][bm] = forecast_scores(dfb)
            results["forecast_protocol"] = {"train_end": fc["train_end"], "issue": fc["issue"],
                                            "months": sorted(set(prot["month"])),
                                            "note": "'test' uses GRACE frozen at the issue date (causal); 'test_concurrent_grace' uses GRACE at the target month (not a true forecast)."}
        else:
            for split in ("train", "val", "test"):
                w = getattr(ds, f"wells_{split}")
                p = predict(model, ds, w, device)
                results[split] = evaluate(w["dh_m"], p, w["station_id"], split)
                if split == "test":
                    pd.DataFrame({"station_id": w["station_id"], "month": w["month"], "obs_dh_m": w["dh_m"], "pred_dh_m": p}
                                 ).to_csv(run_dir / "predictions_test.csv", index=False)
                if split == "val":
                    pd.DataFrame({"station_id": w["station_id"], "month": w["month"], "obs_dh_m": w["dh_m"], "pred_dh_m": p}
                                 ).to_csv(run_dir / "predictions_val.csv", index=False)
        model.encode_branch(grace_u0)
        if oof_rows is not None:
            w = ds.wells_train
            sub = {k: (v[oof_rows] if hasattr(v, "__len__") and len(v) == len(w["lat_n"]) else v) for k, v in w.items()}
            po = predict(model, ds, sub, device)
            pd.DataFrame({"station_id": sub["station_id"], "month": sub["month"], "obs_dh_m": sub["dh_m"], "pred_dh_m": po}
                         ).to_csv(run_dir / "predictions_oof.csv", index=False)
            results["oof"] = evaluate(sub["dh_m"], po, sub["station_id"], "oof")
            results["fold"] = fold
        results["physics"] = pde_diagnostics(model, ds, device)
        results["grace"] = grace_fit_diagnostics(model, ds, grid, gws_m, sig_m, grace_t)
        with open(run_dir / "metrics.json", "w") as f:
            json.dump(results, f, indent=2)
        te = results["test"]
        print(f"[r6] DONE {run_id} ({mode}): test nse_med={te['nse']:.4f} nse_pooled={te['nse_pooled']:.4f} kge={te['kge']:.4f} "
              f"rmse={te['rmse_head_m']:.4f} | anomaly pooled={te['temporal_anomaly_nse_pooled']:.4f} "
              f"median={te['temporal_anomaly_nse_median']:.4f} | pde_rmse={results['physics']['pde_rmse_nd']:.3f}", flush=True)
        return results, run_id
    except BaseException:
        traceback.print_exc()
        raise
    finally:
        active.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--name", default=None)
    ap.add_argument("--iters", type=int, default=None)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--ablate", nargs="*", default=[])
    ap.add_argument("--mode", default="simulation", choices=["simulation", "forecast"])
    ap.add_argument("--set", nargs="*", default=[], help="dotted overrides e.g. model.width=64 train.lr=1e-3")
    args = ap.parse_args()

    cfg = copy.deepcopy(DEFAULT_R6_CONFIG)
    cfg["seed"] = args.seed
    if args.name:
        cfg["name"] = args.name
    if args.iters:
        cfg["train"]["iters"] = args.iters
    cfg["ablate"] = list(args.ablate)
    cfg["mode"] = args.mode
    for kv in args.set:
        k, v = kv.split("=")
        d = cfg
        parts = k.split(".")
        for p in parts[:-1]:
            d = d[p]
        d[parts[-1]] = json.loads(v)
    train(cfg, device=pick_device(args.device))


if __name__ == "__main__":
    main()
