"""
Training loop for DeepONet-PINN (R5a).
Writes losses.json live (for dashboard), evaluates on val/test, saves metrics.
Run: python src/training/train_r5a.py
"""

import sys, os, json, time, math, shutil
from pathlib import Path
from datetime import datetime
import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim

# ── Path setup ────────────────────────────────────────────────────────────────
PROJECT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(PROJECT / "src"))

from data.loader    import GroundwaterDataset, VALID_MASCONS
from models.deeponet_pinn import DeepONetPINN, DEFAULT_CONFIG
from training.metrics import evaluate, nse_pooled, rmse, apply_station_bias_correction

# ── Dashboard live-write path (for WebSocket server to read) ──────────────────
DASHBOARD_ACTIVE = PROJECT / "src" / "dashboard" / "active_run.json"
RESEARCH_LOG     = PROJECT / "documents" / "research_log.md"


# ── Setup ──────────────────────────────────────────────────────────────────────

def setup_run(cfg: dict) -> Path:
    ts  = datetime.now().strftime("%Y%m%d-%H%M%S")
    rid = f"{ts}_{cfg['name']}"
    run_dir = PROJECT / "backend" / "runs" / rid
    run_dir.mkdir(parents=True, exist_ok=True)
    with open(run_dir / "config.json", "w") as f:
        json.dump({"run_id": rid, "name": cfg["name"], "config": cfg}, f, indent=2)
    return run_dir, rid


def set_seed(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)


# ── Loss components ────────────────────────────────────────────────────────────

def grace_volume_loss(model, grace_u, grace_t, ds, device):
    """
    GRACE constraint: mean predicted normalised head over a spatial grid at each
    sampled month should track the normalised TWS signal from GRACE.
    Uses a coarse 8×8 spatial grid for efficiency.
    """
    n_grid = 64   # 8×8
    lat_g = torch.linspace(0.05, 0.95, 8, device=device)
    lon_g = torch.linspace(0.05, 0.95, 8, device=device)
    LAT, LON = torch.meshgrid(lat_g, lon_g, indexing="ij")
    lat_flat = LAT.reshape(-1)   # (64,)
    lon_flat = LON.reshape(-1)

    n_grace = grace_t.shape[0]
    # Sample up to 6 random GRACE months per step
    idx = torch.randperm(n_grace, device=device)[:min(6, n_grace)]

    losses = []
    for i in idx:
        t_i = grace_t[i].expand(n_grid)
        h_pred = model(lat_flat, lon_flat, t_i)      # (64,) normalised head
        h_mean = h_pred.mean()

        # Target: average normalised TWS across all valid mascons at this month
        tws_target = grace_u[i].mean()   # mean over 6 mascons → scalar

        losses.append((h_mean - tws_target) ** 2)

    return torch.stack(losses).mean() if losses else torch.tensor(0.0, device=device)


def pde_weight_schedule(it: int, warmup: int, ramp: int) -> float:
    if it < warmup:
        return 0.0
    if it < warmup + ramp:
        return (it - warmup) / ramp
    return 1.0


# ── Main training ──────────────────────────────────────────────────────────────

def train(cfg: dict = None):
    if cfg is None:
        cfg = DEFAULT_CONFIG

    set_seed(cfg["seed"])

    # Device: try MPS first (needs BypassSandbox in IDE), then CPU
    if torch.backends.mps.is_available():
        device = "mps"
    elif torch.cuda.is_available():
        device = "cuda"
    else:
        device = "cpu"
    print(f"[train] Device: {device}")

    # ── Data ──────────────────────────────────────────────────────────────────
    print("[train] Loading data...")
    ds = GroundwaterDataset(device=device)
    print(f"[train] {ds}")

    wt = ds.get_well_tensors("train", device)
    wv = ds.get_well_tensors("val",   device)

    grace_u, grace_t = ds.get_grace_tensor(device)
    n_grace_months = grace_u.shape[0]
    n_mascons      = grace_u.shape[1]

    # ── Model ─────────────────────────────────────────────────────────────────
    mcfg = cfg["model"]
    model = DeepONetPINN(
        n_mascons      = n_mascons,
        n_grace_months = n_grace_months,
        p              = mcfg["p"],
        trunk_fourier  = mcfg["trunk_fourier"],
        trunk_sigma    = mcfg["trunk_sigma"],
        trunk_width    = mcfg["trunk_width"],
        trunk_depth    = mcfg["trunk_depth"],
        conv_channels  = mcfg["conv_channels"],
        param_fourier  = mcfg["param_fourier"],
        n_stations     = ds.n_stations,          # 1542 — per-station bias
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[train] Model parameters: {n_params:,}")

    # ── Optimiser ──────────────────────────────────────────────────────────────
    tcfg = cfg["train"]
    optimizer = optim.AdamW(model.parameters(), lr=tcfg["lr"], weight_decay=1e-4)

    total_iters = tcfg["iters"]
    if tcfg["lr_schedule"] == "cosine":
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_iters)
    else:
        scheduler = None

    wcfg = cfg["loss_weights"]

    # ── Run directory ──────────────────────────────────────────────────────────
    run_dir, run_id = setup_run(cfg)
    losses_path = run_dir / "losses.json"
    all_losses  = []

    # Announce to dashboard
    dash_info = {
        "run_id":      run_id,
        "run_dir":     str(run_dir),
        "config":      {"name": cfg["name"], "config": {"train": tcfg}},
        "losses_path": str(losses_path),
        "mtime":       time.time(),
    }
    DASHBOARD_ACTIVE.parent.mkdir(parents=True, exist_ok=True)
    with open(DASHBOARD_ACTIVE, "w") as f:
        json.dump(dash_info, f)

    print(f"[train] Run: {run_id}")
    print(f"[train] Dashboard: http://localhost:8000")

    # ── Training loop ──────────────────────────────────────────────────────────
    best_val_nse   = -np.inf
    best_state     = None
    patience_count = 0
    t0             = time.time()
    batch_size     = tcfg.get("batch_wells", 4096)
    n_col          = tcfg["n_collocation"]
    resample_every = tcfg.get("resample_every", 500)

    # Pre-sample first collocation batch so it's always defined
    col = ds.sample_collocation(n_col, device)

    for it in range(total_iters):
        model.train()
        optimizer.zero_grad()

        # --- Resample collocation points periodically
        if it % resample_every == 0:
            col = ds.sample_collocation(n_col, device)

        # --- Branch embedding (once per iter, full GRACE context)
        model.encode_branch(grace_u)

        # --- Well data loss (subsample for speed)
        n_train = wt["lat_n"].shape[0]
        idx = torch.randperm(n_train, device=device)[:batch_size]
        lat_b  = wt["lat_n"][idx]
        lon_b  = wt["lon_n"][idx]
        t_b    = wt["t_norm"][idx]
        h_true = wt["head_norm"][idx]
        sid_b  = wt["station_idx"][idx]

        h_pred = model(lat_b, lon_b, t_b, station_idx=sid_b)
        loss_wells = F.mse_loss(h_pred, h_true)

        # --- GRACE volume loss
        loss_grace = grace_volume_loss(model, grace_u, grace_t, ds, device)

        # --- PDE residual weight schedule (ramped in after warmup)
        pde_w = pde_weight_schedule(it, tcfg["warmup_iters"], tcfg["ramp_iters"])

        if pde_w > 0:
            pde_res, sy, cr, cp = model.compute_pde_residual(
                col["lat_n"], col["lon_n"], col["t_norm"]
            )
            loss_pde = (pde_res ** 2).mean()
            # Clamp PDE loss magnitude so it can't overwhelm data loss on startup
            loss_pde = torch.clamp(loss_pde, max=0.5)
            sy_target = torch.tensor(0.025, device=device)
            loss_sy   = ((sy - sy_target) ** 2).mean()
        else:
            loss_pde = torch.tensor(0.0, device=device)
            loss_sy  = torch.tensor(0.0, device=device)

        # --- Total loss
        loss = (wcfg["wells"]  * loss_wells
              + wcfg["grace"]  * loss_grace
              + wcfg["pde"]    * pde_w * loss_pde
              + wcfg["sy_prior"] * loss_sy)

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if scheduler:
            scheduler.step()

        # ── Logging ───────────────────────────────────────────────────────────
        if it % tcfg["log_every"] == 0 or it == total_iters - 1:
            elapsed  = time.time() - t0
            eta      = elapsed / (it + 1) * (total_iters - it - 1)
            lr_now   = optimizer.param_groups[0]["lr"]

            entry = {
                "iter":       it,
                "loss":       float(loss.item()),
                "wells":      float(loss_wells.item()),
                "grace":      float(loss_grace.item()),
                "pde":        float(loss_pde.item()),
                "pde_weight": round(pde_w, 3),
                "lr":         lr_now,
                "elapsed_s":  round(elapsed, 1),
                "eta_s":      round(eta, 1),
            }
            all_losses.append(entry)

            with open(losses_path, "w") as f:
                json.dump(all_losses, f)

            # Update dashboard mtime
            dash_info["mtime"] = time.time()
            with open(DASHBOARD_ACTIVE, "w") as f:
                json.dump(dash_info, f)

            # Validation
            model.eval()
            with torch.no_grad():
                model.encode_branch(grace_u)
                h_val_pred = model(wv["lat_n"], wv["lon_n"], wv["t_norm"],
                                   station_idx=wv["station_idx"])

            h_val_pred_m  = ds.denorm_head(h_val_pred).cpu().numpy()
            h_val_true_m  = wv["head_m"].cpu().numpy()
            val_sids      = ds.wells_val["station_id"]
            val_nse       = nse_pooled(h_val_true_m, h_val_pred_m)
            val_rmse_raw  = rmse(h_val_true_m, h_val_pred_m)
            # Debiased: remove per-station mean error → measures temporal dynamics
            h_val_deb     = apply_station_bias_correction(h_val_true_m, h_val_pred_m, val_sids)
            val_rmse_deb  = rmse(h_val_true_m, h_val_deb)
            entry["val_nse"]       = round(float(val_nse), 4)
            entry["val_rmse"]      = round(float(val_rmse_raw), 2)
            entry["val_rmse_deb"]  = round(float(val_rmse_deb), 3)
            all_losses[-1] = entry

            with open(losses_path, "w") as f:
                json.dump(all_losses, f)

            pct = 100.0 * (it + 1) / total_iters
            print(f"[{it:5d}/{total_iters}] {pct:5.1f}% | "
                  f"loss={loss.item():.5f} wells={loss_wells.item():.5f} "
                  f"pde={loss_pde.item():.5f} pde_w={pde_w:.2f} | "
                  f"val_nse={val_nse:.4f} rmse_deb={val_rmse_deb:.2f}m | "
                  f"ETA: {int(eta//60)}m{int(eta%60):02d}s")

            # Auto-append to research_log every 500 iters
            if it % 500 == 0 and it > 0:
                try:
                    with open(RESEARCH_LOG, "a") as rl:
                        rl.write(
                            f"\n| {run_id} | iter {it:5d} | {pct:5.1f}% | "
                            f"val_nse={val_nse:.4f} | rmse_deb={val_rmse_deb:.2f}m | "
                            f"pde_w={pde_w:.2f} | ETA {int(eta//60)}m{int(eta%60):02d}s |\n"
                        )
                except Exception:
                    pass  # never crash training due to logging

            # Early stopping
            if val_nse > best_val_nse:
                best_val_nse = val_nse
                best_state   = {k: v.clone() for k, v in model.state_dict().items()}
                patience_count = 0
                torch.save(best_state, run_dir / "best_model.pt")
            else:
                patience_count += 1
                if patience_count >= tcfg.get("early_stop_patience", 1500) // tcfg["log_every"]:
                    print(f"[train] Early stopping at iter {it} (patience exhausted)")
                    break

    # ── Final evaluation ───────────────────────────────────────────────────────
    print("[train] Running final evaluation on test set...")
    if best_state:
        model.load_state_dict(best_state)
    model.eval()

    results = {}
    with torch.no_grad():
        model.encode_branch(grace_u)
        for split_name, ws, station_ids_key in [
            ("train", wt, ds.wells_train["station_id"]),
            ("val",   wv, ds.wells_val["station_id"]),
        ]:
            ws_data = getattr(ds, f"wells_{split_name}")
            h_pred = model(ws["lat_n"], ws["lon_n"], ws["t_norm"],
                           station_idx=ws["station_idx"])
            h_pred_m = ds.denorm_head(h_pred).cpu().numpy()
            h_true_m = ws["head_m"].cpu().numpy()
            results[split_name] = evaluate(h_true_m, h_pred_m, ws_data["station_id"], split_name)

        # Test (need separate load — test wells not in device tensors yet)
        test_data = ds.wells_test
        lat_t  = torch.tensor(test_data["lat_n"],       dtype=torch.float32, device=device)
        lon_t  = torch.tensor(test_data["lon_n"],       dtype=torch.float32, device=device)
        t_t    = torch.tensor(test_data["t_norm"],      dtype=torch.float32, device=device)
        sid_t  = torch.tensor(test_data["station_idx"], dtype=torch.long,    device=device)
        h_test_pred = model(lat_t, lon_t, t_t, station_idx=sid_t)
        h_test_pred_m = ds.denorm_head(h_test_pred).cpu().numpy()
        h_test_true_m = test_data["head_m"]
        results["test"] = evaluate(h_test_true_m, h_test_pred_m, test_data["station_id"], "test")

    # Save metrics
    metrics_path = run_dir / "metrics.json"
    with open(metrics_path, "w") as f:
        json.dump(results, f, indent=2)

    total_time = time.time() - t0
    print(f"\n{'='*60}")
    print(f"[train] DONE in {total_time/60:.1f} min | Run: {run_id}")
    print(f"[train] Test NSE      : {results['test']['nse']:.4f}")
    print(f"[train] Test NSE_pool : {results['test']['nse_pooled']:.4f}")
    print(f"[train] Test KGE      : {results['test']['kge']:.4f}")
    print(f"[train] Test RMSE     : {results['test']['rmse_head_m']:.4f} m")
    print(f"{'='*60}")

    # Cleanup dashboard
    if DASHBOARD_ACTIVE.exists():
        DASHBOARD_ACTIVE.unlink()

    return results, run_id


if __name__ == "__main__":
    results, run_id = train()
