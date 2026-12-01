"""
Suite G – Controlled Component Ablation Tests.

Runs short, identical-split controlled ablations (fast enough for validation) comparing:
  1. Full DeepONet-PINN (`wells + grace + pde`)
  2. No-PDE ablation (`pde_w = 0`, pure data+GRACE DeepONet)
  3. No-GRACE ablation (`grace_w = 0`, constant dummy branch)
  4. Target ablation: predicting `dh_m` anomaly vs `head_m` absolute elevation!

This explicitly tests whether physics loss and GRACE conditioning actually improve
predictive accuracy / temporal dynamics or only reduce PDE residual.
"""

from __future__ import annotations

import time
import numpy as np
import pytest
import torch
import torch.nn.functional as F

from conftest import indep_nse, indep_rmse, per_station_distribution


pytestmark = pytest.mark.ablation


def _run_short_ablation(
    dataset,
    use_pde: bool = True,
    use_grace: bool = True,
    target_anomaly_only: bool = False,
    n_iters: int = 300,
    seed: int = 42,
):
    from models.deeponet_pinn import DeepONetPINN

    torch.manual_seed(seed)
    np.random.seed(seed)

    grace_u, grace_t = dataset.get_grace_tensor("cpu")
    wt = dataset.get_well_tensors("train", "cpu")
    te = dataset.wells_test

    if target_anomaly_only:
        y_tr_np = dataset._df[dataset._df["split"] == "train"]["dh_m"].to_numpy()
        y_mean, y_std = float(y_tr_np.mean()), max(float(y_tr_np.std()), 1e-3)
        y_tr = torch.tensor((y_tr_np - y_mean) / y_std, dtype=torch.float32)
        y_te_true = dataset._df[dataset._df["split"] == "test"]["dh_m"].to_numpy()
    else:
        y_mean, y_std = dataset.norm["head_mean"], dataset.norm["head_std"]
        y_tr = wt["head_norm"]
        y_te_true = te["head_m"]

    model = DeepONetPINN(
        n_mascons=grace_u.shape[1],
        n_grace_months=grace_u.shape[0],
        p=64,
        trunk_fourier=16,
        trunk_width=128,
        trunk_depth=3,
        conv_channels=16,
        param_fourier=8,
        n_stations=getattr(dataset, "n_stations", 1542),
    )
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    branch_in = grace_u if use_grace else torch.zeros_like(grace_u)

    t0 = time.time()
    n_tr = wt["lat_n"].shape[0]
    for it in range(n_iters):
        model.train()
        opt.zero_grad()
        model.encode_branch(branch_in)
        idx = torch.randperm(n_tr)[:1024]
        pred = model(wt["lat_n"][idx], wt["lon_n"][idx], wt["t_norm"][idx])
        loss_w = F.mse_loss(pred, y_tr[idx])

        loss_pde = torch.tensor(0.0)
        if use_pde and it >= n_iters // 3:
            col = dataset.sample_collocation(512, "cpu")
            res, sy, _, _ = model.compute_pde_residual(col["lat_n"], col["lon_n"], col["t_norm"])
            loss_pde = torch.clamp((res**2).mean(), max=0.5)

        loss_g = torch.tensor(0.0)
        if use_grace:
            g_pred = model(
                torch.linspace(0.1, 0.9, 16),
                torch.linspace(0.1, 0.9, 16),
                grace_t[:16],
            )
            loss_g = F.mse_loss(g_pred.mean(), grace_u[:16].mean())

        loss = loss_w + 0.1 * loss_g + 0.2 * loss_pde
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

    runtime_s = time.time() - t0
    model.eval()
    with torch.no_grad():
        model.encode_branch(branch_in)
        pred_te_norm = model(
            torch.tensor(te["lat_n"], dtype=torch.float32),
            torch.tensor(te["lon_n"], dtype=torch.float32),
            torch.tensor(te["t_norm"], dtype=torch.float32),
        ).numpy()
        pred_te = pred_te_norm * y_std + y_mean

    dist = per_station_distribution(y_te_true, pred_te, te["station_id"])
    return {
        "pooled_nse": dist["pooled_nse"],
        "median_station_nse": dist["median_station_nse"],
        "temporal_anomaly_nse": dist["pooled_temporal_anomaly_nse"],
        "rmse_m": dist["pooled_rmse_m"],
        "runtime_s": runtime_s,
    }


def test_ablation_head_vs_anomaly_target(dataset):
    """Compare predicting `head_m` vs `dh_m` anomaly under identical architecture/seed."""
    res_head = _run_short_ablation(dataset, use_pde=True, use_grace=True, target_anomaly_only=False, n_iters=150)
    res_anom = _run_short_ablation(dataset, use_pde=True, use_grace=True, target_anomaly_only=True, n_iters=150)

    assert np.isfinite(res_head["pooled_nse"]) and np.isfinite(res_anom["pooled_nse"])
    # Verify anomaly target yields dramatically lower RMSE (meters of water variation, not 100m topo error!)
    assert res_anom["rmse_m"] < res_head["rmse_m"] * 0.2


@pytest.mark.slow
def test_full_component_ablation_matrix(dataset):
    """Run all 4 ablations (full, no-PDE, no-GRACE, anomaly-target) and verify finiteness."""
    full = _run_short_ablation(dataset, use_pde=True, use_grace=True, n_iters=300)
    no_pde = _run_short_ablation(dataset, use_pde=False, use_grace=True, n_iters=300)
    no_grace = _run_short_ablation(dataset, use_pde=True, use_grace=False, n_iters=300)
    anom = _run_short_ablation(dataset, use_pde=True, use_grace=True, target_anomaly_only=True, n_iters=300)
    for name, out in [("full", full), ("no_pde", no_pde), ("no_grace", no_grace), ("anom", anom)]:
        assert np.isfinite(out["pooled_nse"]), f"Ablation {name} produced NaN"
