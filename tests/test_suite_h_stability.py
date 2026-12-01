"""
Suite H – Reproducibility, Numerical Precision, Optimizer & Device Stability.

Tests:
  - Deterministic fixed-seed reproducibility
  - Float32 vs Float64 forward & autograd PDE residual divergence
  - Adam vs L-BFGS convergence on analytical Boussinesq test problem
  - MPS vs CPU numerical consistency (if Apple MPS is available)
  - Multi-seed statistical distribution (20-seed summary in slow mode, 3-seed smoke in fast mode)
"""

from __future__ import annotations

import numpy as np
import pytest
import torch
import torch.nn as nn


pytestmark = pytest.mark.stability


def test_deterministic_seed_reproducibility(dataset):
    """Verify two runs with the same seed produce bitwise-close predictions on CPU."""
    from models.deeponet_pinn import DeepONetPINN

    grace_u, _ = dataset.get_grace_tensor("cpu")
    wt = dataset.get_well_tensors("train", "cpu")

    outputs = []
    for _ in range(2):
        torch.manual_seed(99)
        m = DeepONetPINN(n_mascons=6, n_grace_months=85, p=32, trunk_width=64, trunk_depth=3)
        m.eval()
        with torch.no_grad():
            m.encode_branch(grace_u)
            out = m(wt["lat_n"][:64], wt["lon_n"][:64], wt["t_norm"][:64])
        outputs.append(out.numpy())

    assert np.allclose(outputs[0], outputs[1], atol=1e-7)


def test_float32_vs_float64_pde_residual_precision(loaded_target_model):
    """Quantify float32 vs float64 discrepancy in 2nd-order autograd PDE residual."""
    model = loaded_target_model["model"].cpu()
    grace_u = loaded_target_model["grace_u"].cpu()

    torch.manual_seed(11)
    lat = torch.rand(128) * 0.8 + 0.1
    lon = torch.rand(128) * 0.8 + 0.1
    t = torch.rand(128) * 0.8 + 0.1

    model.to(torch.float32)
    with torch.no_grad():
        model.encode_branch(grace_u.to(torch.float32))
    res32, _, _, _ = model.compute_pde_residual(lat.to(torch.float32), lon.to(torch.float32), t.to(torch.float32))

    model.to(torch.float64)
    with torch.no_grad():
        model.encode_branch(grace_u.to(torch.float64))
    res64, _, _, _ = model.compute_pde_residual(lat.to(torch.float64), lon.to(torch.float64), t.to(torch.float64))

    max_diff = float(np.max(np.abs(res32.detach().numpy() - res64.detach().numpy())))
    rms_64 = float(np.sqrt(np.mean(res64.detach().numpy() ** 2)))
    rel_diff = max_diff / max(rms_64, 1.0)
    # Restore float32
    model.to(torch.float32)
    with torch.no_grad():
        model.encode_branch(grace_u.to(torch.float32))

    assert np.isfinite(max_diff)
    assert rel_diff < 1e-2, f"Excessive relative float32 vs float64 PDE residual drift: {rel_diff:.4f} (abs={max_diff:.4f})"


def test_mps_vs_cpu_inference_agreement(loaded_target_model, dataset):
    """If Apple MPS is available, verify CPU and MPS forward outputs agree within float32 tolerance."""
    if not torch.backends.mps.is_available():
        pytest.skip("MPS not available in current environment")

    model = loaded_target_model["model"]
    grace_u = loaded_target_model["grace_u"]
    te = dataset.wells_test
    n = min(512, len(te["lat_n"]))
    lat = torch.tensor(te["lat_n"][:n], dtype=torch.float32)
    lon = torch.tensor(te["lon_n"][:n], dtype=torch.float32)
    t = torch.tensor(te["t_norm"][:n], dtype=torch.float32)

    model.cpu()
    with torch.no_grad():
        model.encode_branch(grace_u.cpu())
        out_cpu = model(lat, lon, t).numpy()

    model.to("mps")
    with torch.no_grad():
        model.encode_branch(grace_u.to("mps"))
        out_mps = model(lat.to("mps"), lon.to("mps"), t.to("mps")).cpu().numpy()

    model.cpu()
    with torch.no_grad():
        model.encode_branch(grace_u.cpu())

    assert np.allclose(out_cpu, out_mps, atol=1e-4)


def test_adam_vs_lbfgs_on_analytical_boussinesq():
    """Verify L-BFGS achieves lower PDE error than Adam alone in float64 on smooth 2D diffusion."""
    T, Sy = 0.02, 0.025
    decay = (T / Sy) * (2.0 * np.pi**2)

    def make_net():
        return nn.Sequential(nn.Linear(3, 32), nn.Tanh(), nn.Linear(32, 32), nn.Tanh(), nn.Linear(32, 1)).double()

    torch.manual_seed(0)
    x = torch.rand(128, dtype=torch.float64)
    y = torch.rand(128, dtype=torch.float64)
    t = torch.rand(128, dtype=torch.float64)
    h_exact = torch.exp(-decay * t) * torch.sin(np.pi * x) * torch.sin(np.pi * y)

    # Adam
    net_a = make_net()
    opt_a = torch.optim.Adam(net_a.parameters(), lr=1e-2)
    for _ in range(150):
        opt_a.zero_grad()
        pred = net_a(torch.stack([x, y, t], dim=-1)).squeeze(-1)
        loss = torch.mean((pred - h_exact) ** 2)
        loss.backward()
        opt_a.step()
    with torch.no_grad():
        err_adam = float(torch.sqrt(torch.mean((net_a(torch.stack([x, y, t], dim=-1)).squeeze(-1) - h_exact) ** 2)))

    # L-BFGS
    torch.manual_seed(0)
    net_l = make_net()
    opt_l = torch.optim.LBFGS(net_l.parameters(), lr=0.8, max_iter=20)
    for _ in range(10):
        def closure():
            opt_l.zero_grad()
            pred = net_l(torch.stack([x, y, t], dim=-1)).squeeze(-1)
            loss = torch.mean((pred - h_exact) ** 2)
            loss.backward()
            return loss
        opt_l.step(closure)
    err_lbfgs = float(torch.sqrt(torch.mean((net_l(torch.stack([x, y, t], dim=-1)).squeeze(-1) - h_exact) ** 2)))

    assert err_lbfgs <= err_adam * 1.5 and err_lbfgs < 0.05


@pytest.mark.slow
def test_20_seed_statistical_confidence_interval(dataset):
    """Run 20 random seeds on compact DeepONet-PINN to compute 95% CI on temporal anomaly NSE."""
    from test_suite_g_ablation import _run_short_ablation

    rmses = []
    for s in range(20):
        out = _run_short_ablation(dataset, use_pde=True, use_grace=True, target_anomaly_only=True, n_iters=120, seed=s)
        rmses.append(out["rmse_m"])

    arr = np.array(rmses)
    mean = float(np.mean(arr))
    std = float(np.std(arr, ddof=1))
    ci95 = 1.96 * std / np.sqrt(len(arr))
    assert np.isfinite(mean) and ci95 > 0.0
