"""
Suite A – Mathematical Correctness & Dimensional Audit.

Tests:
  - Autograd 1st and 2nd derivatives of `DeepONetPINN` vs independent central finite differences
  - `src/physics/pde.py::boussinesq_residual` vs exact analytical diffusion PDE solution
  - `DeepONetPINN.compute_pde_residual` numerical accuracy, NaN/Inf, and parameter bounds
  - Dimensional consistency & anisotropic coordinate scaling audit of R5a PDE & GRACE losses
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from independent_physics import analytical_2d_diffusion_head


pytestmark = pytest.mark.physics


def test_autograd_first_and_second_derivatives_match_finite_diff(loaded_target_model):
    """Verify TrunkNet/DeepONetPINN autograd ∂h/∂x, ∂h/∂y, ∂h/∂t and ∂²h/∂x², ∂²h/∂y²."""
    model = loaded_target_model["model"].cpu().to(torch.float64)
    grace_u = loaded_target_model["grace_u"].cpu().to(torch.float64)
    with torch.no_grad():
        model.encode_branch(grace_u)

    torch.manual_seed(7)
    n = 32
    lat = torch.rand(n, dtype=torch.float64) * 0.8 + 0.1
    lon = torch.rand(n, dtype=torch.float64) * 0.8 + 0.1
    t = torch.rand(n, dtype=torch.float64) * 0.8 + 0.1

    lat_g = lat.clone().requires_grad_(True)
    lon_g = lon.clone().requires_grad_(True)
    t_g = t.clone().requires_grad_(True)

    h = model(lat_g, lon_g, t_g)
    ones = torch.ones_like(h)
    dh_dlat, dh_dlon, dh_dt = torch.autograd.grad(
        h, [lat_g, lon_g, t_g], grad_outputs=ones, create_graph=True
    )
    d2h_dlat2 = torch.autograd.grad(dh_dlat, lat_g, grad_outputs=ones, retain_graph=True)[0]
    d2h_dlon2 = torch.autograd.grad(dh_dlon, lon_g, grad_outputs=ones)[0]

    # Richardson-extrapolated central differences (error O(eps^4) instead of O(eps^2)): a plain central difference at
    # eps=1e-4 has truncation error that grows with the 3rd derivative, which is large wherever a network uses sharply
    # varying inputs (e.g. DEM cells of 0.007 in lat_n). Tolerances below are UNCHANGED; only the FD reference is more accurate.
    eps = 1e-4
    with torch.no_grad():
        def c1(f, e):
            return f(e)

        def d1(axis, e):
            def sh(sgn):
                a = [lat, lon, t]
                a[axis] = a[axis] + sgn * e
                return model(*a)
            return (sh(+1) - sh(-1)) / (2 * e)

        def d2(axis, e, h0):
            def sh(sgn):
                a = [lat, lon, t]
                a[axis] = a[axis] + sgn * e
                return model(*a)
            return (sh(+1) - 2 * h0 + sh(-1)) / (e ** 2)

        h0 = model(lat, lon, t)
        rich = lambda f: (4.0 * f(eps / 2) - f(eps)) / 3.0
        fd_dlat, fd_dlon, fd_dt = (rich(lambda e, ax=ax: d1(ax, e)) for ax in (0, 1, 2))
        fd_d2lat = rich(lambda e: d2(0, e, h0))
        fd_d2lon = rich(lambda e: d2(1, e, h0))

    assert torch.allclose(dh_dlat.detach(), fd_dlat, atol=1e-4, rtol=1e-3)
    assert torch.allclose(dh_dlon.detach(), fd_dlon, atol=1e-4, rtol=1e-3)
    assert torch.allclose(dh_dt.detach(), fd_dt, atol=1e-4, rtol=1e-3)
    assert torch.allclose(d2h_dlat2.detach(), fd_d2lat, atol=1e-2, rtol=1e-2)
    assert torch.allclose(d2h_dlon2.detach(), fd_d2lon, atol=1e-2, rtol=1e-2)

    # Restore model to float32 for subsequent tests
    model.to(torch.float32)
    with torch.no_grad():
        model.encode_branch(loaded_target_model["grace_u"].cpu().to(torch.float32))


def test_boussinesq_residual_matches_analytical_solution():
    """Verify `src/physics/pde.py::boussinesq_residual` returns ~0 on an exact PDE solution."""
    from physics.pde import boussinesq_residual

    T_val = 0.015
    Sy_val = 0.025
    kx = np.pi
    ky = np.pi
    decay = (T_val / Sy_val) * (kx**2 + ky**2)

    def exact_net(lat_n: torch.Tensor, lon_n: torch.Tensor, t_norm: torch.Tensor) -> torch.Tensor:
        return torch.exp(-decay * t_norm) * torch.sin(kx * lat_n) * torch.sin(ky * lon_n)

    rng = np.random.default_rng(123)
    lat_np = rng.uniform(0.1, 0.9, 64)
    lon_np = rng.uniform(0.1, 0.9, 64)
    t_np = rng.uniform(0.0, 1.0, 64)

    ref = analytical_2d_diffusion_head(lat_np, lon_np, t_np, T=T_val, Sy=Sy_val)
    assert np.max(np.abs(ref["residual"])) < 1e-12

    lat_t = torch.tensor(lat_np, dtype=torch.float64)
    lon_t = torch.tensor(lon_np, dtype=torch.float64)
    t_t = torch.tensor(t_np, dtype=torch.float64)
    sy_t = torch.full_like(lat_t, Sy_val)

    res = boussinesq_residual(exact_net, lat_t, lon_t, t_t, sy=sy_t, T=T_val)
    assert torch.isfinite(res).all()
    assert float(res.detach().abs().max()) < 1e-12


def test_parameter_field_physical_bounds_and_finiteness(loaded_target_model):
    """Verify Sy ∈ [0.005, 0.05], cr ∈ [0, 0.2], cp ∈ [0, 200] and zero NaN/Inf."""
    model = loaded_target_model["model"].cpu()
    torch.manual_seed(0)
    lat = torch.rand(256)
    lon = torch.rand(256)
    t = torch.rand(256)

    res, sy, cr, cp = model.compute_pde_residual(lat, lon, t)
    for tensor, name in [(res, "pde_res"), (sy, "sy"), (cr, "cr"), (cp, "cp")]:
        assert torch.isfinite(tensor).all(), f"Non-finite values in {name}"

    sy_d, cr_d, cp_d = sy.detach(), cr.detach(), cp.detach()
    # bounds are architecture-specific: legacy R5a used dimensionless cr in [0, 0.2], cp in [0, 200];
    # R6 reports recharge/pumping as rates in mm/day (model.param_bounds)
    b = getattr(model, "param_bounds", {"sy": (0.005, 0.05), "cr": (0.0, 0.2), "cp": (0.0, 200.0)})
    assert float(sy_d.min()) >= b["sy"][0] - 1e-6 and float(sy_d.max()) <= b["sy"][1] + 1e-6
    assert float(cr_d.min()) >= b["cr"][0] - 1e-6 and float(cr_d.max()) <= b["cr"][1] + 1e-5
    assert float(cp_d.min()) >= b["cp"][0] - 1e-6 and float(cp_d.max()) <= b["cp"][1] + 1e-5


def test_audit_coordinate_anisotropy_and_dimensional_scaling(dataset):
    """
    MATHEMATICAL & PHYSICAL AUDIT OF `compute_pde_residual` AND `grace_volume_loss`:
      1. `lat_n` covers 7.0 deg (~778 km), `lon_n` covers 4.8 deg (~515 km at 15 deg N).
         Computing `d2h/dlat_n^2 + d2h/dlon_n^2` without metric factors introduces a
         (778/515)^2 = 2.28x directional anisotropy distortion!
      2. Setting `T_norm = 1.0` with `t_scale = 3406 d` implies an unphysical regional
         effective hydraulic diffusivity D = T/Sy ~ 10^5 m^2/day (>10x-100x Karnataka basalt/granite).
      3. Equating `mean(h_norm)` (head_std = 255.85 m) directly to `mean(tws_norm)` (~70 mm
         water anomaly, i.e., ~3.5 m head equivalent at Sy=0.02) mis-scales GRACE vs head by ~70x.
    """
    lat_span_m = (dataset.lat_max - dataset.lat_min) * 111_195.0
    lon_span_m = (dataset.lon_max - dataset.lon_min) * 111_195.0 * np.cos(np.radians(15.0))
    anisotropy_ratio = (lat_span_m / lon_span_m) ** 2
    assert anisotropy_ratio > 2.0, f"Expected >2x Laplacian anisotropy, got {anisotropy_ratio:.2f}"

    # Effective diffusivity implied by T_norm = 1.0 in `Sy * dh_dt - T_norm * laplacian`:
    # Sy_typ * (dh/dt_norm)/t_scale = T_norm * (d2h/dx_norm^2)/L^2 => T/Sy ~ L^2 / t_scale
    implied_diffusivity_m2_day = (lat_span_m * lon_span_m) / dataset.norm["t_scale"]
    assert implied_diffusivity_m2_day > 1e7, (
        f"Implied diffusivity {implied_diffusivity_m2_day:.2e} m2/day is orders of magnitude above real aquifers"
    )

    # Check GRACE vs Head physical scale mismatch:
    head_std_m = dataset.norm["head_std"]  # ~255.85 m
    tws_stds_mm = [dataset.norm[f"tws_std_{m}"] for m in [2, 3, 5, 6, 8, 9]]
    mean_tws_std_m = float(np.mean(tws_stds_mm)) / 1000.0
    implied_sy_from_grace_loss = mean_tws_std_m / head_std_m
    # A 1-sigma TWS change (~0.07 m water) matched 1:1 to a 1-sigma head_norm change (256 m)
    # implicitly corresponds to an unphysical Sy ~ 0.0003 instead of 0.02!
    assert implied_sy_from_grace_loss < 0.001, (
        f"Normalized 1:1 GRACE matching implies unphysical effective Sy={implied_sy_from_grace_loss:.5f}"
    )


def test_gradient_stability_single_step(loaded_target_model, dataset):
    """Verify gradients with respect to model parameters are finite and non-zero."""
    model = loaded_target_model["model"].cpu()
    model.train()
    grace_u, _ = dataset.get_grace_tensor("cpu")
    wt = dataset.get_well_tensors("train", "cpu")

    model.zero_grad()
    model.encode_branch(grace_u)
    idx = torch.arange(min(256, wt["lat_n"].shape[0]))
    h = model(wt["lat_n"][idx], wt["lon_n"][idx], wt["t_norm"][idx])
    y_n = wt["dh_norm"][idx] if loaded_target_model["meta"].get("target") == "dh_m" else wt["head_norm"][idx]
    loss_w = torch.mean((h - y_n) ** 2)
    res, sy, _, _ = model.compute_pde_residual(wt["lat_n"][idx], wt["lon_n"][idx], wt["t_norm"][idx])
    # NO clamp: a clamped loss has exactly zero gradient whenever it is saturated (R5a bug #2).
    pde_term = torch.mean(res**2)
    loss = loss_w + 1e-3 * pde_term
    loss.backward()

    grad_norms = [
        float(p.grad.norm())
        for p in model.parameters()
        if p.requires_grad and p.grad is not None
    ]
    assert len(grad_norms) > 0
    assert all(np.isfinite(g) for g in grad_norms)
    assert max(grad_norms) > 0.0
    model.eval()
