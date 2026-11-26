import torch

from aquifer_pinn.models.aquifer import AquiferPINN
from aquifer_pinn.physics.boussinesq import Scales, residual


def _model():
    return AquiferPINN(tau_days=1700.0, t_c_days=1700.0, width=32, depth=2, n_fourier=8, seed=0)


def test_shapes_bounds_and_profile_normalisation():
    m = _model()
    xyt = (torch.rand(64, 3) * 2 - 1).requires_grad_(True)
    base_t = torch.linspace(-1, 0.5, 84)
    assert m.u(xyt).shape == (64, 1)
    sy = m.specific_yield(xyt[:, :2])
    assert (sy >= 0.005).all() and (sy <= 0.05).all()
    assert (m.pumping_intensity(xyt[:, :2]) >= 0).all()
    assert (m.pumping(xyt, base_t) >= 0).all()
    rel = m.relative_profile(base_t[:, None], base_t)
    assert torch.isclose(rel.mean(), torch.tensor(1.0), atol=1e-5)  # g/ḡ has baseline mean 1


def test_residual_backpropagates_to_all_subnetworks():
    m = _model()
    sc = Scales(Lx=3e5, Ly=4.4e5, tau=1700.0, s_h=3.0, S_ref=0.02)
    xyt = (torch.rand(128, 3) * 2 - 1).requires_grad_(True)
    fr = torch.randn(128, 1) * 1e-3
    base_t = torch.linspace(-1, 0.5, 84)
    u = m.u(xyt)
    r = residual(u, xyt, m.specific_yield(xyt[:, :2]), torch.full_like(u, 50.0),
                 m.net_source(xyt, fr, base_t), sc)
    r.pow(2).mean().backward()
    for name, sub in [("head", m.head), ("sy", m.sy), ("cr", m.cr), ("cp", m.cp), ("g", m.g)]:
        g = [p.grad for p in sub.parameters() if p.grad is not None]
        assert g and any(gi.abs().sum() > 0 for gi in g), name
