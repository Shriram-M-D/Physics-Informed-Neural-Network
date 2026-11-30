import math

import numpy as np
import torch

from aquifer_pinn.physics.water_balance import MonthGrid, integral_residual

TAU, TC = 1703.0, 1703.0  # t̂ = (days − TC)/TAU, as for the 2013-01..2022-04 period


def t_hat(days):
    return (np.asarray(days, float) - TC) / TAU


class Stub(torch.nn.Module):
    """u = a·t̂ + b·(x̂² + ŷ²); constant S_y, c_R, c_P; g/ḡ = 1 + A sin(ω t)."""

    def __init__(self, a=0.0, b=0.0, sy=0.02, cr=0.1, cp=1e-4, A=0.0, w=2 * math.pi / 365.25):
        super().__init__()
        self.a, self.b, self.sy, self.cr, self.cp, self.A, self.w = a, b, sy, cr, cp, A, w

    def u(self, xyt):
        return self.a * xyt[:, 2:3] + self.b * (xyt[:, 0:1] ** 2 + xyt[:, 1:2] ** 2)

    def specific_yield(self, xy):
        return torch.full((len(xy), 1), self.sy)

    def recharge_coef(self, xy):
        return torch.full((len(xy), 1), self.cr)

    def pumping_intensity(self, xy):
        return torch.full((len(xy), 1), self.cp)

    def relative_profile(self, t, baseline_t):
        return 1 + self.A * torch.sin(self.w * (t * TAU + TC))


def _setup(window=3):
    mg = MonthGrid(("2013-01", "2022-04"), t_hat)
    xy = torch.zeros(4, 2)
    k0 = torch.tensor([0, 5, 40, mg.n - window])
    return mg, xy, k0


def test_recharge_only_balances_exactly():
    mg, xy, k0 = _setup()
    fr = torch.full((4, 3), 2e-3)                       # 2 mm/day surplus anomaly every month
    s_h, sy, cr = 3.0, 0.02, 0.1
    days = torch.stack([mg.days[k:k + 3].sum() for k in k0])
    dt_hat = torch.stack([mg.t_end[k + 2] - mg.t_start[k] for k in k0])
    a = 1.0
    r = integral_residual(Stub(a=a, sy=sy, cr=cr, cp=0.0), xy, k0, 3, mg, fr, torch.zeros(1), s_h, 50.0, 3e5, 4e5)
    expect = sy * a * dt_hat * s_h - cr * 2e-3 * days
    assert torch.allclose(r[:, 0], expect, rtol=1e-5, atol=1e-9)


def test_pumping_quadrature_matches_exact_integral():
    mg, xy, k0 = _setup(window=1)
    A, cp = 0.7, 2e-4
    r = integral_residual(Stub(cr=0.0, cp=cp, A=A), xy, k0, 1, mg, torch.zeros(4, 1), torch.zeros(1),
                          3.0, 50.0, 3e5, 4e5)
    w = 2 * math.pi / 365.25
    for i, k in enumerate(k0.tolist()):
        da = float(mg.t_start[k]) * TAU + TC
        db = float(mg.t_end[k]) * TAU + TC
        exact = A * (math.cos(w * da) - math.cos(w * db)) / w   # ∫ (g/ḡ − 1) dt
        assert math.isclose(float(r[i, 0]), cp * exact, rel_tol=1e-4, abs_tol=1e-10)  # residual = +pumping


def test_lateral_term_uses_physical_laplacian():
    mg, xy, k0 = _setup(window=1)
    b, s_h, T, Lx, Ly = 0.5, 3.0, 50.0, 3e5, 4e5
    r = integral_residual(Stub(b=b, cr=0.0, cp=0.0), xy, k0, 1, mg, torch.zeros(4, 1), torch.zeros(1),
                          s_h, T, Lx, Ly)
    lap = s_h * 2 * b * (1 / Lx**2 + 1 / Ly**2)        # ∇²(s_h·b(x̂²+ŷ²)) in 1/m
    expect = -T * lap * mg.days[k0]
    assert torch.allclose(r[:, 0], expect, rtol=1e-5)


def test_integral_residual_vanishes_on_twin_truth():
    """End-to-end: the twin's true heads and fields satisfy the integral residual (units, signs, forcing
    lookup and quadrature all consistent). Needs the processed data; skipped otherwise."""
    import pandas as pd
    import pytest

    from aquifer_pinn.config import BACKEND_DIR, PROCESSED_DIR, load_yaml

    if not (PROCESSED_DIR / "era5land").exists():
        pytest.skip("processed data not on this machine")
    from aquifer_pinn.data import twin as TW
    from aquifer_pinn.data.assemble import M_PER_DEG_LAT, build, month_mid_days

    cfg = load_yaml(BACKEND_DIR / "configs" / "pinn_inverse_v4.yaml")
    D = build(period=tuple(cfg["period"]), device="cpu", **cfg["data"])
    sim = TW.simulate(D, T=cfg["physics"]["transmissivity"])
    g = D.geo
    base = month_mid_days(pd.period_range("2013-01", "2019-12", freq="M").strftime("%Y-%m").tolist())

    def lonlat(xy):
        return (xy[:, 0].detach().numpy() * g.Lx / g.m_per_deg_lon + g.lon_c,
                xy[:, 1].detach().numpy() * g.Ly / M_PER_DEG_LAT + g.lat_c)

    def col(a):
        return torch.tensor(np.asarray(a), dtype=torch.float32)[:, None]

    class Truth(torch.nn.Module):
        def u(self, xyt):
            return col(TW._sample(sim, *lonlat(xyt), xyt[:, 2].detach().numpy() * g.tau + g.t_c) / D.scales.s_h)

        def specific_yield(self, xy):
            return col(TW.sy_true(*lonlat(xy)))

        def recharge_coef(self, xy):
            return col(TW.cr_true(*lonlat(xy)))

        def pumping_intensity(self, xy):
            return col(TW.cp_true(*lonlat(xy)))

        def relative_profile(self, t, baseline_t):
            return col(TW.relative_profile_true(t[:, 0].detach().numpy() * g.tau + g.t_c, base))

    mg = MonthGrid(tuple(cfg["period"]), g.t_hat)
    rng = np.random.default_rng(0)
    xyt = D.sample_collocation(2000, rng, "cpu").detach()
    lon, lat = lonlat(xyt)  # snap to ERA5 cell centres: truth sample and forcing lookup use the same cell
    lon = np.round((lon - D.forcing_lon[0]) / 0.1) * 0.1 + D.forcing_lon[0]
    lat = np.round((lat - D.forcing_lat[0]) / 0.1) * 0.1 + D.forcing_lat[0]
    xy = torch.tensor(g.to_hat(lon, lat, np.zeros(len(lon)))[:, :2])
    k0 = torch.tensor(rng.integers(0, mg.n, len(xy)))
    fr = D.lookup_fr(torch.cat([xy, mg.t_mid[k0][:, None]], 1))
    r = integral_residual(Truth(), xy, k0, 1, mg, fr, torch.zeros(1), D.scales.s_h, 50.0, g.Lx, g.Ly,
                          lateral=False)
    ref = 1e-3 * float(mg.days.mean())
    assert float(r.pow(2).mean().sqrt()) / ref < 0.01


def test_observed_increments_weights_and_forcing():
    """Mid-month to mid-month: half of each end month + all months between; F integrates monthly forcing."""
    import pandas as pd

    from aquifer_pinn.physics.water_balance import ObservedIncrements

    mg = MonthGrid(("2013-01", "2013-12"), t_hat)

    class FakeD:
        class geo:
            @staticmethod
            def to_hat(lon, lat, t):
                return np.stack([np.asarray(lon) * 0, np.asarray(lat) * 0, np.asarray(t)], -1).astype(np.float32)

        @staticmethod
        def lookup_fr(pts):
            return torch.full((len(pts), 1), 1e-3)  # 1 mm/day every month

    frame = pd.DataFrame({"station_id": "w", "month": ["2013-01", "2013-04", "2013-05"],
                          "lon": 76.0, "lat": 14.0, "dh_m": [0.0, 0.3, 0.1]})
    inc = ObservedIncrements(frame, FakeD, mg)
    assert inc.n == 2
    assert inc.weights[0].tolist()[:5] == [0.5, 1.0, 1.0, 0.5, 0.0]
    assert torch.allclose(inc.dh[:, 0], torch.tensor([0.3, -0.2]))
    span = 0.5 * 31 + 28 + 31 + 0.5 * 30
    assert abs(float(inc.span_days[0]) - span) < 1e-4 and abs(float(inc.F[0]) - 1e-3 * span) < 1e-7
    # pure recharge, S_y·Δh = c_R·F exactly -> zero residual
    r = inc.residual(Stub(sy=1.0, cr=0.3 / float(inc.F[0]), cp=0.0), torch.zeros(1))
    assert abs(float(r[0])) < 1e-6
