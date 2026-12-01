"""
R6: PirateNet-PINN for Karnataka groundwater anomalies (dh_m)
==============================================================
A physics-informed coordinate network that predicts the groundwater-head ANOMALY
dh(x, y, t) [m] (the same target the LSTM / XGBoost baselines are scored on) and
obeys a metric-scaled 2-D Boussinesq balance in physical units.

What changed relative to R5a (DeepONet-PINN), bug by bug (see reports/initial_repository_audit.md):

 1. Target     : dh_m anomaly, NOT head_m (head_m is >99 % static topography).
 2. PDE loss   : never clamped here. The residual is non-dimensionalised by a fixed
                 characteristic flux F0 (not by the network) and balanced adaptively
                 by gradient norms in the trainer, so physics gradients stay alive.
 3. Coordinates: derivatives are taken in metres and days:  d/dY = (1/lat_span_m) d/dlat_n,
                 d/dX = (1/lon_span_m) d/dlon_n, d/dt = (1/t_max_days) d/dt_norm
                 (lon_span_m includes cos(lat) -> no anisotropy distortion).
 4. Branch     : no static single-vector branch. GRACE enters as a *time-dependent, spatially
                 localised* input g(x, y, t - lag) (several lags). Recharge is
                 R(x, y, t) = A_R(x, y) * monsoon_pulse(t) * exp(gamma * g_regional(t)) and
                 pumping P(x, y, t) = A_P(x, y) * dry_season_pulse(t): different seasonal
                 supports + non-negativity remove the exact (R + d, P + d) nullspace.
 5. GRACE scale: mass conservation in physical water depth, handled in the trainer:
                 mean_{x in mascon} Sy(x) * dh(x, t)  vs  gws_mm / 1000.

Backbone: PirateNet blocks (adaptive residual, alpha initialised at 0) on top of multi-scale
random Fourier features of the (metric) coordinates, annual harmonics, DEM features and
GRACE features.

Public API is deliberately compatible with the old DeepONetPINN so the independent test
suite can drive it:  model(lat_n, lon_n, t_norm, station_idx=None) -> h_norm,
model.encode_branch(grace_u), model.compute_pde_residual(lat_n, lon_n, t_norm)
-> (residual_nondim, sy, cr_mm_day, cp_mm_day), model.params(lat_n, lon_n, t_norm).
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

L_SCALE_M = 400_000.0      # coordinate scale fed to the network (metres)
F0_M_PER_DAY = 1.0e-4      # characteristic flux (0.1 mm/day) used to non-dimensionalise the residual
DAYS_PER_YEAR = 365.25


# ── helpers ────────────────────────────────────────────────────────────────────

def _interp1d(t: torch.Tensor, grid: torch.Tensor, values: torch.Tensor) -> torch.Tensor:
    """Quintic-smoothstep (C2) interpolation between grid nodes (differentiable in t). grid:(M,) increasing, values:(M,C), t:(N,)."""
    t = torch.clamp(t, grid[0], grid[-1])
    idx = torch.searchsorted(grid.contiguous(), t.detach().contiguous()).clamp(1, grid.shape[0] - 1)
    t0, t1 = grid[idx - 1], grid[idx]
    f = ((t - t0) / (t1 - t0).clamp_min(1e-12))
    w = (f * f * f * (f * (6.0 * f - 15.0) + 10.0)).unsqueeze(-1)   # quintic smoothstep: C2 (no kinks in 1st/2nd derivatives)
    return values[idx - 1] * (1.0 - w) + values[idx] * w


class MultiScaleFourier(nn.Module):
    """Fixed random Fourier features at several length scales (2*pi inside)."""

    def __init__(self, in_dim: int, n_fourier: int, sigmas: Tuple[float, ...], seed: int = 0):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        Bs = [torch.randn(in_dim, n_fourier, generator=g) * s for s in sigmas]
        self.register_buffer("B", torch.cat(Bs, dim=1))
        self.out_dim = 2 * self.B.shape[1]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        proj = 2.0 * math.pi * (x @ self.B.to(x.dtype))
        return torch.cat([torch.sin(proj), torch.cos(proj)], dim=-1)


class PirateBlock(nn.Module):
    """PirateNet adaptive residual block (Wang et al. 2024). alpha starts at 0 -> identity."""

    def __init__(self, width: int):
        super().__init__()
        self.l1, self.l2, self.l3 = nn.Linear(width, width), nn.Linear(width, width), nn.Linear(width, width)
        self.alpha = nn.Parameter(torch.zeros(1))

    def forward(self, x, U, V):
        f = F.silu(self.l1(x))
        z1 = f * U + (1.0 - f) * V
        g = F.silu(self.l2(z1))
        z2 = g * U + (1.0 - g) * V
        h = F.silu(self.l3(z2))
        return self.alpha * h + (1.0 - self.alpha) * x


class ParameterFields(nn.Module):
    """Sy(x,y), T(x,y), recharge R(x,y,t), pumping P(x,y,t) with physically-shaped seasonality."""

    def __init__(self, width: int = 48):
        super().__init__()
        self.fourier = MultiScaleFourier(2, 12, (0.7, 2.0), seed=11)
        d = self.fourier.out_dim + 1  # + normalised elevation

        def head(bias0: float) -> nn.Sequential:
            m = nn.Sequential(nn.Linear(d, width), nn.Tanh(), nn.Linear(width, width), nn.Tanh(), nn.Linear(width, 1))
            nn.init.zeros_(m[-1].weight)
            nn.init.constant_(m[-1].bias, bias0)
            return m

        self.sy_net = head(-0.69)    # sigmoid -> 0.333 -> Sy = 0.02
        self.t_net = head(-2.3)      # T ~ 50 m2/day
        self.ar_net = head(-1.9)     # A_R ~ 0.2 mm/day (~73 mm/yr)
        self.ap_net = head(-1.9)     # A_P ~ 0.2 mm/day
        # seasonal templates (von Mises pulses) + GRACE modulation of recharge
        self.kr_raw = nn.Parameter(torch.tensor(0.0))
        self.cr_raw = nn.Parameter(torch.tensor(0.0))     # centre of monsoon recharge (day-of-year 160..260)
        self.kp_raw = nn.Parameter(torch.tensor(0.0))
        self.cp_raw = nn.Parameter(torch.tensor(0.0))     # centre of dry-season pumping (day-of-year 20..140)
        self.gamma_raw = nn.Parameter(torch.tensor(-1.0))
        self.sy_min, self.sy_max = 0.005, 0.05
        self.t_min, self.t_max = 5.0, 500.0
        self.a_max = 1.5   # mm/day (annual-mean amplitude)
        # Net UNMODELLED flux E(x,y,t) [mm/day], bounded and explicitly penalised in the trainer: it carries
        # what seasonal templates cannot (interannual recharge anomalies, pumping variability). Reported as a
        # diagnostic (fraction of storage flux explained by the physical R-P part vs E).
        self.e_max = 0.6
        self.e_net = nn.Sequential(nn.Linear(self.fourier.out_dim + 4, width), nn.Tanh(),
                                   nn.Linear(width, width), nn.Tanh(), nn.Linear(width, 1))
        nn.init.zeros_(self.e_net[-1].weight)
        nn.init.zeros_(self.e_net[-1].bias)
        # GRACE storage-amplification factor eta (>=1): GRACE GWS integrates storage the shallow CGWB wells do
        # not sample (deeper aquifer, surface water, soil residual). Learned, reported, regularised.
        self.log_eta = nn.Parameter(torch.tensor(math.log(3.0)))

    def _feat(self, X, Y, elev_n):
        return torch.cat([self.fourier(torch.stack([X, Y], -1)), elev_n.unsqueeze(-1)], -1)

    def static_fields(self, X, Y, elev_n):
        f = self._feat(X, Y, elev_n)
        sy = self.sy_min + (self.sy_max - self.sy_min) * torch.sigmoid(self.sy_net(f)).squeeze(-1)
        T = self.t_min + (self.t_max - self.t_min) * torch.sigmoid(self.t_net(f)).squeeze(-1)
        ar = self.a_max * torch.sigmoid(self.ar_net(f)).squeeze(-1)
        ap = self.a_max * torch.sigmoid(self.ap_net(f)).squeeze(-1)
        return sy, T, ar, ap

    def pulses(self, t_days, g_reg):
        kr = 0.5 + 2.5 * torch.sigmoid(self.kr_raw)
        kp = 0.3 + 2.7 * torch.sigmoid(self.kp_raw)
        phi_r = 2 * math.pi * (160.0 + 100.0 * torch.sigmoid(self.cr_raw)) / DAYS_PER_YEAR
        phi_p = 2 * math.pi * (20.0 + 120.0 * torch.sigmoid(self.cp_raw)) / DAYS_PER_YEAR
        ph = 2 * math.pi * t_days / DAYS_PER_YEAR
        m_r = torch.exp(kr * (torch.cos(ph - phi_r) - 1.0)) / torch.special.i0e(kr)   # annual mean == 1
        m_p = torch.exp(kp * (torch.cos(ph - phi_p) - 1.0)) / torch.special.i0e(kp)
        gamma = torch.sigmoid(self.gamma_raw)                                           # 0..1
        mod = torch.exp(gamma * torch.clamp(g_reg, -2.5, 2.5))
        return m_r * mod, m_p

    def net_flux_E(self, X, Y, t_days, g_reg):
        ph = 2 * math.pi * t_days / DAYS_PER_YEAR
        f = torch.cat([self.fourier(torch.stack([X, Y], -1)), torch.stack(
            [torch.sin(ph), torch.cos(ph), torch.clamp(g_reg, -2.5, 2.5), torch.zeros_like(ph)], -1)], -1)
        return self.e_max * torch.tanh(self.e_net(f).squeeze(-1))

    @property
    def eta(self):
        return torch.exp(self.log_eta).clamp(1.0, 8.0)

    def forward_with_T(self, X, Y, elev_n, t_days, g_reg):
        sy, T, ar, ap = self.static_fields(X, Y, elev_n)
        m_r, m_p = self.pulses(t_days, g_reg)
        return sy, T, ar * m_r, ap * m_p        # cr, cp in mm/day

    def forward(self, lat_n, lon_n, t_norm):    # signature used by the test-suite
        raise RuntimeError("Use PirateGWPINN.params(lat_n, lon_n, t_norm) wrapper")


class PirateGWPINN(nn.Module):
    arch = "pirate_gw"

    def __init__(
        self,
        geom: Dict[str, float],
        grace_t: torch.Tensor,                # (M,) normalised time grid of the GRACE series
        grace_u: torch.Tensor,                # (M, K) normalised TWS
        mascon_lat_n: torch.Tensor,           # (K,)
        mascon_lon_n: torch.Tensor,           # (K,)
        dem: Dict[str, np.ndarray],
        width: int = 128,
        n_blocks: int = 3,
        n_fourier: int = 24,
        sigmas: Tuple[float, ...] = (1.0, 3.0, 8.0),
        use_abs_time: bool = True,
        out_bound: float = 4.0,
        use_dem: bool = True,
        use_grace: bool = True,
        grace_lags_days: Tuple[float, ...] = (0.0, 45.0, 90.0, 180.0),
        seed: int = 0,
        station_idx_compat: int = 0,
    ):
        super().__init__()
        self.cfg = dict(width=width, n_blocks=n_blocks, n_fourier=n_fourier, sigmas=list(sigmas),
                        use_abs_time=use_abs_time, out_bound=out_bound, use_dem=use_dem, use_grace=use_grace,
                        grace_lags_days=list(grace_lags_days), seed=seed)
        for k, v in geom.items():
            self.register_buffer(f"g_{k}", torch.tensor(float(v)))
        self.geom_keys = list(geom.keys())
        self.use_abs_time, self.use_dem, self.use_grace = use_abs_time, use_dem, use_grace
        self.out_bound = float(out_bound)
        self.register_buffer("grace_t", grace_t.clone().float())
        self.register_buffer("grace_u", grace_u.clone().float())
        self.register_buffer("m_lat", mascon_lat_n.clone().float())
        self.register_buffer("m_lon", mascon_lon_n.clone().float())
        self.register_buffer("lags_buf", torch.tensor(grace_lags_days, dtype=torch.float32))
        # DEM (normalised) as buffers; bilinear sampling is differentiable in (lat, lon)
        self.register_buffer("dem_lat", torch.tensor(dem["lat"], dtype=torch.float32))
        self.register_buffer("dem_lon", torch.tensor(dem["lon"], dtype=torch.float32))
        self.register_buffer("dem_stack", torch.tensor(
            np.stack([dem["elev"] / 1000.0 - 0.6, dem["slope"] / 20.0, dem["relief"] / 50.0], 0), dtype=torch.float32))

        self.sp_fourier = MultiScaleFourier(2, n_fourier, tuple(sigmas), seed=seed + 1)
        self.st_fourier = MultiScaleFourier(3, 8, (0.7, 2.0), seed=seed + 2)     # joint (x, y, t) low-frequency
        n_time = 4 + (2 * 6 if use_abs_time else 0)
        n_dem = 3 if use_dem else 0
        n_grace = (len(grace_lags_days) + 2) if use_grace else 0
        in_dim = self.sp_fourier.out_dim + self.st_fourier.out_dim + n_time + n_dem + n_grace
        self.embed = nn.Linear(in_dim, width)
        self.U = nn.Linear(width, width)
        self.V = nn.Linear(width, width)
        self.blocks = nn.ModuleList([PirateBlock(width) for _ in range(n_blocks)])
        self.out = nn.Linear(width, 1)
        self.register_buffer("t_fourier_B", torch.randn(1, 6, generator=torch.Generator().manual_seed(seed + 3)) * 1.5)
        self.field = ParameterFields()
        self.param_bounds = {"sy": (0.005, 0.05), "cr": (0.0, 80.0), "cp": (0.0, 7.0)}
        self.n_stations = station_idx_compat

    # ── geometry ──────────────────────────────────────────────────────────────
    def _phys(self, lat_n, lon_n, t_norm):
        g = lambda k: getattr(self, f"g_{k}").to(lat_n.dtype)
        X = lon_n * g("lon_span_m") / L_SCALE_M
        Y = lat_n * g("lat_span_m") / L_SCALE_M
        t_days = t_norm * g("t_max_days")
        lat = g("lat_min") + lat_n * (g("lat_max") - g("lat_min"))
        lon = g("lon_min") + lon_n * (g("lon_max") - g("lon_min"))
        return X, Y, t_days, lat, lon

    def _dem_at(self, lat, lon):
        la, lo = self.dem_lat.to(lat.dtype), self.dem_lon.to(lat.dtype)
        fy = ((lat - la[0]) / (la[1] - la[0])).clamp(0, la.shape[0] - 1.001)
        fx = ((lon - lo[0]) / (lo[1] - lo[0])).clamp(0, lo.shape[0] - 1.001)
        y0, x0 = fy.detach().floor().long(), fx.detach().floor().long()
        wy, wx = (fy - y0.to(fy.dtype)).unsqueeze(0), (fx - x0.to(fx.dtype)).unsqueeze(0)
        wy = wy * wy * wy * (wy * (6 * wy - 15) + 10)               # quintic smoothstep: C2 DEM sampling
        wx = wx * wx * wx * (wx * (6 * wx - 15) + 10)
        S = self.dem_stack.to(lat.dtype)
        v00, v01 = S[:, y0, x0], S[:, y0, x0 + 1]
        v10, v11 = S[:, y0 + 1, x0], S[:, y0 + 1, x0 + 1]
        out = (v00 * (1 - wy) * (1 - wx) + v01 * (1 - wy) * wx + v10 * wy * (1 - wx) + v11 * wy * wx)
        return out.T                                                        # (N, 3)

    def _grace_feats(self, lat_n, lon_n, t_days):
        dt = self.g_t_max_days.to(t_days.dtype)
        gt, gu = self.grace_t.to(t_days.dtype), self.grace_u.to(t_days.dtype)
        # soft spatial assignment of the query to the 6 mascon centroids (isotropic in km)
        dlat = (lat_n.unsqueeze(-1) - self.m_lat.to(lat_n.dtype)) * self.g_lat_span_m.to(lat_n.dtype)
        dlon = (lon_n.unsqueeze(-1) - self.m_lon.to(lat_n.dtype)) * self.g_lon_span_m.to(lat_n.dtype)
        w = torch.softmax(-(dlat ** 2 + dlon ** 2) / (2 * (150_000.0) ** 2), dim=-1)   # (N, K)
        feats = []
        for lag in self.lags_buf.to(t_days.dtype):
            tn = (t_days - lag) / dt
            u = _interp1d(tn, gt, gu)                                       # (N, K)
            feats.append((w * u).sum(-1))
        u0 = _interp1d(t_days / dt, gt, gu)
        feats.append(u0.mean(-1))                                          # regional mean now
        u_far = _interp1d((t_days - 365.25) / dt, gt, gu)
        feats.append((w * (u0 - u_far)).sum(-1))                           # 1-yr change (local)
        return torch.stack(feats, -1), u0.mean(-1)

    # ── GRACE / branch API (compat with the old DeepONet interface) ───────────
    def encode_branch(self, grace_u: torch.Tensor):
        with torch.no_grad():
            self.grace_u.copy_(grace_u.to(device=self.grace_u.device, dtype=self.grace_u.dtype))

    # ── forward ───────────────────────────────────────────────────────────────
    def _features(self, lat_n, lon_n, t_norm):
        X, Y, t_days, lat, lon = self._phys(lat_n, lon_n, t_norm)
        feats = [self.sp_fourier(torch.stack([X, Y], -1)),
                 self.st_fourier(torch.stack([X, Y, t_days / (DAYS_PER_YEAR * 4.0)], -1))]
        ph = 2 * math.pi * t_days / DAYS_PER_YEAR
        feats.append(torch.stack([torch.sin(ph), torch.cos(ph), torch.sin(2 * ph), torch.cos(2 * ph)], -1))
        if self.use_abs_time:
            tau = (t_days / (DAYS_PER_YEAR * 9.25)).unsqueeze(-1)           # 0..1 over the record
            proj = 2 * math.pi * tau @ self.t_fourier_B.to(tau.dtype)
            feats += [torch.sin(proj), torch.cos(proj)]
        dem = self._dem_at(lat, lon)
        if self.use_dem:
            feats.append(dem)
        g_reg = torch.zeros_like(t_days)
        if self.use_grace:
            gf, g_reg = self._grace_feats(lat_n, lon_n, t_days)
            feats.append(gf)
        else:
            g_reg = _interp1d(t_days / self.g_t_max_days.to(t_days.dtype), self.grace_t.to(t_days.dtype),
                              self.grace_u.to(t_days.dtype)).mean(-1)
        return torch.cat(feats, -1), dem[:, 0], g_reg, (X, Y, t_days)

    def forward(self, lat_n, lon_n, t_norm, station_idx: Optional[torch.Tensor] = None):
        phi, _, _, _ = self._features(lat_n, lon_n, t_norm)
        x = F.silu(self.embed(phi))
        U, V = F.silu(self.U(x)), F.silu(self.V(x))
        for blk in self.blocks:
            x = blk(x, U, V)
        o = self.out(x).squeeze(-1)
        if self.out_bound > 0:      # soft bound at +-out_bound sigma: removes unphysical blow-ups (a 35 m prediction was seen)
            o = self.out_bound * torch.tanh(o / self.out_bound)
        return o

    def params(self, lat_n, lon_n, t_norm):
        _, elev_n, g_reg, (X, Y, t_days) = self._features(lat_n, lon_n, t_norm)
        sy, _, cr, cp = self.field.forward_with_T(X, Y, elev_n, t_days, g_reg)
        return sy, cr, cp

    def pde_terms(self, lat_n, lon_n, t_norm, create_graph: bool = True) -> Dict[str, torch.Tensor]:
        """Physical Boussinesq terms [m/day] at the given points: storage, diffusion, source."""
        lat_n = lat_n.detach().requires_grad_(True)
        lon_n = lon_n.detach().requires_grad_(True)
        t_norm = t_norm.detach().requires_grad_(True)
        h_norm = self.forward(lat_n, lon_n, t_norm)
        std = self.dh_std
        h = h_norm * std                                                     # metres (offset irrelevant for derivatives)
        ones = torch.ones_like(h)
        d_lat, d_lon, d_t = torch.autograd.grad(h, [lat_n, lon_n, t_norm], grad_outputs=ones, create_graph=True)
        d2_lat = torch.autograd.grad(d_lat, lat_n, grad_outputs=ones, create_graph=True)[0]
        d2_lon = torch.autograd.grad(d_lon, lon_n, grad_outputs=ones, create_graph=True)[0]
        ls_y, ls_x = self.g_lat_span_m.to(h.dtype), self.g_lon_span_m.to(h.dtype)
        lap = d2_lat / ls_y ** 2 + d2_lon / ls_x ** 2                        # 1/m
        dhdt = d_t / self.g_t_max_days.to(h.dtype)                           # m/day
        _, elev_n, g_reg, (X, Y, t_days) = self._features(lat_n, lon_n, t_norm)
        sy, T, cr, cp = self.field.forward_with_T(X, Y, elev_n, t_days, g_reg)
        E = self.field.net_flux_E(X, Y, t_days, g_reg)
        return {"storage": sy * dhdt, "diffusion": T * lap, "source": (cr - cp + E) * 1e-3,
                "source_physical": (cr - cp) * 1e-3, "E": E,
                "sy": sy, "T": T, "cr": cr, "cp": cp, "h_m": h_norm * std + self.dh_mean}

    def compute_pde_residual(self, lat_n, lon_n, t_norm):
        """Returns (residual / F0 [dimensionless], sy, cr [mm/day], cp [mm/day]). Never clamped."""
        d = self.pde_terms(lat_n, lon_n, t_norm)
        res = (d["storage"] - d["diffusion"] - d["source"]) / F0_M_PER_DAY
        return res, d["sy"], d["cr"], d["cp"]

    # ── de-normalisation helpers (stored as buffers so checkpoints are self-contained) ──
    @property
    def dh_std(self):
        return self.g_dh_std

    @property
    def dh_mean(self):
        return self.g_dh_mean

    def denorm(self, h_norm):
        return h_norm * self.g_dh_std.to(h_norm.dtype) + self.g_dh_mean.to(h_norm.dtype)

    # ── factory ───────────────────────────────────────────────────────────────
    @classmethod
    def from_dataset(cls, ds, mcfg: Optional[dict] = None, seed: int = 0, dem: Optional[dict] = None,
                     norm_override: Optional[Tuple[float, float]] = None):
        mcfg = dict(mcfg or {})
        grace_u, grace_t = ds.get_grace_tensor("cpu")
        mm = ds.mascon_meta
        from data.loader import VALID_MASCONS
        lat_c = torch.tensor([(mm.loc[m, "lat_c"] - ds.lat_min) / (ds.lat_max - ds.lat_min) for m in VALID_MASCONS])
        lon_c = torch.tensor([(mm.loc[m, "lon_c"] - ds.lon_min) / (ds.lon_max - ds.lon_min) for m in VALID_MASCONS])
        geom = dict(lat_span_m=ds.lat_span_m, lon_span_m=ds.lon_span_m, t_max_days=float(ds.norm["t_scale"]),
                    lat_min=ds.lat_min, lat_max=ds.lat_max, lon_min=ds.lon_min, lon_max=ds.lon_max,
                    dh_mean=(norm_override[0] if norm_override else ds.norm["dh_mean"]),
                    dh_std=(norm_override[1] if norm_override else ds.norm["dh_std"]))
        dem = dem if dem is not None else ds.get_dem_features()
        keep = {k: mcfg[k] for k in ("width", "n_blocks", "n_fourier", "sigmas", "use_abs_time", "out_bound", "use_dem",
                                     "use_grace", "grace_lags_days") if k in mcfg}
        for k in ("sigmas", "grace_lags_days"):
            if k in keep:
                keep[k] = tuple(keep[k])
        return cls(geom, grace_t, grace_u, lat_c, lon_c, dem, seed=seed, **keep)


DEFAULT_R6_CONFIG = {
    "name": "r6_pirate_pinn",
    "arch": "pirate_gw",
    "target": "dh_m",
    "mode": "simulation",
    "seed": 0,
    "model": {"width": 64, "n_blocks": 2, "n_fourier": 24, "sigmas": [0.5, 1.5, 3.0],
              "use_abs_time": False, "out_bound": 4.0, "use_dem": True, "use_grace": True,
              "grace_lags_days": [0.0, 45.0, 90.0, 180.0]},
    "train": {"iters": 1600, "lr": 1e-3, "weight_decay": 1e-4, "lr_schedule": "cosine",
              "batch_wells": 8192, "n_collocation": 2048, "resample_every": 100, "log_every": 25,
              "warmup_iters": 300, "ramp_iters": 400, "balance_every": 20, "early_stop_patience": 500,
              "grad_clip": 5.0, "n_grace_pts": 16, "grace_mode": "pattern", "grace_sigma0": 0.10,
              "huber_delta": 1.0, "coord_jitter_km": 30.0, "pde_gate": 0.8},
    "loss_weights": {"wells": 1.0, "grace_target_ratio": 0.02, "pde_target_ratio": 0.10, "sy_prior": 0.01,
                     "rate_prior": 0.001, "E_penalty": 0.05},
}
