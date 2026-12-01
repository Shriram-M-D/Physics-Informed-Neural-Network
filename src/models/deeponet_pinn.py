"""
R5a: DeepONet-PINN for Karnataka Groundwater
─────────────────────────────────────────────
Architecture:
  BranchNet  : encodes the GRACE TWS input function u(mascon, t) → branch embedding (p,)
  TrunkNet   : encodes query location (lat_n, lon_n, t_norm) with Fourier features → trunk embedding (p,)
  Inner product: h = Σ branch_i · trunk_i + bias
  Physics:   Boussinesq PDE residual at collocation points via autograd
  GRACE loss: volume-integral constraint per mascon-month

Key design choices (informed by PINN degradation analysis):
  - grace_weight = 0.15 (NOT 1.0 — reduces over-regularization from satellite data)
  - Shared Fourier frequency matrix B (fixed after init) for consistency
  - Per-station learned bias correction h0(station) to reduce spatial offset errors
  - Warmup: first 2000 iters data-only, then ramp in PDE loss over 1000 iters
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Optional, Tuple


# ── Fourier embedding ─────────────────────────────────────────────────────────

class FourierEmbedding(nn.Module):
    """Random Fourier features; B is fixed (not trained)."""
    def __init__(self, in_dim: int, n_fourier: int, sigma: float = 0.5):
        super().__init__()
        B = torch.randn(in_dim, n_fourier) * sigma
        self.register_buffer("B", B)
        self.out_dim = 2 * n_fourier

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        proj = x @ self.B          # (N, n_fourier)
        return torch.cat([torch.sin(proj), torch.cos(proj)], dim=-1)


# ── Branch Net (input function encoder) ─────────────────────────────────────

class BranchNet(nn.Module):
    """
    Encodes the GRACE TWS time series u ∈ R^(n_months × n_mascons) into a
    fixed-size branch embedding of shape (p,).

    Uses a 1-D temporal CNN followed by an MLP projector.
    """
    def __init__(self, n_mascons: int = 6, n_months: int = 85,
                 conv_channels: int = 32, hidden: int = 256, p: int = 128):
        super().__init__()
        self.n_months   = n_months
        self.n_mascons  = n_mascons

        # Temporal conv: (batch, n_mascons, n_months)
        # n_months=85 → after pool stride-5 → 17 → flatten
        # Using stride pooling instead of AdaptiveAvgPool (MPS compat issue)
        pool_stride = 5          # 85 // 5 = 17 steps after pool
        self._pool_out = n_months // pool_stride
        self.conv = nn.Sequential(
            nn.Conv1d(n_mascons, conv_channels, kernel_size=5, padding=2),
            nn.GELU(),
            nn.Conv1d(conv_channels, conv_channels, kernel_size=5, padding=2),
            nn.GELU(),
            nn.Conv1d(conv_channels, conv_channels, kernel_size=3, padding=1),
            nn.GELU(),
            nn.AvgPool1d(kernel_size=pool_stride, stride=pool_stride),
        )
        # MLP projector
        self.mlp = nn.Sequential(
            nn.Linear(conv_channels * self._pool_out, hidden),
            nn.GELU(),
            nn.LayerNorm(hidden),
            nn.Linear(hidden, p),
        )
        self.p = p

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        """
        u: (n_months, n_mascons) — the whole GRACE time series
        Returns: (p,) branch embedding (single global context vector)
        """
        # Add batch dim: (1, n_mascons, n_months)
        x = u.T.unsqueeze(0)       # (1, n_mascons, n_months)
        x = self.conv(x)           # (1, conv_channels, 16)
        x = x.view(1, -1)          # (1, conv_channels*16)
        x = self.mlp(x)            # (1, p)
        return x.squeeze(0)        # (p,)


# ── Trunk Net (location-time encoder) ────────────────────────────────────────

class TrunkNet(nn.Module):
    """
    Encodes query point (lat_n, lon_n, t_norm) with Fourier features.
    Output: (N, p) trunk embeddings for N query points.
    """
    def __init__(self, n_fourier: int = 32, sigma: float = 0.5,
                 width: int = 256, depth: int = 5, p: int = 128):
        super().__init__()
        self.fourier = FourierEmbedding(in_dim=3, n_fourier=n_fourier, sigma=sigma)
        in_dim = self.fourier.out_dim

        layers = []
        for i in range(depth):
            layers.append(nn.Linear(in_dim if i == 0 else width, width))
            layers.append(nn.Tanh())   # Tanh for smooth gradients (required for PDE autograd)
        layers.append(nn.Linear(width, p))
        self.net = nn.Sequential(*layers)
        self.p = p

    def forward(self, lat_n: torch.Tensor, lon_n: torch.Tensor,
                t_norm: torch.Tensor) -> torch.Tensor:
        """
        lat_n, lon_n, t_norm: (N,) each
        Returns: (N, p)
        """
        coords = torch.stack([lat_n, lon_n, t_norm], dim=-1)  # (N, 3)
        feat   = self.fourier(coords)                           # (N, 2*n_fourier)
        return self.net(feat)                                   # (N, p)


# ── Learned parameter fields ──────────────────────────────────────────────────

class ParameterFieldNet(nn.Module):
    """
    Learns spatially varying hydraulic parameters: Sy(lat,lon), cr(lat,lon), cp(lat,lon,t).
    """
    def __init__(self, n_fourier: int = 16, sigma: float = 0.5, width: int = 64):
        super().__init__()
        self.fourier_xy = FourierEmbedding(in_dim=2, n_fourier=n_fourier, sigma=sigma)
        self.fourier_xyt = FourierEmbedding(in_dim=3, n_fourier=n_fourier, sigma=sigma)

        # Specific yield Sy ∈ [0.005, 0.05] — spatial only
        self.sy_net = nn.Sequential(
            nn.Linear(self.fourier_xy.out_dim, width), nn.Tanh(),
            nn.Linear(width, width), nn.Tanh(),
            nn.Linear(width, 1), nn.Sigmoid()
        )
        # Recharge coefficient cr ∈ [0, cr_max] — spatial only
        self.cr_net = nn.Sequential(
            nn.Linear(self.fourier_xy.out_dim, width), nn.Tanh(),
            nn.Linear(width, width), nn.Tanh(),
            nn.Linear(width, 1), nn.Sigmoid()
        )
        # Pumping cp ∈ [0, cp_max] — spatiotemporal
        self.cp_net = nn.Sequential(
            nn.Linear(self.fourier_xyt.out_dim, width), nn.Tanh(),
            nn.Linear(width, width), nn.Tanh(),
            nn.Linear(width, 1), nn.Sigmoid()
        )

        # Physical ranges
        self.sy_min, self.sy_max = 0.005, 0.05
        self.cr_max = 0.2
        self.cp_max_mm_yr = 200.0  # mm/yr converted to model units

    def forward(self, lat_n: torch.Tensor, lon_n: torch.Tensor,
                t_norm: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        xy  = torch.stack([lat_n, lon_n], dim=-1)
        xyt = torch.stack([lat_n, lon_n, t_norm], dim=-1)

        f_xy  = self.fourier_xy(xy)
        f_xyt = self.fourier_xyt(xyt)

        sy = self.sy_net(f_xy).squeeze(-1) * (self.sy_max - self.sy_min) + self.sy_min
        cr = self.cr_net(f_xy).squeeze(-1) * self.cr_max
        cp = self.cp_net(f_xyt).squeeze(-1) * self.cp_max_mm_yr

        return sy, cr, cp


# ── Full DeepONet-PINN ────────────────────────────────────────────────────────

class DeepONetPINN(nn.Module):
    """
    Physics-Informed DeepONet for Karnataka groundwater head.

    Forward pass returns h(x,y,t) for query points.
    Physics residuals are computed separately via compute_pde_residual().
    """
    def __init__(
        self,
        n_mascons:    int   = 6,
        n_grace_months: int = 85,
        p:            int   = 128,
        trunk_fourier: int  = 32,
        trunk_sigma:  float = 0.5,
        trunk_width:  int   = 256,
        trunk_depth:  int   = 5,
        conv_channels: int  = 32,
        param_fourier: int  = 16,
        n_stations:   int   = 1542,   # kept for API compat; embedding removed
    ):
        super().__init__()
        self.branch = BranchNet(
            n_mascons=n_mascons, n_months=n_grace_months,
            conv_channels=conv_channels, hidden=256, p=p
        )
        self.trunk = TrunkNet(
            n_fourier=trunk_fourier, sigma=trunk_sigma,
            width=trunk_width, depth=trunk_depth, p=p
        )
        self.params = ParameterFieldNet(
            n_fourier=param_fourier, sigma=trunk_sigma, width=64
        )
        self.bias = nn.Parameter(torch.zeros(1))

        # NOTE: Per-station learned embedding removed — it leaks only to training stations
        # and leaves val/test biases at zero init (makes per-well NSE worse, not better).
        # Instead we use closed-form post-hoc bias correction in metrics.py:evaluate().
        # (apply_station_bias_correction subtracts per-station mean residual at eval time)

        self.p = p
        self.n_stations = n_stations

        # Store branch embedding (computed once per training step from GRACE data)
        self._branch_emb: Optional[torch.Tensor] = None

    def encode_branch(self, grace_u: torch.Tensor):
        """Pre-compute branch embedding from full GRACE time series."""
        self._branch_emb = self.branch(grace_u)   # (p,)

    def forward(self, lat_n: torch.Tensor, lon_n: torch.Tensor,
                t_norm: torch.Tensor,
                station_idx: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Returns h_norm at query points (N,).
        encode_branch() must be called first each training step.
        station_idx: ignored (kept for API compatibility). Bias correction is
                     done post-hoc analytically in metrics.py:apply_station_bias_correction()
        """
        assert self._branch_emb is not None, "Call encode_branch() first"
        trunk = self.trunk(lat_n, lon_n, t_norm)      # (N, p)
        b     = self._branch_emb                       # (p,)
        h     = (trunk * b).sum(dim=-1) + self.bias   # (N,)
        return h

    def compute_pde_residual(self, lat_n: torch.Tensor, lon_n: torch.Tensor,
                              t_norm: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Compute PDE residual at collocation points using autograd.
        Returns: (residual, sy, cr, cp)
        """
        lat_n  = lat_n.detach().requires_grad_(True)
        lon_n  = lon_n.detach().requires_grad_(True)
        t_norm = t_norm.detach().requires_grad_(True)

        h = self.forward(lat_n, lon_n, t_norm)         # (N,)

        # Autograd derivatives
        ones = torch.ones_like(h)
        dh_dlat, dh_dlon, dh_dt = torch.autograd.grad(
            h, [lat_n, lon_n, t_norm], grad_outputs=ones,
            create_graph=True, retain_graph=True
        )

        d2h_dlat2 = torch.autograd.grad(
            dh_dlat, lat_n, grad_outputs=ones,
            create_graph=True, retain_graph=True
        )[0]
        d2h_dlon2 = torch.autograd.grad(
            dh_dlon, lon_n, grad_outputs=ones,
            create_graph=True, retain_graph=True
        )[0]
        laplacian = d2h_dlat2 + d2h_dlon2              # (N,)

        # Hydraulic parameters at collocation points
        sy, cr, cp = self.params(lat_n, lon_n, t_norm)

        # Normalised PDE: Sy·dh/dt ≈ T·∇²h + (cr - cp)
        # T is absorbed into normalisation; use T_norm = 1.0
        T_norm = 1.0
        source = (cr - cp * 0.001)   # scale cp to match cr units
        pde_res = sy * dh_dt - T_norm * laplacian - source

        return pde_res, sy, cr, cp


# ── Default config ─────────────────────────────────────────────────────────────

DEFAULT_CONFIG = {
    "name": "r5a_v3_deeponet_pinn_debiased",
    "seed": 42,
    "model": {
        "p": 128,
        "trunk_fourier": 32,
        "trunk_sigma": 0.5,
        "trunk_width": 256,
        "trunk_depth": 5,
        "conv_channels": 32,
        "param_fourier": 16,
    },
    "train": {
        "iters": 15000,
        "warmup_iters": 2000,     # data-only
        "ramp_iters": 3000,       # slow ramp — avoids destabilising the data fit
        "lr": 1e-3,
        "lr_schedule": "cosine",
        "n_collocation": 8192,
        "resample_every": 500,
        "log_every": 250,
        "batch_wells": 4096,      # subsample wells each iter
        "early_stop_patience": 4000,  # increased from 2000 — more room to converge after PDE ramp
    },
    "loss_weights": {
        "wells":          1.0,
        "grace":          0.10,   # ← critical: low weight avoids GRACE over-regularization
        "pde":            0.20,   # ← reduced from 0.5; clamped internally at 0.5
        "monsoon_prior":  0.01,
        "sy_prior":       0.01,
    },
}
