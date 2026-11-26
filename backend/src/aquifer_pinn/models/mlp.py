"""Fully connected PINN backbone with optional random Fourier features and input normalisation."""

from __future__ import annotations

import math

import torch
from torch import nn

ACTIVATIONS = {"tanh": nn.Tanh, "silu": nn.SiLU, "gelu": nn.GELU}


class Sine(nn.Module):
    def __init__(self, w0: float = 1.0):
        super().__init__()
        self.w0 = w0

    def forward(self, x):
        return torch.sin(self.w0 * x)


class FourierFeatures(nn.Module):
    """gamma(x) = [cos(2 pi B x), sin(2 pi B x)], B ~ N(0, sigma^2) (Tancik et al. 2020)."""

    def __init__(self, in_dim: int, n_features: int, sigma: float, seed: int = 0):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.register_buffer("B", torch.randn(in_dim, n_features, generator=g) * sigma)
        self.out_dim = 2 * n_features

    def forward(self, x):
        proj = 2 * math.pi * x @ self.B
        return torch.cat([torch.cos(proj), torch.sin(proj)], dim=-1)


class MLP(nn.Module):
    """
    Args:
        in_dim, out_dim: input / output sizes.
        width, depth: hidden layer width and number of hidden layers.
        activation: "tanh" | "silu" | "gelu" | "sine".
        lb, ub: per-input lower/upper bounds; inputs are mapped to [-1, 1] inside the network.
        fourier: None or dict(n_features=..., sigma=...).
    """

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        width: int = 64,
        depth: int = 4,
        activation: str = "tanh",
        lb: list[float] | None = None,
        ub: list[float] | None = None,
        fourier: dict | None = None,
        seed: int = 0,
    ):
        super().__init__()
        torch.manual_seed(seed)
        lb = torch.tensor(lb if lb is not None else [-1.0] * in_dim, dtype=torch.float32)
        ub = torch.tensor(ub if ub is not None else [1.0] * in_dim, dtype=torch.float32)
        self.register_buffer("lb", lb)
        self.register_buffer("ub", ub)

        self.ff = FourierFeatures(in_dim, **fourier, seed=seed) if fourier else None
        d = self.ff.out_dim if self.ff else in_dim

        act = (lambda: Sine()) if activation == "sine" else ACTIVATIONS[activation]
        layers: list[nn.Module] = []
        for _ in range(depth):
            lin = nn.Linear(d, width)
            nn.init.xavier_normal_(lin.weight)
            nn.init.zeros_(lin.bias)
            layers += [lin, act()]
            d = width
        out = nn.Linear(d, out_dim)
        nn.init.xavier_normal_(out.weight)
        nn.init.zeros_(out.bias)
        layers.append(out)
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = 2.0 * (x - self.lb) / (self.ub - self.lb) - 1.0
        if self.ff is not None:
            z = self.ff(z)
        return self.net(z)
