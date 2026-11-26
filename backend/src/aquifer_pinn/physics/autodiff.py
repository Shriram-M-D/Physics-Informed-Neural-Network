"""Autograd helpers for PDE residuals.

All functions take `u` of shape (N, 1) computed from `x` of shape (N, d) with
`x.requires_grad_(True)`, and return tensors that stay in the graph (create_graph=True)
so the residual can be backpropagated into network weights.
"""

from __future__ import annotations

import torch


def grad(u: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """du/dx for every input column -> (N, d). Returns zeros when u is constant w.r.t. x
    (e.g. the second derivative of a linear term), instead of raising."""
    if not u.requires_grad:
        return torch.zeros_like(x)
    (g,) = torch.autograd.grad(
        u, x, grad_outputs=torch.ones_like(u), create_graph=True, allow_unused=True,
        materialize_grads=True,
    )
    return g


def partial(u: torch.Tensor, x: torch.Tensor, i: int) -> torch.Tensor:
    """du/dx_i -> (N, 1)."""
    return grad(u, x)[:, i : i + 1]


def partial2(u: torch.Tensor, x: torch.Tensor, i: int, j: int | None = None) -> torch.Tensor:
    """d2u/(dx_i dx_j) -> (N, 1). j defaults to i."""
    j = i if j is None else j
    return partial(partial(u, x, i), x, j)


def laplacian(u: torch.Tensor, x: torch.Tensor, dims: list[int]) -> torch.Tensor:
    g = grad(u, x)
    out = torch.zeros_like(u)
    for i in dims:
        out = out + partial(g[:, i : i + 1], x, i)
    return out


def div_k_grad(u: torch.Tensor, k: torch.Tensor, x: torch.Tensor, dims: list[int]) -> torch.Tensor:
    """div(k * grad u) over the listed spatial dims; k may depend on x and/or u (N, 1)."""
    g = grad(u, x)
    out = torch.zeros_like(u)
    for i in dims:
        out = out + partial(k * g[:, i : i + 1], x, i)
    return out
