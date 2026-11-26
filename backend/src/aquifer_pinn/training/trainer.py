"""Generic two-stage PINN trainer (Adam -> L-BFGS) with gradient-based loss balancing.

A problem supplies `loss_terms`: a dict name -> zero-arg callable returning a scalar loss.
One term is designated the PDE residual (`residual_key`); with balancing enabled, the
weights of all *other* terms are adapted as in Wang, Teng & Perdikaris (2021, SIAM J. Sci.
Comput.):

    lambda_hat_i = max|grad_theta L_res| / mean|grad_theta L_i|
    lambda_i     <- (1 - alpha) * lambda_i + alpha * lambda_hat_i
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field

import torch
from torch import nn


@dataclass
class TrainConfig:
    adam_iters: int = 10_000
    lr: float = 1e-3
    lr_decay_gamma: float = 0.9  # exponential decay applied every `lr_decay_every` steps
    lr_decay_every: int = 5_000
    lbfgs_iters: int = 5_000
    balance: bool = False
    balance_every: int = 100
    balance_alpha: float = 0.9
    log_every: int = 500
    resample_every: int = 0  # 0 = never; else call `resample()` every N Adam steps


@dataclass
class History:
    iteration: list[int] = field(default_factory=list)
    stage: list[str] = field(default_factory=list)
    total: list[float] = field(default_factory=list)
    terms: dict[str, list[float]] = field(default_factory=dict)
    weights: dict[str, list[float]] = field(default_factory=dict)
    seconds: float = 0.0

    def log(self, it: int, stage: str, total: float, terms: dict, weights: dict) -> None:
        self.iteration.append(it)
        self.stage.append(stage)
        self.total.append(total)
        for k, v in terms.items():
            self.terms.setdefault(k, []).append(v)
        for k, v in weights.items():
            self.weights.setdefault(k, []).append(v)

    def to_dict(self) -> dict:
        return {
            "iterations": self.iteration,
            "stage": self.stage,
            "total": self.total,
            "terms": list(self.terms),
            "losses": self.terms,
            "weights": self.weights,
            "seconds": self.seconds,
        }


class Trainer:
    def __init__(
        self,
        model: nn.Module,
        loss_terms: dict[str, Callable[[], torch.Tensor]],
        residual_key: str = "pde",
        weights: dict[str, float] | None = None,
        cfg: TrainConfig | None = None,
        resample: Callable[[], None] | None = None,
        callback: Callable[[int, str], None] | None = None,
    ):
        self.model = model
        self.loss_terms = loss_terms
        self.residual_key = residual_key
        self.weights = {k: 1.0 for k in loss_terms} | (weights or {})
        self.cfg = cfg or TrainConfig()
        self.resample = resample
        self.callback = callback
        self.history = History()
        self._params = [p for p in model.parameters() if p.requires_grad]

    # ---- loss assembly -------------------------------------------------
    def _evaluate(self) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        terms = {k: fn() for k, fn in self.loss_terms.items()}
        total = sum(self.weights[k] * v for k, v in terms.items())
        return total, terms

    def _balance(self) -> None:
        terms = {k: fn() for k, fn in self.loss_terms.items()}
        grads = {}
        for k, v in terms.items():
            g = torch.autograd.grad(v, self._params, retain_graph=True, allow_unused=True)
            grads[k] = torch.cat([gi.abs().flatten() for gi in g if gi is not None])
        g_res_max = grads[self.residual_key].max()
        a = self.cfg.balance_alpha
        for k, g in grads.items():
            if k == self.residual_key:
                continue
            lam_hat = (g_res_max / (g.mean() + 1e-12)).item()
            self.weights[k] = (1 - a) * self.weights[k] + a * lam_hat

    def _log(self, it: int, stage: str, total, terms) -> None:
        self.history.log(
            it, stage, float(total.detach()), {k: float(v.detach()) for k, v in terms.items()}, dict(self.weights)
        )

    # ---- stages --------------------------------------------------------
    def train(self) -> History:
        t0 = time.time()
        cfg = self.cfg
        if cfg.adam_iters > 0:
            opt = torch.optim.Adam(self._params, lr=cfg.lr)
            sched = torch.optim.lr_scheduler.StepLR(opt, cfg.lr_decay_every, cfg.lr_decay_gamma)
            for it in range(cfg.adam_iters + 1):
                if cfg.resample_every and self.resample and it and it % cfg.resample_every == 0:
                    self.resample()
                if cfg.balance and it % cfg.balance_every == 0:
                    self._balance()
                opt.zero_grad(set_to_none=True)
                total, terms = self._evaluate()
                total.backward()
                opt.step()
                sched.step()
                if it % cfg.log_every == 0:
                    self._log(it, "adam", total, terms)
                    self._print(it, "adam", total, terms)
                    if self.callback:
                        self.callback(it, "adam")

        if cfg.lbfgs_iters > 0:
            opt = torch.optim.LBFGS(
                self._params,
                lr=1.0,
                max_iter=cfg.lbfgs_iters,
                max_eval=int(cfg.lbfgs_iters * 1.25),
                history_size=50,
                tolerance_grad=1e-9,
                tolerance_change=1e-12,
                line_search_fn="strong_wolfe",
            )
            state = {"n": 0}
            base = cfg.adam_iters

            def closure():
                opt.zero_grad(set_to_none=True)
                total, terms = self._evaluate()
                total.backward()
                n = state["n"]
                if n % cfg.log_every == 0:
                    self._log(base + n, "lbfgs", total, terms)
                    self._print(base + n, "lbfgs", total, terms)
                state["n"] = n + 1
                return total

            opt.step(closure)
            total, terms = self._evaluate()
            self._log(base + state["n"], "lbfgs", total, terms)
            self._print(base + state["n"], "lbfgs-final", total, terms)

        self.history.seconds = time.time() - t0
        return self.history

    @staticmethod
    def _print(it, stage, total, terms):
        parts = " ".join(f"{k}={float(v.detach()):.3e}" for k, v in terms.items())
        print(f"[{stage:>11} {it:>7}] total={float(total.detach()):.3e} {parts}", flush=True)
