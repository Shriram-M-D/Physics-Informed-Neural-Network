"""R4: recover T and S from Theis drawdown with an inverse PINN, at several noise levels.

Usage:  python scripts/run_r4_theis.py [--config configs/r4_theis.yaml]
Writes results/r4_theis.json and updates results/benchmarks.json (R4, noise-free result).
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import math

import numpy as np
import torch

from aquifer_pinn.config import BACKEND_DIR, RESULTS_DIR, Run, load_yaml
from aquifer_pinn.evaluation.results_store import upsert_benchmark
from aquifer_pinn.models.mlp import MLP
from aquifer_pinn.physics import theis
from aquifer_pinn.training.samplers import latin_hypercube
from aquifer_pinn.training.trainer import TrainConfig, Trainer


class TheisInverse(torch.nn.Module):
    def __init__(self, net: torch.nn.Module, T0: float, S0: float):
        super().__init__()
        self.net = net
        self.log_T = torch.nn.Parameter(torch.tensor(math.log(T0), dtype=torch.float64))
        self.log_D = torch.nn.Parameter(torch.tensor(math.log(T0 / S0), dtype=torch.float64))

    def forward(self, rt):
        return self.net(rt)


def run_one(cfg: dict, noise: float, seed: int) -> dict:
    tr, ob, dm = cfg["truth"], cfg["obs"], cfg["domain"]
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    dt = torch.float64
    t_obs = np.logspace(np.log10(ob["t_days"][0]), np.log10(ob["t_days"][1]), ob["n_times"])
    R, Tt = np.meshgrid(ob["radii_m"], t_obs)
    s_true = theis.drawdown(R, Tt, tr["Q"], tr["T"], tr["S"])
    s_obs = s_true * (1 + noise * rng.standard_normal(s_true.shape))
    s_scale = float(np.abs(s_obs).max())

    lb = [math.log(dm["r_well"]), math.log(ob["t_days"][0])]
    ub = [math.log(dm["r_outer"]), math.log(ob["t_days"][1])]
    net = MLP(2, 1, cfg["model"]["width"], cfg["model"]["depth"], cfg["model"]["activation"], lb, ub, seed=seed)
    model = TheisInverse(net, cfg["init"]["T"], cfg["init"]["S"]).to(dtype=dt)

    def s_fn(rt):  # network predicts drawdown / s_scale
        return model(rt) * s_scale

    def tt(a, grad=False):
        return torch.tensor(np.asarray(a), dtype=dt, requires_grad=grad)

    rt_obs = tt(np.stack([np.log(R.ravel()), np.log(Tt.ravel())], 1))
    y_obs = tt(s_obs.ravel()[:, None])
    rt_col = tt(latin_hypercube(dm["n_collocation"], lb, ub, seed=seed), grad=True)
    tw = np.log(np.logspace(np.log10(ob["t_days"][0]), np.log10(ob["t_days"][1]), 50))
    rt_well = tt(np.stack([np.full_like(tw, lb[0]), tw], 1), grad=True)
    rt_far = tt(np.stack([np.full_like(tw, ub[0]), tw], 1))

    terms = {
        "pde": lambda: (theis.residual(s_fn(rt_col), rt_col, model.log_D) / s_scale).pow(2).mean(),
        "data": lambda: ((s_fn(rt_obs) - y_obs) / s_scale).pow(2).mean(),
        "well": lambda: theis.well_flux_residual(s_fn(rt_well), rt_well, model.log_T, tr["Q"]).pow(2).mean(),
        "far": lambda: (s_fn(rt_far) / s_scale).pow(2).mean(),
    }
    trainer = Trainer(model, terms, residual_key="pde", cfg=TrainConfig(**cfg["train"]))
    with contextlib.redirect_stdout(io.StringIO()):
        hist = trainer.train()
    T_hat = float(torch.exp(model.log_T))
    S_hat = T_hat / float(torch.exp(model.log_D))
    return {"noise": noise, "seed": seed, "T": T_hat, "S": S_hat,
            "T_rel_err": abs(T_hat - tr["T"]) / tr["T"], "S_rel_err": abs(S_hat - tr["S"]) / tr["S"],
            "seconds": hist.seconds}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(BACKEND_DIR / "configs" / "r4_theis.yaml"))
    cfg = load_yaml(ap.parse_args().config)
    torch.set_num_threads(4)
    run = Run(cfg["name"], cfg)
    rows = []
    for noise in cfg["obs"]["noise_levels"]:
        r = run_one(cfg, noise, cfg["seed"])
        rows.append(r)
        print(f"noise {noise:4.0%}: T = {r['T']:8.3f} (err {r['T_rel_err']:.2%})  S = {r['S']:.3e} "
              f"(err {r['S_rel_err']:.2%})  [{r['seconds']:.0f}s]", flush=True)
    out = {"run_id": run.run_id, "truth": cfg["truth"], "init": cfg["init"], "rows": rows}
    run.save_json("metrics.json", out)
    (RESULTS_DIR / "r4_theis.json").write_text(json.dumps(out, indent=2))
    clean = rows[0]
    err = max(clean["T_rel_err"], clean["S_rel_err"])
    b = cfg["benchmark"]
    upsert_benchmark({"id": b["id"], "name": b["name"], "metric": b["metric"], "reference_value": 0.0,
                      "our_value": err, "pass_criterion": f"< {b['pass_threshold']:g} (noise-free)",
                      "status": "pass" if err < b["pass_threshold"] else "fail", "run_id": run.run_id})
    print(f"saved results/r4_theis.json; noise-free max parameter error {err:.2%}")


if __name__ == "__main__":
    main()
