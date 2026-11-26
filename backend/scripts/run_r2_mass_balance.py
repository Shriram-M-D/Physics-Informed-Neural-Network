"""R2 / G2: PINN mass-balance errors for 1D steady groundwater flow (Mamud et al. 2024) and
conservative variants.

Usage:  python scripts/run_r2_mass_balance.py [--config configs/r2_mass_balance.yaml] [--quick]
Writes results/r2_mass_balance.json and updates results/benchmarks.json (R2).
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch

from aquifer_pinn.config import BACKEND_DIR, RESULTS_DIR, Run, load_yaml
from aquifer_pinn.evaluation.mass_balance import mass_balance_report
from aquifer_pinn.evaluation.metrics import nse
from aquifer_pinn.evaluation.results_store import upsert_benchmark
from aquifer_pinn.models.mlp import MLP
from aquifer_pinn.physics import darcy1d as D
from aquifer_pinn.training.trainer import TrainConfig, Trainer


class DivFreeModel(torch.nn.Module):
    """Head network + a divergence-free (mass-carrying) flux. In 2D the flux would be the curl of
    a stream-function network; in 1D a divergence-free flux is a single learned constant q0."""

    def __init__(self, net: torch.nn.Module, q_init: float):
        super().__init__()
        self.net = net
        self.q0 = torch.nn.Parameter(torch.tensor(q_init))

    def forward(self, x):
        return self.net(x)


def run_one(case: D.Case, variant: dict, model_cfg: dict, n_cells: int, seed: int) -> dict:
    dt = torch.float64 if variant["dtype"] == "float64" else torch.float32
    torch.manual_seed(seed)
    net = MLP(1, 1, model_cfg["width"], model_cfg["depth"], model_cfg["activation"], [0.0], [1.0], seed=seed).to(dtype=dt)
    model = net
    if variant["residual"] == "div_free":
        # q0 starts at 0: no prior knowledge of the solution
        model = DivFreeModel(net, q_init=0.0).to(dtype=dt)

    def h_fn(x):
        n = net(x)
        return D.hard_bc(x, n) if variant["hard_bc"] else n

    xc_np, xf_np = D.cell_grid(n_cells)
    xc = torch.tensor(xc_np[:, None], dtype=dt, requires_grad=True)
    xf = torch.tensor(xf_np[:, None], dtype=dt, requires_grad=True)
    xb = torch.tensor([[0.0], [1.0]], dtype=dt)
    hb = torch.tensor([[D.H0], [D.H1]], dtype=dt)

    terms = {}
    if variant["residual"] == "strong":
        terms["pde"] = lambda: D.strong_residual(case, h_fn, xc).pow(2).mean()
    elif variant["residual"] == "fv":  # control-volume residual, scaled by 1/dx to match the strong form
        terms["pde"] = lambda: (D.fv_residual(case, h_fn, xf) * n_cells).pow(2).mean()
    elif variant["residual"] == "div_free":  # conservation exact; Darcy's law q0 = -K h' is the soft residual
        x_all = torch.cat([xc, xf])
        terms["pde"] = lambda: (model.q0 - D.flux(case, h_fn, x_all)).pow(2).mean() * 100.0
    else:
        raise ValueError(variant["residual"])
    if not variant["hard_bc"]:
        terms["bc"] = lambda: (net(xb) - hb).pow(2).mean()

    tr = Trainer(model, terms, residual_key="pde", cfg=TrainConfig(**variant["train"]))
    import contextlib, io
    with contextlib.redirect_stdout(io.StringIO()):
        hist = tr.train()

    # Evaluate exactly as the paper: head at cell centres, Darcy flux -K dh/dx at the faces
    h_pred = h_fn(xc).detach().numpy().ravel()
    q_pred = D.flux(case, h_fn, xf).detach().numpy().ravel()
    h_true = case.h_exact(xc_np)
    out = {
        "head_mse": float(np.mean((h_pred - h_true) ** 2)),
        "head_nse": nse(h_pred, h_true),
        "flux_rel_err": float(np.max(np.abs(q_pred - case.q_exact)) / abs(case.q_exact)),
        # mass balance of the Darcy flux -K dh/dx (identical evaluation for every variant)
        **mass_balance_report(q_pred),
        "final_loss": hist.total[-1],
        "seconds": hist.seconds,
    }
    if variant["residual"] == "div_free":
        q0 = float(model.q0.detach())
        cons = mass_balance_report(np.full(n_cells + 1, q0))
        out |= {
            "q0": q0,
            "conserved_flux_rel_err": abs(q0 - case.q_exact) / abs(case.q_exact),
            "conserved_gmbe": cons["gmbe"],  # zero by construction
            "darcy_consistency": float(np.max(np.abs(q_pred - q0)) / abs(q0)),
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(BACKEND_DIR / "configs" / "r2_mass_balance.yaml"))
    ap.add_argument("--quick", action="store_true", help="1 seed, 10x fewer iterations (smoke test)")
    a = ap.parse_args()
    cfg = load_yaml(a.config)
    if a.quick:
        cfg["seeds"] = cfg["seeds"][:1]
        for v in cfg["variants"].values():
            v["train"]["adam_iters"] //= 10
            v["train"]["lbfgs_iters"] //= 10
    torch.set_num_threads(4)
    run = Run(cfg["name"] + ("_quick" if a.quick else ""), cfg)
    n = cfg["n_cells"]

    rows = []
    for case_name in cfg["cases"]:
        case = D.CASES[case_name]
        h_fv, q_fv = D.solve_fv(case, n)
        xc, _ = D.cell_grid(n)
        rows.append({"case": case_name, "method": "fv", "seed": None,
                     "head_mse": float(np.mean((h_fv - case.h_exact(xc)) ** 2)),
                     "head_nse": nse(h_fv, case.h_exact(xc)),
                     "flux_rel_err": float(np.max(np.abs(q_fv - case.q_exact)) / case.q_exact),
                     **mass_balance_report(q_fv)})
        for vname, v in cfg["variants"].items():
            for seed in cfg["seeds"]:
                t0 = time.time()
                r = run_one(case, v, cfg["model"], n, seed)
                rows.append({"case": case_name, "method": vname, "seed": seed, **r})
                print(f"{case_name:>13} {vname:>19} seed={seed}  mse={r['head_mse']:.2e}  "
                      f"maxLMBE={r['max_lmbe']:.2e}  GMBE={r['gmbe']:.2e}  ({time.time()-t0:.0f}s)", flush=True)

    # median over seeds
    summary = []
    for case_name in cfg["cases"]:
        for method in ["fv", *cfg["variants"]]:
            sel = [r for r in rows if r["case"] == case_name and r["method"] == method]
            keys = ["head_mse", "head_nse", "flux_rel_err", "mean_flux", "max_lmbe", "mean_lmbe", "gmbe", "gmbe_relative"]
            summary.append({"case": case_name, "method": method, "n_seeds": len(sel),
                            **{k: float(np.median([r[k] for r in sel])) for k in keys},
                            "gmbe_min": float(min(r["gmbe"] for r in sel)), "gmbe_max": float(max(r["gmbe"] for r in sel)),
                            **{k: float(np.median([r[k] for r in sel])) for k in ("conserved_gmbe", "darcy_consistency", "conserved_flux_rel_err") if k in sel[0]}})

    result = {"run_id": run.run_id, "config": cfg, "rows": rows, "summary": summary}
    run.save_json("metrics.json", result)
    out = RESULTS_DIR / ("r2_mass_balance_quick.json" if a.quick else "r2_mass_balance.json")
    out.write_text(json.dumps(result, indent=2))

    print("\nmedian over seeds")
    print(f"{'case':>13} {'method':>19} {'head MSE':>10} {'max LMBE':>10} {'mean LMBE':>10} {'GMBE':>10} {'GMBE/|q|':>10}")
    for s in summary:
        print(f"{s['case']:>13} {s['method']:>19} {s['head_mse']:10.2e} {s['max_lmbe']:10.2e} "
              f"{s['mean_lmbe']:10.2e} {s['gmbe']:10.2e} {s['gmbe_relative']:10.2e}")
    for s in summary:
        if "conserved_gmbe" in s:
            print(f"{s['case']:>13} div_free conserved flux: GMBE={s['conserved_gmbe']:.1e}, "
                  f"flux error={s['conserved_flux_rel_err']:.1e}, Darcy consistency={s['darcy_consistency']:.1e}")
    p = cfg["paper_table7_heterogeneous"]
    print(f"\npaper (heterogeneous): FV GMBE {p['fv']['gmbe']:.2e}, PINN GMBE {p['pinn']['gmbe']:.2e}")

    if not a.quick:
        het = {s["method"]: s for s in summary if s["case"] == "heterogeneous"}
        van, fv = het["vanilla"]["gmbe"], het["fv"]["gmbe"]
        reproduced = van > 100 * max(fv, 1e-12)
        upsert_benchmark({
            "id": cfg["benchmark"]["id"], "name": cfg["benchmark"]["name"], "metric": cfg["benchmark"]["metric"],
            "reference_value": cfg["benchmark"]["reference_value"], "our_value": van,
            "pass_criterion": "reproduce gap (vanilla PINN GMBE >= 100x FV), then reduce",
            "status": "pass" if reproduced else "fail", "run_id": run.run_id,
        })
    print(f"saved {out}")


if __name__ == "__main__":
    main()
