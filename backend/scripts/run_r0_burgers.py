"""R0: reproduce the Raissi et al. (2019) Burgers forward result.

Usage:  python scripts/run_r0_burgers.py [--config configs/r0_burgers.yaml]
"""

from __future__ import annotations

import argparse
import urllib.request
from pathlib import Path

import numpy as np
import scipy.io
import torch

from aquifer_pinn.config import BACKEND_DIR, RAW_DIR, Run, load_yaml
from aquifer_pinn.evaluation.metrics import relative_l2
from aquifer_pinn.evaluation.results_store import upsert_benchmark
from aquifer_pinn.models.mlp import MLP
from aquifer_pinn.physics import burgers
from aquifer_pinn.training.samplers import latin_hypercube
from aquifer_pinn.training.trainer import TrainConfig, Trainer


def load_reference() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    path = RAW_DIR / "benchmarks" / "burgers_shock.mat"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"downloading reference solution -> {path}")
        urllib.request.urlretrieve(burgers.REFERENCE_URL, path)
    d = scipy.io.loadmat(path)
    return d["t"].ravel(), d["x"].ravel(), np.real(d["usol"])  # usol: (len(x), len(t))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(BACKEND_DIR / "configs" / "r0_burgers.yaml"))
    cfg = load_yaml(ap.parse_args().config)
    seed = cfg["seed"]
    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dt = torch.float64 if cfg.get("dtype", "float32") == "float64" else torch.float32
    print(f"device: {dev}, dtype: {dt}")

    t, x, usol = load_reference()
    run = Run(cfg["name"], cfg)

    # IC/BC training points, sampled from the boundary of the reference grid (as in the paper)
    T, X = np.meshgrid(t, x)  # (len(x), len(t))
    ic = np.stack([T[:, 0], X[:, 0]], 1), usol[:, 0]
    bc_lo = np.stack([T[0, :], X[0, :]], 1), usol[0, :]
    bc_hi = np.stack([T[-1, :], X[-1, :]], 1), usol[-1, :]
    tx_b = np.vstack([ic[0], bc_lo[0], bc_hi[0]])
    u_b = np.concatenate([ic[1], bc_lo[1], bc_hi[1]])
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(tx_b), cfg["data"]["n_boundary"], replace=False)
    tx_b = torch.tensor(tx_b[idx], dtype=dt, device=dev)
    u_b = torch.tensor(u_b[idx, None], dtype=dt, device=dev)

    tx_f = latin_hypercube(cfg["data"]["n_collocation"], burgers.LB, burgers.UB, seed=seed)
    tx_f = np.vstack([tx_f, tx_b.cpu().numpy()])
    tx_f = torch.tensor(tx_f, dtype=dt, device=dev, requires_grad=True)

    m = cfg["model"]
    model = MLP(2, 1, m["width"], m["depth"], m["activation"], burgers.LB, burgers.UB, seed=seed).to(device=dev, dtype=dt)

    loss_terms = {
        "pde": lambda: burgers.residual(model, tx_f).pow(2).mean(),
        "bc": lambda: (model(tx_b) - u_b).pow(2).mean(),
    }
    trainer = Trainer(model, loss_terms, residual_key="pde", cfg=TrainConfig(**cfg["train"]))
    hist = trainer.train()

    # Evaluate on the full 256 x 100 reference grid
    tx_all = torch.tensor(np.stack([T.ravel(), X.ravel()], 1), dtype=dt, device=dev)
    with torch.no_grad():
        u_pred = model(tx_all).cpu().numpy().reshape(usol.shape)
    err = relative_l2(u_pred, usol)
    print(f"\nR0 relative L2 error = {err:.3e}  (paper: {cfg['benchmark']['reference_value']:.1e})")
    print(f"training time: {hist.seconds:.0f} s")

    b = cfg["benchmark"]
    run.save_json("losses.json", hist.to_dict() | {"run_id": run.run_id, "model": "pinn_burgers"})
    run.save_json("metrics.json", {"relative_l2": err, "seconds": hist.seconds, "device": str(dev), "dtype": str(dt)})
    torch.save(model.state_dict(), run.dir / "model.pt")
    np.save(run.dir / "u_pred.npy", u_pred)
    upsert_benchmark(
        {
            "id": b["id"],
            "name": b["name"],
            "metric": b["metric"],
            "reference_value": b["reference_value"],
            "our_value": err,
            "pass_criterion": f"<= {b['pass_threshold']:g}",
            "status": "pass" if err <= b["pass_threshold"] else "fail",
            "run_id": run.run_id,
        }
    )
    print(f"run saved to {Path(run.dir)}")


if __name__ == "__main__":
    main()
