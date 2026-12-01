"""
Synthetic well networks from a FITTED PDE model (Experiment 2 simulator).

  python src/training/make_synthetic.py --seed 0 --nets 20

For PINN seed s (a PDE-only R6 run trained on TRAIN wells only, early-stopped on VALIDATION wells; no test well enters its fit) the noiseless head
anomaly field h(x, y, t) is sampled at synthetic well locations and months, then local noise is added so that two wells at the same place correlate
about `corr` (0.33, the value measured on real colocated wells): sigma_n^2 = Var(signal) * (1 - corr) / corr.
Structure matched to the real training network: number of wells (1,034), and for each synthetic well the observed-month pattern of a randomly chosen
real training well (so only the 4 real read months and the real missing months occur). Locations are uniform inside the data domain (distance <= 0.5 deg
to a train well).
Output: backend/results/synthetic/synth_s<seed>.npz  with lat_n, lon_n, t_norm, dh_m, net_id, well_id (+ stats in the printout).
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np
import torch

PROJECT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT / "src"))
from data.loader import GroundwaterDataset                 # noqa: E402
from models.pirate_pinn import PirateGWPINN                 # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--nets", type=int, default=20)
    ap.add_argument("--corr", type=float, default=0.33)
    ap.add_argument("--pattern", default="r6_abl_pdeonly")
    ap.add_argument("--since", default="20261201-0150")
    a = ap.parse_args()

    ds = GroundwaterDataset(device="cpu")
    runs = [d for d in sorted(glob.glob(str(PROJECT / "backend" / "runs" / f"*_{a.pattern}_s*"))) if Path(d).name >= a.since]
    run = [r for r in runs if r.endswith(f"_s{a.seed}")][0]
    cfg = json.load(open(Path(run) / "config.json"))["config"]
    model = PirateGWPINN.from_dataset(ds, cfg["model"], seed=cfg["seed"])
    model.load_state_dict(torch.load(Path(run) / "best_model.pt", map_location="cpu"), strict=True)
    model.eval()
    rng = np.random.default_rng(1000 + a.seed)
    tw = ds.wells_train
    import pandas as pd
    tr = pd.DataFrame({"sid": tw["station_id"], "t": tw["t_norm"]})
    month_sets = [g["t"].values for _, g in tr.groupby("sid")]
    inside = ds.domain_mask_fn(0.5)
    N = len(month_sets)
    L = {k: [] for k in ("lat_n", "lon_n", "t_norm", "dh_m", "net_id", "well_id")}
    sig_all = []
    for net in range(a.nets):
        la = np.empty(0); lo = np.empty(0)
        while la.size < N:
            x = rng.uniform(ds.lat_min, ds.lat_max, 4 * N); y = rng.uniform(ds.lon_min, ds.lon_max, 4 * N)
            m = inside(x, y); la = np.concatenate([la, x[m]]); lo = np.concatenate([lo, y[m]])
        la, lo = la[:N], lo[:N]
        pick = rng.integers(0, len(month_sets), N)
        rows_la, rows_lo, rows_t, wid = [], [], [], []
        for i in range(N):
            ts = month_sets[pick[i]]
            rows_la.append(np.full(len(ts), la[i])); rows_lo.append(np.full(len(ts), lo[i])); rows_t.append(ts); wid.append(np.full(len(ts), i))
        la_r = np.concatenate(rows_la); lo_r = np.concatenate(rows_lo); t_r = np.concatenate(rows_t); w_r = np.concatenate(wid)
        lan = (la_r - ds.lat_min) / (ds.lat_max - ds.lat_min); lon = (lo_r - ds.lon_min) / (ds.lon_max - ds.lon_min)
        with torch.no_grad():
            sig = model.denorm(model(torch.tensor(lan, dtype=torch.float32), torch.tensor(lon, dtype=torch.float32),
                                     torch.tensor(t_r, dtype=torch.float32))).numpy()
        sig_all.append(sig)
        vs = float(sig.var()); sn = np.sqrt(vs * (1 - a.corr) / a.corr)
        dh = sig + rng.normal(0.0, sn, size=sig.shape)
        for k, v in (("lat_n", lan), ("lon_n", lon), ("t_norm", t_r), ("dh_m", dh), ("net_id", np.full(len(sig), net)), ("well_id", w_r)):
            L[k].append(v.astype(np.float32))
    out = {k: np.concatenate(v) for k, v in L.items()}
    outdir = PROJECT / "backend" / "results" / "synthetic"; outdir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(outdir / f"synth_s{a.seed}.npz", **out)
    vs = float(np.concatenate(sig_all).var())
    print(f"seed {a.seed}: rows {len(out['dh_m'])}, signal var {vs:.3f}, noise sd {np.sqrt(vs*(1-a.corr)/a.corr):.3f}, total var {out['dh_m'].var():.3f} "
          f"(real train dh var {np.var(tw['dh_m']):.3f})")


if __name__ == "__main__":
    main()
