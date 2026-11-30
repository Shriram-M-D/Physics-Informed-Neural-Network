"""Build the synthetic twin (Phase 6.4): run the truth model, sample synthetic wells + GRACE, save them.

Usage:  python scripts/make_twin.py [--config configs/pinn_inverse_v3.yaml]
Writes  data/processed/twin/twin_truth.npz  (noise-free; noise is added at training time, per noise level)
"""

from __future__ import annotations

import argparse
import time

import numpy as np

from aquifer_pinn.config import BACKEND_DIR, PROCESSED_DIR, load_yaml
from aquifer_pinn.data import twin as TW
from aquifer_pinn.data.assemble import build


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(BACKEND_DIR / "configs" / "pinn_inverse_v3.yaml"))
    cfg = load_yaml(ap.parse_args().config)
    D = build(period=tuple(cfg["period"]), device="cpu", **cfg["data"])
    t0 = time.time()
    sim = TW.simulate(D, T=cfg["physics"]["transmissivity"])
    print(f"simulated {len(sim['days'])} days on {sim['land'].sum()} land cells in {time.time() - t0:.1f}s")

    # sanity: lateral flow is negligible at 0.1° (diffusion length ~3 km), so each cell's storage change
    # must equal its integrated net source / S_y
    LON, LAT = np.meshgrid(sim["lon"], sim["lat"])
    lm = sim["land"]
    fr = D.forcing_fr.numpy()
    import pandas as pd
    f0 = pd.Period(D.forcing_months[0], freq="M")
    k = np.array([(pd.Period(d, freq="M") - f0).n
                  for d in TW.EPOCH + pd.to_timedelta(sim["days"], unit="D")])
    N = (TW.cr_true(LON, LAT)[None] * fr[k] - TW.cp_true(LON, LAT)[None] * (sim["rel"][:, None, None] - 1))
    expect = np.cumsum(N[:-1], 0)[-1] / TW.sy_true(LON, LAT)
    got = sim["h"][-1] - sim["h"][0]
    rel = np.abs(got[lm] - expect[lm]).max() / np.abs(expect[lm]).max()
    print(f"local storage balance: max|dh - intN/Sy| / max|intN/Sy| = {rel:.2e}")
    assert rel < 0.05, "forward solver water balance off"

    obs = TW.synthetic_observations(D, sim)
    for split, v in obs["wells"].items():
        real = D.well_frames[split].dh_m.to_numpy()
        print(f"wells {split:5s}: n={len(v)} truth std {np.nanstd(v):.2f} m (real data {real.std():.2f} m), "
              f"NaN {np.isnan(v).sum()}")
    g, real_g = obs["grace"], D.grace_obs.numpy()
    print(f"GRACE: {g.shape} truth std {np.nanstd(g):.1f} mm (real {np.nanstd(real_g):.1f} mm), "
          f"real sigma median {np.nanmedian(D.grace_sigma.numpy()):.1f} mm")

    out = PROCESSED_DIR / "twin" / "twin_truth.npz"
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, grace=g, **{f"wells_{k}": v for k, v in obs["wells"].items()})
    print(f"saved {out}")


if __name__ == "__main__":
    main()
