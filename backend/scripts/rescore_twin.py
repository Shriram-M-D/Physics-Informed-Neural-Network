"""Re-score saved synthetic-twin runs with the current data/twin.score_recovery (no retraining).

Usage:  python scripts/rescore_twin.py
Rewrites the "twin" block of runs/*_twin_n*/metrics.json, then run scripts/summarize_twin.py.
"""

from __future__ import annotations

import json

import pandas as pd
import torch

from aquifer_pinn.config import RUNS_DIR
from aquifer_pinn.data import twin as TW
from aquifer_pinn.data.assemble import build, month_mid_days
from aquifer_pinn.models.aquifer import AquiferPINN


def main() -> None:
    dev = torch.device("cpu")
    cache = {}
    for d in sorted(RUNS_DIR.glob("*_twin_n*")):
        if not (d / "model.pt").exists() or not (d / "metrics.json").exists():
            continue
        cfg = json.loads((d / "config.json").read_text(encoding="utf-8"))["config"]
        key = json.dumps([cfg["period"], cfg["data"]])
        if key not in cache:
            cache[key] = build(period=tuple(cfg["period"]), device=dev, **cfg["data"])
        D = cache[key]
        ph, mc = cfg["physics"], cfg["model"]
        model = AquiferPINN(D.geo.tau, D.geo.t_c, mc["width"], mc["depth"], mc["fourier_sigma"], mc["n_fourier"],
                            tuple(ph["sy_range"]), ph["cr_max"], ph["cp_scale"], seed=cfg["seed"])
        model.load_state_dict(torch.load(d / "model.pt", map_location=dev))
        model.eval()
        if ph.get("pumping_profile", "learned") == "twin_truth":
            base = month_mid_days(pd.period_range("2013-01", "2019-12", freq="M").strftime("%Y-%m").tolist())
            def _true_profile(t, b, geo=D.geo, base=base):
                return torch.tensor(TW.relative_profile_true(t[:, 0].numpy() * geo.tau + geo.t_c, base),
                                    dtype=t.dtype)[:, None]

            model.relative_profile = _true_profile
        m = json.loads((d / "metrics.json").read_text(encoding="utf-8"))
        m["twin"] = TW.score_recovery(model, D, ph["cp_ref_mm_per_yr"], ph["cr_ref"])
        (d / "metrics.json").write_text(json.dumps(m, indent=2))
        i = m["twin"]["identifiable"]
        print(f"{d.name}: c_P/S_y corr {i['pumping_over_sy']['corr']:+.2f} relL2 {i['pumping_over_sy']['rel_l2']:.2f} | "
              f"c_R/S_y corr {i['recharge_over_sy']['corr']:+.2f} relL2 {i['recharge_over_sy']['rel_l2']:.2f} | "
              f"mascon pumping relL2 {i['pumping_mascon_mean_mm_yr']['rel_l2']:.2f} "
              f"bias {i['pumping_mascon_mean_mm_yr']['mean_bias_pct']:+.0f}%")


if __name__ == "__main__":
    main()
