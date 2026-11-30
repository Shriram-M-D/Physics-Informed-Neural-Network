"""Collect the synthetic-twin runs (latest per noise level) into results/twin_g1.json and print a table.

Usage:  python scripts/summarize_twin.py
"""

from __future__ import annotations

import json

from aquifer_pinn.config import RESULTS_DIR, RUNS_DIR


def main() -> None:
    latest = {}
    for d in sorted(RUNS_DIR.glob("*_twin_n*")):
        m = d / "metrics.json"
        if m.exists():
            variant, noise = d.name.split("_", 1)[1].rsplit("_twin_n", 1)  # strip the timestamp
            latest[(variant, noise)] = (d.name, json.loads(m.read_text(encoding="utf-8")))
    rows = []
    for (variant, noise), (run_id, r) in sorted(latest.items(), key=lambda kv: (kv[0][0], float(kv[0][1]))):
        t = r["twin"]
        rows.append({
            "variant": variant, "well_noise_m": float(noise), "run_id": run_id,
            "pumping_rel_l2": t["pumping_intensity_mm_yr"]["rel_l2"],
            "pumping_corr": t["pumping_intensity_mm_yr"]["corr"],
            "pumping_mean_bias_pct": t["pumping_intensity_mm_yr"]["mean_bias_pct"],
            "pumping_rel_l2_prior": t["pumping_intensity_mm_yr"]["rel_l2_prior"],
            "pumping_rel_l2_mean_only": t["pumping_intensity_mm_yr"]["rel_l2_mean_only"],
            "pumping_xt_rel_l2": t["pumping_xt"]["rel_l2"],
            "profile_corr": t["pumping_profile"]["corr"],
            "profile_jjas_pred": t["pumping_profile"]["jjas_mean_pred"],
            "profile_jjas_true": t["pumping_profile"]["jjas_mean_true"],
            "sy_rel_l2": t["specific_yield"]["rel_l2"], "sy_corr": t["specific_yield"]["corr"],
            "sy_rel_l2_mean_only": t["specific_yield"]["rel_l2_mean_only"],
            "cr_rel_l2": t["recharge_coef"]["rel_l2"], "cr_corr": t["recharge_coef"]["corr"],
            "cr_mean_bias_pct": t["recharge_coef"]["mean_bias_pct"],
            "test_head_nse_pooled": r["test"]["nse_pooled"],
            "pde_loss_final": json.loads((RUNS_DIR / run_id / "losses.json").read_text(encoding="utf-8"))
            ["losses"]["pde"][-1],
            "grace_rmse_over_sigma": r["grace"]["rmse_over_sigma"],
        })
    out = {"description": "Synthetic twin (scripts/make_twin.py) recovery by the v3 PINN config; "
                          "test wells scored against noise-free truth", "rows": rows}
    (RESULTS_DIR / "twin_g1.json").write_text(json.dumps(out, indent=2))

    cols = [("variant", "variant", "{:22s}"), ("noise m", "well_noise_m", "{:.1f}"), ("P relL2", "pumping_rel_l2", "{:.2f}"),
            ("P corr", "pumping_corr", "{:+.2f}"), ("P bias%", "pumping_mean_bias_pct", "{:+.0f}"),
            ("P(x,t) relL2", "pumping_xt_rel_l2", "{:.2f}"), ("g corr", "profile_corr", "{:+.2f}"),
            ("Sy relL2", "sy_rel_l2", "{:.2f}"), ("Sy corr", "sy_corr", "{:+.2f}"),
            ("cR relL2", "cr_rel_l2", "{:.2f}"), ("cR corr", "cr_corr", "{:+.2f}"),
            ("head NSE", "test_head_nse_pooled", "{:.2f}"), ("PDE loss", "pde_loss_final", "{:.3f}"), ("GRACE rmse/s", "grace_rmse_over_sigma", "{:.2f}")]
    print(" | ".join(c[0] for c in cols))
    for r in rows:
        print(" | ".join(f.format(r[k]) for _, k, f in cols))
    if rows:
        r = rows[0]
        print(f"baselines: pumping relL2 prior-only {r['pumping_rel_l2_prior']:.2f}, true-mean-only "
              f"{r['pumping_rel_l2_mean_only']:.2f}; S_y true-mean-only {r['sy_rel_l2_mean_only']:.2f}")


if __name__ == "__main__":
    main()
