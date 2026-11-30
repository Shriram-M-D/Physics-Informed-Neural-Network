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
            **({} if "identifiable" not in t else {
                "pumping_over_sy_rel_l2": t["identifiable"]["pumping_over_sy"]["rel_l2"],
                "pumping_over_sy_corr": t["identifiable"]["pumping_over_sy"]["corr"],
                "recharge_over_sy_rel_l2": t["identifiable"]["recharge_over_sy"]["rel_l2"],
                "recharge_over_sy_corr": t["identifiable"]["recharge_over_sy"]["corr"],
                "pumping_mascon_rel_l2": t["identifiable"]["pumping_mascon_mean_mm_yr"]["rel_l2"],
                "pumping_mascon_bias_pct": t["identifiable"]["pumping_mascon_mean_mm_yr"]["mean_bias_pct"],
            }),
        })
    out = {"description": "Synthetic twin (scripts/make_twin.py) recovery by the v3 PINN config; "
                          "test wells scored against noise-free truth", "rows": rows}
    (RESULTS_DIR / "twin_g1.json").write_text(json.dumps(out, indent=2))

    # identifiable quantities first (point ratios from wells, mascon-mean pumping from GRACE), then fit
    cols = [("variant", "variant", "{:30s}"), ("noise", "well_noise_m", "{:.1f}"),
            ("cP/Sy relL2", "pumping_over_sy_rel_l2", "{:.2f}"), ("cP/Sy corr", "pumping_over_sy_corr", "{:+.2f}"),
            ("cR/Sy relL2", "recharge_over_sy_rel_l2", "{:.2f}"), ("cR/Sy corr", "recharge_over_sy_corr", "{:+.2f}"),
            ("mascon P relL2", "pumping_mascon_rel_l2", "{:.2f}"), ("mascon P bias%", "pumping_mascon_bias_pct", "{:+.0f}"),
            ("g corr", "profile_corr", "{:+.2f}"), ("head NSE", "test_head_nse_pooled", "{:.2f}"),
            ("PDE loss", "pde_loss_final", "{:.3f}"), ("GRACE rmse/s", "grace_rmse_over_sigma", "{:.2f}")]
    print(" | ".join(c[0] for c in cols))
    for r in rows:
        print(" | ".join(f.format(r[k]) if k in r else "-" for _, k, f in cols))
    if rows:
        r = rows[0]
        print("reference: per-well integral regression with known timing, noise-free: cP/Sy relL2 0.02, "
              "cR/Sy relL2 0.01 (scripts/twin_integral_check.py)")


if __name__ == "__main__":
    main()
