"""GGDI (R6) + damped-persistence drought forecast from GRACE ΔGWS, for /grid, /forecast, /drought/alerts.

Usage:  python scripts/export_drought.py [--train-end 2019-12]

Uses only observations (GRACE ΔGWS with ERA5-Land soil moisture removed), so it does not depend on a
trained PINN. Coastal / sliver mascons are excluded with the same rule as the PINN data assembly.

Writes
  results/grace_ggdi.csv          mascon_id, month, gws_mm, ggdi, ...       (model id "grace_obs")
  results/forecast_grace.csv      per issue month × lead × mascon: mean, 90% interval, P(GGDI < −1)
  results/mascon_regions.json     mascon id -> display name (districts of the wells inside it)
  results/forecast_eval.json      hindcast scores on issue months after --train-end
  results/metrics.json            adds a "damped_persistence" / "forecast_ggdi" row
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
import xarray as xr
from scipy.stats import norm

from aquifer_pinn.config import PROCESSED_DIR, RESULTS_DIR, KARNATAKA, Run
from aquifer_pinn.data.grid import karnataka_grid
from aquifer_pinn.data.gws import cell_to_mascon
from aquifer_pinn.evaluation import ggdi as G
from aquifer_pinn.evaluation.results_store import upsert_benchmark

MODEL_ID = "damped_persistence"
THRESHOLD = -1.0
LEADS = (1, 2, 3)
MIN_CELLS, MIN_TWS_STD = 12, 50.0   # same rule as configs/pinn_inverse*.yaml -> data/assemble.py


def inland_mascons(gws: pd.DataFrame, labels: xr.DataArray) -> list[int]:
    grid = karnataka_grid()
    LON, LAT = grid.mesh
    in_state = set(np.unique(cell_to_mascon(LAT[grid.inside], LON[grid.inside], labels)).tolist())
    counts = pd.Series(labels.values.ravel()).value_counts()
    tws_std = gws.groupby("mascon_id")["tws_mm"].std()
    return sorted(int(m) for m, c in counts.items()
                  if m >= 0 and c >= MIN_CELLS and m in in_state and tws_std.get(m, 0.0) >= MIN_TWS_STD)


def region_names(labels: xr.DataArray, ids: list[int]) -> dict[str, str]:
    st = pd.read_csv(PROCESSED_DIR / "wells" / "stations.csv")
    st["mascon_id"] = cell_to_mascon(st.lat.values, st.lon.values, labels)
    out = {}
    for m in ids:
        top = st[st.mascon_id == m]["district"].dropna().value_counts().index[:3].tolist()
        out[f"M{m}"] = f"Mascon M{m}" + (f" ({', '.join(top)})" if top else "")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-end", default="2019-12")
    a = ap.parse_args()

    raw = pd.read_csv(PROCESSED_DIR / "gws" / f"mascon_gws_{KARNATAKA.id}.csv")
    labels = xr.open_dataset(PROCESSED_DIR / "grace" / f"grace_{KARNATAKA.id}.nc")["mascon"].load()
    keep = inland_mascons(raw, labels)
    monthly = (raw[raw.mascon_id.isin(keep)].groupby(["mascon_id", "month"], as_index=False)
               .agg(gws_mm=("gws_mm", "mean"), tws_mm=("tws_mm", "mean")))
    g = G.ggdi(monthly)
    run = Run("ggdi_forecast", {"name": "ggdi_forecast", "train_end": a.train_end, "mascons": keep,
                                "threshold": THRESHOLD, "leads": list(LEADS)})

    # fit per lead on issue months <= train_end, score on later issue months
    params, scores = {}, {}
    for L in LEADS:
        p = G.lead_pairs(g, L)
        tr, te = p[p.month <= a.train_end], p[p.month > a.train_end]
        rho, sd = G.fit_damped(tr)
        params[L] = (rho, sd)
        scores[str(L)] = {"rho": rho, "sigma": sd, "n_train": int(len(tr)), **G.evaluate(te, rho, sd)}
        print(f"lead {L}: rho={rho:.3f} sigma={sd:.3f} | test " +
              " ".join(f"{k}={v:.3f}" for k, v in scores[str(L)].items() if isinstance(v, float)), flush=True)

    # forecasts for every issue month with data
    stats = g.groupby("mascon_id")[["dev_mean", "dev_std"]].first()
    clim = g.assign(cal=g.month.str[5:7]).groupby(["mascon_id", "cal"])["clim_mm"].first()
    rows = []
    for L in LEADS:
        rho, sd = params[L]
        f = g[["mascon_id", "month", "ggdi"]].rename(columns={"month": "issue_date"})
        f["lead"], f["valid_date"] = L, G._shift_month(f["issue_date"], L)
        f["ggdi_mean"], f["ggdi_sd"] = rho * f["ggdi"], sd
        s = stats.loc[f.mascon_id]
        c = clim.loc[list(zip(f.mascon_id, f.valid_date.str[5:7]))].to_numpy()
        to_mm = lambda z: c + s.dev_mean.to_numpy() + s.dev_std.to_numpy() * z  # noqa: E731
        f["gws_mean"] = to_mm(f.ggdi_mean)
        f["gws_lower"], f["gws_upper"] = to_mm(f.ggdi_mean - G.Z90 * sd), to_mm(f.ggdi_mean + G.Z90 * sd)
        f["p_exceed"] = norm.cdf((THRESHOLD - f.ggdi_mean) / sd)
        rows.append(f.drop(columns="ggdi"))
    fc = pd.concat(rows, ignore_index=True)

    RESULTS_DIR.mkdir(exist_ok=True)
    g.to_csv(RESULTS_DIR / "grace_ggdi.csv", index=False)
    fc.round(4).to_csv(RESULTS_DIR / "forecast_grace.csv", index=False)
    (RESULTS_DIR / "mascon_regions.json").write_text(json.dumps(region_names(labels, keep), indent=2))
    ev = {"model": MODEL_ID, "run_id": run.run_id, "train_end": a.train_end, "threshold": THRESHOLD,
          "mascons": keep, "by_lead": scores,
          "note": "GGDI from GRACE dGWS (soil moisture removed, surface water not removed); "
                  "scores on issue months after train_end"}
    (RESULTS_DIR / "forecast_eval.json").write_text(json.dumps(ev, indent=2))
    run.save_json("metrics.json", ev)

    # R6: the 2016-2019 Karnataka drought (state drought declarations every year) must stand out
    drought = g[(g.month >= "2016-01") & (g.month <= "2019-12")]
    our = float(drought.ggdi.mean())
    upsert_benchmark({"id": "R6", "name": "GGDI drought index (Thomas et al. 2017)",
                      "metric": "mean_ggdi_2016_2019_drought", "reference_value": None, "our_value": our,
                      "pass_criterion": "<= -0.5 (2016-19 drought stands out; no SW correction)",
                      "status": "pass" if our <= -0.5 else "fail", "run_id": run.run_id})
    print(f"R6: mean GGDI 2016-2019 = {our:.2f}")

    mp = RESULTS_DIR / "metrics.json"
    m = json.loads(mp.read_text()) if mp.exists() else {"split": "test", "metrics": []}
    m["metrics"] = [r for r in m["metrics"] if r["model"] != MODEL_ID] + [{
        "model": MODEL_ID, "task": "forecast_ggdi", "run_id": run.run_id,
        "nse": None, "kge": None, "rmse_head_m": None, "rmse_gws_mm": None, "rmse_over_sigma": None,
        "skill_vs_persistence": {k: round(v["skill_vs_persistence"], 4) for k, v in scores.items()},
        "e_loc": None, "e_glob": None, "violation_rate": None,
        "crps": round(scores["1"]["crps"], 4), "coverage_90": round(scores["1"]["coverage_90"], 4),
        "n_points": scores["1"]["n"],
    }]
    mp.write_text(json.dumps(m, indent=2, default=float))
    print(f"saved {len(g)} GGDI rows, {len(fc)} forecast rows over {len(keep)} mascons {keep}; run {run.run_id}")


if __name__ == "__main__":
    main()
