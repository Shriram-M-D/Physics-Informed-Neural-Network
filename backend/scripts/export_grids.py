"""Export a trained regional PINN's fields on the 0.05° grid (masked to Karnataka) for /grid.

Usage:  python scripts/export_grids.py [--run RUN_ID]     (default: latest pinn_inverse run)
Writes results/grids/pinn_inverse.nc with
  head_anomaly   (time, lat, lon) m
  gws_anomaly    (time, lat, lon) mm   = 1000 · S_y · Δh
  pumping        (time, lat, lon) mm/month = c_P · g/ḡ · days · 1000
  specific_yield (lat, lon)       -
"""

from __future__ import annotations

import argparse
import json

import geopandas as gpd
import numpy as np
import pandas as pd
import torch
import xarray as xr
from shapely import contains_xy

from aquifer_pinn.config import RAW_DIR, RESULTS_DIR, RUNS_DIR
from aquifer_pinn.data.assemble import build, month_mid_days
from aquifer_pinn.models.aquifer import AquiferPINN

RES = 0.05


def latest_run(name: str = "pinn_inverse") -> str:
    runs = sorted(p.name for p in RUNS_DIR.iterdir() if p.name.endswith("_" + name) and (p / "model.pt").exists())
    if not runs:
        raise FileNotFoundError(f"no trained {name} run in {RUNS_DIR}")
    return runs[-1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=None)
    run_id = ap.parse_args().run or latest_run()
    cfg = json.loads((RUNS_DIR / run_id / "config.json").read_text())["config"]
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    D = build(period=tuple(cfg["period"]), device=dev, **cfg["data"])
    ph, mc = cfg["physics"], cfg["model"]
    model = AquiferPINN(D.geo.tau, D.geo.t_c, mc["width"], mc["depth"], mc["fourier_sigma"], mc["n_fourier"],
                        tuple(ph["sy_range"]), ph["cr_max"], ph["cp_scale"], seed=cfg["seed"]).to(dev)
    model.load_state_dict(torch.load(RUNS_DIR / run_id / "model.pt", map_location=dev))
    model.eval()

    poly = gpd.read_file(RAW_DIR / "boundaries" / "karnataka.geojson").geometry.iloc[0]
    w, s, e, n = poly.bounds
    w, s = np.floor(w / RES) * RES, np.floor(s / RES) * RES
    e, n = np.ceil(e / RES) * RES, np.ceil(n / RES) * RES
    lon = np.round(np.arange(w + RES / 2, e, RES), 4)
    lat = np.round(np.arange(s + RES / 2, n, RES), 4)
    LON, LAT = np.meshgrid(lon, lat)
    inside = contains_xy(poly, LON, LAT)
    plon, plat = LON[inside], LAT[inside]

    months = pd.period_range(cfg["period"][0], cfg["period"][1], freq="M").strftime("%Y-%m").tolist()
    days_in = pd.PeriodIndex(months, freq="M").days_in_month.to_numpy()
    xy = torch.tensor(D.geo.to_hat(plon, plat, np.zeros_like(plon))[:, :2], device=dev)
    tm = torch.tensor(D.geo.t_hat(month_mid_days(months)), device=dev)
    shape = (len(months), len(lat), len(lon))
    head, gws, pump = (np.full(shape, np.nan, np.float32) for _ in range(3))
    with torch.no_grad():
        sy = model.specific_yield(xy)
        cp = model.pumping_intensity(xy)
        rel = model.relative_profile(tm[:, None], D.baseline_t)[:, 0]
        for k in range(len(months)):
            xyt = torch.cat([xy, tm[k].repeat(len(xy))[:, None]], 1)
            dh = (model.u(xyt) * D.scales.s_h)[:, 0]
            head[k][inside] = dh.cpu().numpy()
            gws[k][inside] = (1000 * sy[:, 0] * dh).cpu().numpy()
            pump[k][inside] = (cp[:, 0] * rel[k] * days_in[k] * 1000).cpu().numpy()
    sy_grid = np.full(shape[1:], np.nan, np.float32)
    sy_grid[inside] = sy[:, 0].cpu().numpy()

    ds = xr.Dataset(
        {
            "head_anomaly": (("month", "lat", "lon"), head, {"units": "m"}),
            "gws_anomaly": (("month", "lat", "lon"), gws, {"units": "mm"}),
            "pumping": (("month", "lat", "lon"), pump, {"units": "mm/month"}),
            "specific_yield": (("lat", "lon"), sy_grid, {"units": "-"}),
        },
        coords={"month": months, "lat": lat, "lon": lon},
        attrs={"model": "pinn_inverse", "run_id": run_id, "res_deg": RES,
               "note": "anomalies relative to 2013-2019; masked to the Karnataka polygon"},
    )
    out = RESULTS_DIR / "grids" / "pinn_inverse.nc"
    out.parent.mkdir(parents=True, exist_ok=True)
    ds.to_netcdf(out)
    print(f"saved {out}: {len(months)} months, grid {len(lat)}x{len(lon)}, {inside.sum()} cells in Karnataka")


if __name__ == "__main__":
    main()
