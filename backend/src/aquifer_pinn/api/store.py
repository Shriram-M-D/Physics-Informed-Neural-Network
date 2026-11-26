"""Read-only access to processed data and results, shaped per docs/api/API_CONTRACT.md.

Everything here reads files written by the pipeline (data/processed, results/). Nothing is
trained or computed on request. Files are cached and reloaded when their mtime changes.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from aquifer_pinn.config import KARNATAKA, PROCESSED_DIR, RESULTS_DIR

CONTRACT_VERSION = "0.1.2"
REGION = KARNATAKA

WELLS_STATIONS = PROCESSED_DIR / "wells" / "stations.csv"
WELLS_MONTHLY = PROCESSED_DIR / "wells" / "wells_monthly.csv"
GRACE_GRID = PROCESSED_DIR / "grace" / f"grace_{REGION.id}.nc"
GRACE_SERIES = PROCESSED_DIR / "grace" / f"mascon_series_{REGION.id}.csv"
GWS_SERIES = PROCESSED_DIR / "gws" / f"mascon_gws_{REGION.id}.csv"
DEM_GRID = PROCESSED_DIR / "dem" / f"dem_{REGION.id}_005deg.nc"
BENCHMARKS = RESULTS_DIR / "benchmarks.json"
METRICS = RESULTS_DIR / "metrics.json"
PREDICTIONS = RESULTS_DIR / "predictions_wells.csv"

VARIABLES = [
    {"id": "head_anomaly", "label": "Hydraulic head anomaly", "units": "m", "palette": "diverging"},
    {"id": "gws_anomaly", "label": "Groundwater storage anomaly", "units": "mm", "palette": "diverging"},
    {"id": "pumping", "label": "Inferred pumping", "units": "mm/month", "palette": "sequential"},
    {"id": "specific_yield", "label": "Specific yield", "units": "-", "palette": "sequential"},
    {"id": "ggdi", "label": "GRACE groundwater drought index", "units": "-", "palette": "diverging"},
    {"id": "mass_balance_error", "label": "Local mass-balance error", "units": "-", "palette": "sequential"},
]


class NotAvailable(Exception):
    """Requested data has not been produced by the pipeline yet."""


def _mtime(p: Path) -> float:
    if not p.exists():
        raise NotAvailable(f"{p.relative_to(p.parents[2])} not produced yet")
    return p.stat().st_mtime


@lru_cache(maxsize=16)
def _csv(path: str, mtime: float) -> pd.DataFrame:
    return pd.read_csv(path)


def csv(p: Path) -> pd.DataFrame:
    return _csv(str(p), _mtime(p))


def _nan_to_none(v):
    if v is None:
        return None
    if isinstance(v, (float, np.floating)) and not np.isfinite(v):
        return None
    if isinstance(v, np.generic):
        return v.item()
    return v


# ---------------------------------------------------------------- benchmarks
def benchmarks() -> dict:
    if not BENCHMARKS.exists():
        return {"benchmarks": []}
    data = json.loads(BENCHMARKS.read_text(encoding="utf-8"))
    for b in data["benchmarks"]:
        b.setdefault("run_id", None)
    return data


# ---------------------------------------------------------------- wells
def wells_geojson() -> dict:
    st = csv(WELLS_STATIONS)
    feats = []
    for r in st.itertuples(index=False):
        props = {
            "well_id": r.station_id,
            "name": r.station_name,
            "aquifer_type": None,  # not in the CGWB export
            "n_obs": int(r.n_obs),
            "first_obs": r.first_obs,
            "last_obs": r.last_obs,
            "split": r.split,
            "district": _nan_to_none(getattr(r, "district", None)),
            "basin": _nan_to_none(getattr(r, "basin", None)),
            "ground_elev_m": _nan_to_none(getattr(r, "ground_elev_m", None)),
        }
        feats.append({"type": "Feature", "geometry": {"type": "Point", "coordinates": [r.lon, r.lat]},
                      "properties": props})
    return {"type": "FeatureCollection", "features": feats}


def well_timeseries(well_id: str, models: list[str], start: str | None, end: str | None) -> dict:
    mon = csv(WELLS_MONTHLY)
    d = mon[mon["station_id"] == well_id]
    if d.empty:
        raise KeyError(well_id)
    if start:
        d = d[d["month"] >= start]
    if end:
        d = d[d["month"] <= end]
    d = d.sort_values("month")
    predictions, per_model = [], {}
    if PREDICTIONS.exists():
        from aquifer_pinn.evaluation import metrics as M

        p = csv(PREDICTIONS)
        p = p[p["station_id"] == well_id]
        if models:
            p = p[p["model"].isin(models)]
        if start:
            p = p[p["month"] >= start]
        if end:
            p = p[p["month"] <= end]
        obs = d.set_index("month")["dh_m"]
        for (model, task), g in p.groupby(["model", "task"], sort=False):
            g = g.sort_values("month")
            predictions.append({
                "model": model, "run_id": None, "task": task,
                "series": [{"date": m, "value": round(float(v), 4), "uncertainty": None}
                           for m, v in zip(g["month"], g["value"])],
            })
            o = obs.reindex(g["month"]).to_numpy()
            if np.isfinite(o).sum() >= 3 and np.nanstd(o) > 0:
                per_model[model] = {"nse": M.nse(g["value"], o), "kge": M.kge(g["value"], o),
                                    "rmse": M.rmse(g["value"], o), "n": int(np.isfinite(o).sum())}
    return {
        "well_id": well_id,
        "units": "m",
        "quantity": "head_anomaly",
        "observed": [{"date": m, "value": round(float(v), 4)} for m, v in zip(d["month"], d["dh_m"])],
        "predictions": predictions,
        "metrics": per_model,
    }


def metrics(split: str = "test") -> dict:
    if not METRICS.exists():
        raise NotAvailable("results/metrics.json not produced yet (run scripts/run_baselines.py)")
    data = json.loads(METRICS.read_text(encoding="utf-8"))
    if data.get("split") != split:
        raise NotAvailable(f"no metrics for split={split!r}")
    return data


# ---------------------------------------------------------------- GRACE mascons
@lru_cache(maxsize=2)
def _mascon_polygons(mtime: float) -> dict[int, dict]:
    from shapely.geometry import box, mapping
    from shapely.ops import unary_union

    lab = xr.open_dataset(GRACE_GRID)["mascon"].load()
    lon2, lat2 = np.meshgrid(lab.lon.values, lab.lat.values)
    polys = {}
    for mid in np.unique(lab.values[lab.values >= 0]):
        sel = lab.values == mid
        cells = [box(x - 0.25, y - 0.25, x + 0.25, y + 0.25) for x, y in zip(lon2[sel], lat2[sel])]
        polys[int(mid)] = mapping(unary_union(cells))
    return polys


def mascons(month: str) -> dict:
    polys = _mascon_polygons(_mtime(GRACE_GRID))
    use_gws = GWS_SERIES.exists()
    s = csv(GWS_SERIES if use_gws else GRACE_SERIES)
    d = s[s["month"] == month]
    if d.empty:
        raise NotAvailable(f"no GRACE solution for {month} (missing month or outside 2002-04..)")
    # Two months of the JPL record hold two solutions; average them for this monthly view.
    agg = {"tws_mm": "mean", "sigma_mm": "mean", "date": "count"}
    if use_gws:
        agg["gws_mm"] = "mean"
    g = d.groupby("mascon_id").agg(agg)
    feats = []
    for mid, r in g.iterrows():
        feats.append({
            "type": "Feature",
            "geometry": polys[int(mid)],
            "properties": {
                "mascon_id": f"M{int(mid)}",
                "gws_obs": _nan_to_none(round(float(r["gws_mm"]), 2)) if use_gws else None,
                "gws_pred": None,  # filled once trained models exist (Phase 6)
                "sigma": _nan_to_none(round(float(r["sigma_mm"]), 2)),
                "tws_obs": _nan_to_none(round(float(r["tws_mm"]), 2)),
                "n_solutions": int(r["date"]),
            },
        })
    return {"type": "FeatureCollection", "date": month, "model": None, "units": "mm", "features": feats}


# ---------------------------------------------------------------- model grids
@lru_cache(maxsize=4)
def _grid_ds(path: str, mtime: float) -> xr.Dataset:
    return xr.open_dataset(path).load()


def grid(variable: str, month: str, model: str | None) -> dict:
    model = model or "pinn_inverse"
    p = RESULTS_DIR / "grids" / f"{model}.nc"
    ds = _grid_ds(str(p), _mtime(p))
    if variable not in ds:
        raise NotAvailable(f"{variable!r} not produced by model {model!r}")
    da = ds[variable]
    if "month" in da.dims:
        if month not in set(ds["month"].values.tolist()):
            raise NotAvailable(f"{model} has no {variable} for {month}")
        da = da.sel(month=month)
    da = da.sortby("lat", ascending=False)  # contract: rows north -> south
    res = float(ds.attrs["res_deg"])
    lon, lat = da.lon.values, da.lat.values
    vals = da.values.astype(float)
    finite = vals[np.isfinite(vals)]
    return {
        "variable": variable,
        "units": da.attrs.get("units", ""),
        "date": month,
        "model": model,
        "run_id": ds.attrs.get("run_id"),
        "bbox": [round(float(lon.min()) - res / 2, 4), round(float(lat.min()) - res / 2, 4),
                 round(float(lon.max()) + res / 2, 4), round(float(lat.max()) + res / 2, 4)],
        "dx": res, "dy": res, "nx": int(len(lon)), "ny": int(len(lat)),
        "values": [None if not np.isfinite(v) else round(float(v), 4) for v in vals.ravel()],
        "stats": {"min": float(finite.min()), "max": float(finite.max()), "mean": float(finite.mean())}
        if finite.size else {"min": None, "max": None, "mean": None},
    }


# ---------------------------------------------------------------- training runs
def runs() -> dict:
    from aquifer_pinn.config import RUNS_DIR

    out = []
    for d in sorted(p for p in RUNS_DIR.iterdir() if (p / "config.json").exists()):
        cfg = json.loads((d / "config.json").read_text(encoding="utf-8"))
        m = d / "metrics.json"
        out.append({
            "run_id": cfg["run_id"],
            "name": cfg["name"],
            "git": cfg.get("git"),
            "has_losses": (d / "losses.json").exists(),
            "metrics": json.loads(m.read_text(encoding="utf-8")) if m.exists() else None,
        })
    return {"runs": out}


def run_losses(run_id: str) -> dict:
    from aquifer_pinn.config import RUNS_DIR

    d = RUNS_DIR / run_id
    if d.resolve().parent != RUNS_DIR.resolve() or not (d / "losses.json").exists():
        raise KeyError(run_id)
    data = json.loads((d / "losses.json").read_text(encoding="utf-8"))
    cfg = json.loads((d / "config.json").read_text(encoding="utf-8"))
    data.setdefault("config", f"configs/{cfg['name']}.yaml")
    return data


# ---------------------------------------------------------------- meta
def meta() -> dict:
    def _range(p: Path, col: str = "month"):
        try:
            s = csv(p)[col]
            return {"start": str(s.min()), "end": str(s.max())}
        except NotAvailable:
            return None

    grid = None
    if DEM_GRID.exists():
        da = xr.open_dataset(DEM_GRID)["elevation"]
        grid = {"dx": 0.05, "dy": 0.05, "nx": int(da.sizes["lon"]), "ny": int(da.sizes["lat"])}
    wells_r, grace_r = _range(WELLS_MONTHLY), _range(GRACE_SERIES)
    spans = [r for r in (wells_r, grace_r) if r]
    return {
        "contract_version": CONTRACT_VERSION,
        "region": {"id": REGION.id, "name": REGION.name, "bbox": list(REGION.bbox), "crs": "EPSG:4326"},
        "time_range": {"start": min(r["start"] for r in spans), "end": max(r["end"] for r in spans)} if spans else None,
        "grid": grid,
        "variables": VARIABLES,
        "models": [],  # no hydrological model trained yet
        "forecast": {"latest_issue_date": None, "leads": [1, 2, 3]},
        "datasets": {"wells": wells_r, "grace": grace_r, "gws": _range(GWS_SERIES)},
    }
