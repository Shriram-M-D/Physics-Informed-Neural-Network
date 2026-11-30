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

CONTRACT_VERSION = "0.1.3"
REGION = KARNATAKA

WELLS_STATIONS = PROCESSED_DIR / "wells" / "stations.csv"
WELLS_MONTHLY = PROCESSED_DIR / "wells" / "wells_monthly.csv"
GRACE_GRID = PROCESSED_DIR / "grace" / f"grace_{REGION.id}.nc"
GRACE_SERIES = PROCESSED_DIR / "grace" / f"mascon_series_{REGION.id}.csv"
GWS_SERIES = PROCESSED_DIR / "gws" / f"mascon_gws_{REGION.id}.csv"
BENCHMARKS = RESULTS_DIR / "benchmarks.json"
METRICS = RESULTS_DIR / "metrics.json"
PREDICTIONS = RESULTS_DIR / "predictions_wells.csv"
GGDI = RESULTS_DIR / "grace_ggdi.csv"
FORECAST = RESULTS_DIR / "forecast_grace.csv"
FORECAST_EVAL = RESULTS_DIR / "forecast_eval.json"
REGIONS = RESULTS_DIR / "mascon_regions.json"
GRACE_OBS_MODEL = "grace_obs"           # GRACE-derived layers, painted per mascon (no model)
FORECAST_MODEL = "damped_persistence"   # GGDI reference forecast (scripts/export_drought.py)
GRID_MODELS = ("pinn_inverse", GRACE_OBS_MODEL)  # /grid default search order
DROUGHT_THRESHOLD = -1.0
Z90 = 1.6449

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


def _grid_payload(variable, units, month, model, run_id, vals_2d, lon, lat, res) -> dict:
    vals = np.asarray(vals_2d, float)
    finite = vals[np.isfinite(vals)]
    return {
        "variable": variable,
        "units": units,
        "date": month,
        "model": model,
        "run_id": run_id,
        "bbox": [round(float(lon.min()) - res / 2, 4), round(float(lat.min()) - res / 2, 4),
                 round(float(lon.max()) + res / 2, 4), round(float(lat.max()) + res / 2, 4)],
        "dx": res, "dy": res, "nx": int(len(lon)), "ny": int(len(lat)),
        "values": _list(vals),
        "stats": {"min": float(finite.min()), "max": float(finite.max()), "mean": float(finite.mean())}
        if finite.size else {"min": None, "max": None, "mean": None},
    }


def _list(vals) -> list:
    return [None if not np.isfinite(v) else round(float(v), 4) for v in np.asarray(vals, float).ravel()]


@lru_cache(maxsize=1)
def _cell_mascon() -> tuple:
    """Mascon id of every 0.05 deg Karnataka display-grid cell (-1 outside the state), rows north -> south."""
    from aquifer_pinn.data.grid import RES, karnataka_grid
    from aquifer_pinn.data.gws import cell_to_mascon

    g = karnataka_grid()
    LON, LAT = g.mesh
    lab = xr.open_dataset(GRACE_GRID)["mascon"].load()
    ids = np.where(g.inside, cell_to_mascon(LAT, LON, lab), -1)
    return ids[::-1], g.lon, g.lat[::-1], RES


def _paint(values_by_mascon: dict) -> np.ndarray:
    ids = _cell_mascon()[0]
    out = np.full(ids.shape, np.nan)
    for mid, v in values_by_mascon.items():
        out[ids == int(mid)] = v
    return out


def _run_id_of(path: Path) -> str | None:
    try:
        return json.loads(path.read_text(encoding="utf-8")).get("run_id")
    except (FileNotFoundError, json.JSONDecodeError):
        return None


def _grace_obs_grid(variable: str, month: str) -> dict:
    col = {"gws_anomaly": "gws_mm", "ggdi": "ggdi"}.get(variable)
    if col is None:
        raise NotAvailable(f"{variable!r} is not observed by GRACE (model {GRACE_OBS_MODEL!r} has gws_anomaly, ggdi)")
    d = csv(GGDI)
    d = d[d["month"] == month]
    if d.empty:
        raise NotAvailable(f"no GRACE solution for {month}")
    _, lon, lat, res = _cell_mascon()
    vals = _paint(dict(zip(d["mascon_id"], d[col])))
    units = "mm" if variable == "gws_anomaly" else "-"
    return _grid_payload(variable, units, month, GRACE_OBS_MODEL, _run_id_of(FORECAST_EVAL), vals, lon, lat, res)


def _model_grid(variable: str, month: str, model: str) -> dict:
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
    return _grid_payload(variable, da.attrs.get("units", ""), month, model, ds.attrs.get("run_id"),
                         da.values, da.lon.values, da.lat.values, float(ds.attrs["res_deg"]))


def grid(variable: str, month: str, model: str | None) -> dict:
    """model=None: the first of GRID_MODELS that has this variable for this month."""
    reasons = []
    for m in ([model] if model else GRID_MODELS):
        try:
            return _grace_obs_grid(variable, month) if m == GRACE_OBS_MODEL else _model_grid(variable, month, m)
        except NotAvailable as e:
            reasons.append(f"{m}: {e}")
    if model:
        raise NotAvailable(reasons[0].split(": ", 1)[1])
    raise NotAvailable(f"no model provides {variable!r} for {month} ({'; '.join(reasons)})")


# ---------------------------------------------------------------- forecast & drought (GGDI)
def forecast(issue_date: str, lead: int, variable: str) -> dict:
    if variable not in ("gws_anomaly", "ggdi"):
        raise NotAvailable(f"forecasts exist for gws_anomaly and ggdi, not {variable!r}")
    f = csv(FORECAST)
    f = f[(f["issue_date"] == issue_date) & (f["lead"] == lead)]
    if f.empty:
        raise NotAvailable(f"no forecast issued {issue_date} (needs a GRACE solution that month)")
    ids = f["mascon_id"]
    if variable == "ggdi":
        mean, lo, hi, units = f["ggdi_mean"], f["ggdi_mean"] - Z90 * f["ggdi_sd"], f["ggdi_mean"] + Z90 * f["ggdi_sd"], "-"
    else:
        mean, lo, hi, units = f["gws_mean"], f["gws_lower"], f["gws_upper"], "mm"
    _, lon, lat, res = _cell_mascon()
    g = _grid_payload(variable, units, None, FORECAST_MODEL, _run_id_of(FORECAST_EVAL),
                      _paint(dict(zip(ids, mean))), lon, lat, res)
    return {
        "variable": variable, "units": units, "issue_date": issue_date, "lead": lead,
        "valid_date": str(f["valid_date"].iloc[0]),
        **{k: g[k] for k in ("model", "run_id", "bbox", "dx", "dy", "nx", "ny", "values")},
        "lower": _list(_paint(dict(zip(ids, lo)))),
        "upper": _list(_paint(dict(zip(ids, hi)))),
        "level": 0.9,
        "exceedance_prob": _list(_paint(dict(zip(ids, f["p_exceed"])))),
        "exceedance_threshold": {"variable": "ggdi", "value": DROUGHT_THRESHOLD,
                                 "description": "P(GGDI < -1, moderate drought)"},
    }


def drought_alerts(issue_date: str) -> dict:
    f = csv(FORECAST)
    f = f[f["issue_date"] == issue_date]
    if f.empty:
        raise NotAvailable(f"no forecast issued {issue_date} (needs a GRACE solution that month)")
    names = json.loads(REGIONS.read_text(encoding="utf-8")) if REGIONS.exists() else {}
    alerts = []
    for mid, g in f.groupby("mascon_id"):
        prob = {str(int(r.lead)): round(float(r.p_exceed), 3) for r in g.itertuples()}
        p1 = prob.get("1", 0.0)
        rid = f"M{int(mid)}"
        alerts.append({"region_id": rid, "region_name": names.get(rid, f"Mascon {rid}"), "prob_by_lead": prob,
                       "level": "high" if p1 >= 0.5 else "medium" if p1 >= 0.25 else "low"})
    alerts.sort(key=lambda x: -x["prob_by_lead"].get("1", 0.0))
    return {"issue_date": issue_date, "model": FORECAST_MODEL,
            "threshold": {"variable": "ggdi", "value": DROUGHT_THRESHOLD}, "alerts": alerts}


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
MODEL_INFO = {
    "pinn_inverse": ("PINN (inverse: head, S_y, recharge, pumping)", "pinn"),
    "lstm": ("LSTM baseline", "baseline"),
    "xgboost": ("XGBoost baseline (forecast)", "baseline"),
    "xgboost_sim": ("XGBoost baseline (ungauged)", "baseline"),
    "persistence": ("Persistence", "baseline"),
    "climatology": ("Climatology (per well)", "baseline"),
    "climatology_regional": ("Climatology (regional)", "baseline"),
    FORECAST_MODEL: ("Damped persistence (GGDI forecast)", "baseline"),
    GRACE_OBS_MODEL: ("GRACE observed (per mascon)", "observation"),
}


def _models() -> list[dict]:
    """Models with results on disk (rows of results/metrics.json) plus the GRACE-observed layers."""
    out = []
    if METRICS.exists():
        for r in json.loads(METRICS.read_text(encoding="utf-8"))["metrics"]:
            label, kind = MODEL_INFO.get(r["model"], (r["model"], "baseline"))
            out.append({"id": r["model"], "label": label, "kind": kind, "run_id": r.get("run_id"),
                        "task": r.get("task")})
    if GGDI.exists():
        label, kind = MODEL_INFO[GRACE_OBS_MODEL]
        out.append({"id": GRACE_OBS_MODEL, "label": label, "kind": kind,
                    "run_id": _run_id_of(FORECAST_EVAL), "task": "observation"})
    return out


def _latest_issue() -> str | None:
    try:
        return str(csv(FORECAST)["issue_date"].max())
    except NotAvailable:
        return None


def meta() -> dict:
    def _range(p: Path, col: str = "month", value: str | None = None):
        try:
            d = csv(p)
            s = (d[d[value].notna()] if value else d)[col]
            return {"start": str(s.min()), "end": str(s.max())}
        except NotAvailable:
            return None

    from aquifer_pinn.data.grid import RES, karnataka_grid

    g = karnataka_grid()  # the grid every /grid and /forecast response uses
    grid = {"dx": RES, "dy": RES, "nx": int(len(g.lon)), "ny": int(len(g.lat))}
    wells_r, grace_r = _range(WELLS_MONTHLY), _range(GRACE_SERIES)
    spans = [r for r in (wells_r, grace_r) if r]
    return {
        "contract_version": CONTRACT_VERSION,
        "region": {"id": REGION.id, "name": REGION.name, "bbox": list(REGION.bbox), "crs": "EPSG:4326"},
        "time_range": {"start": min(r["start"] for r in spans), "end": max(r["end"] for r in spans)} if spans else None,
        "grid": grid,
        "variables": VARIABLES,
        "models": _models(),
        "forecast": {"latest_issue_date": _latest_issue(), "leads": [1, 2, 3]},
        "datasets": {"wells": wells_r, "grace": grace_r, "gws": _range(GWS_SERIES, value="gws_mm")},
    }
