"""Karnataka Groundwater Intelligence — FastAPI backend.

Serves the interactive dashboard from the project's real artifacts:
  - backend/data/processed/wells/{wells_monthly,stations}.csv
  - reports/research/features.parquet               (39,052 x 59 engineered features)
  - reports/research/final_test_predictions.csv     (per-well test predictions)
  - reports/research/*.json                          (experiment results)
  - dashboard/backend/static/*                       (geodata, district-daily rain)

Run (dev):  uvicorn dashboard.backend.app:app --port 8010 --reload
            (from project root; or `python dashboard/backend/app.py`)
Prod:       serves the built frontend at /  if dashboard/frontend/dist exists.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
STATIC = HERE / "static"
RESEARCH = ROOT / "reports" / "research"

app = FastAPI(title="Karnataka Groundwater Intelligence", version="1.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

# --------------------------------------------------------------------------- data
def _load():
    d = pd.read_parquet(RESEARCH / "features.parquet")
    sa = pd.read_csv(STATIC / "station_aquifer.csv")
    d = d.merge(sa, on="station_id", how="left")
    d["aquifer_pas_name"] = d["aquifer_pas_name"].fillna("Unclassified")
    d["aquifer_age_name"] = d["aquifer_age_name"].fillna("Unclassified")
    d["dt"] = pd.to_datetime(d["month"] + "-01")
    d["year"] = d["dt"].dt.year
    d["moy"] = d["dt"].dt.month
    return d

D = _load()
STATIONS = (D.groupby("station_id")
              .agg(name=("station_name", "first"), lat=("lat", "first"), lon=("lon", "first"),
                   district=("district", "first"), basin=("basin", "first"),
                   split=("split", "first"), elev=("ground_elev_m", "first"),
                   aquifer=("aquifer_pas_name", "first"), aquifer_age=("aquifer_age_name", "first"),
                   n_obs=("dh_m", "size"), mean_dtw=("dtw_mbgl", "mean"),
                   mean_dh=("dh_m", "mean"), mean_head=("head_m", "mean"))
              .reset_index())
DISTRICTS = sorted(D["district"].dropna().unique().tolist())
AQUIFERS = sorted(D["aquifer_pas_name"].dropna().unique().tolist())

# per-station trend (annual-mean dtw, Theil-Sen + Mann-Kendall)
def _station_trends() -> pd.DataFrame:
    from scipy.stats import theilslopes, kendalltau
    rows = []
    for sid, g in D.groupby("station_id"):
        ann = g.groupby("year")["dtw_mbgl"].mean()
        if len(ann) >= 4 and ann.std() > 1e-6:
            years = ann.index.values.astype(float)
            slope = float(theilslopes(ann.values, years)[0])
            tau, p = kendalltau(years, ann.values)
            rows.append({"station_id": sid, "sen_slope": slope,
                         "mk_tau": float(tau), "mk_p": float(p), "n_years": int(len(ann))})
        else:
            rows.append({"station_id": sid, "sen_slope": np.nan, "mk_tau": np.nan,
                         "mk_p": np.nan, "n_years": int(len(ann))})
    return pd.DataFrame(rows)

TRENDS = _station_trends()
STATIONS = STATIONS.merge(TRENDS, on="station_id", how="left")

# district aggregates
def _district_stats():
    df = STATIONS.merge(
        D.groupby("district")["dtw_mbgl"].agg(dist_mean_dtw="mean", dist_median_dtw="median").reset_index(),
        on="district", how="left")
    g = df.groupby("district").agg(
        n_stations=("station_id", "size"),
        mean_dtw=("mean_dtw", "mean"),
        median_dtw=("mean_dtw", "median"),
        mean_sen=("sen_slope", "mean"),
        median_sen=("sen_slope", "median"),
        frac_declining=("sen_slope", lambda s: float((s > 0).mean())),
        mean_elev=("elev", "mean"),
        lat=("lat", "mean"), lon=("lon", "mean"),
    ).reset_index()
    return g

DIST = _district_stats()


def _json(o):
    if isinstance(o, dict):
        return {k: _json(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_json(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        v = float(o)
        return None if (math.isnan(v) or math.isinf(v)) else v
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, float) and (math.isnan(o) or math.isinf(o)):
        return None
    return o


def _read_json(name, default=None):
    p = RESEARCH / name
    if not p.exists():
        return default
    return json.load(open(p))


# --------------------------------------------------------------------------- meta
@app.get("/api/health")
def health():
    return {"ok": True, "rows": int(len(D)), "stations": int(len(STATIONS)),
            "districts": len(DISTRICTS), "aquifers": len(AQUIFERS)}


@app.get("/api/overview")
def overview():
    d = D
    dtw = d["dtw_mbgl"]
    yearly = d.groupby("year")["dh_m"].mean()
    yearly_rain = (d.groupby("year")["gr_rain"].mean())
    frac_decl = float((STATIONS["sen_slope"] > 0).mean())
    best = _read_json("final_eval.json", {})
    best_nse = best.get("trackA_equal", {}).get("pooled_nse")
    best_b = best.get("trackB_equal", {}).get("pooled_nse")
    return _json({
        "n_stations": int(len(STATIONS)),
        "n_obs": int(len(d)),
        "date_range": [d["month"].min(), d["month"].max()],
        "split_counts": {k: int(v) for k, v in STATIONS["split"].value_counts().items()},
        "depth": {
            "mean": float(dtw.mean()), "median": float(dtw.median()),
            "p10": float(dtw.quantile(0.1)), "p90": float(dtw.quantile(0.9)),
            "min": float(dtw.min()), "max": float(dtw.max()),
            "hist": _hist(dtw.values, 0, 40, 20),
        },
        "anomaly": {
            "mean": float(d["dh_m"].mean()), "std": float(d["dh_m"].std()),
            "frac_negative": float((d["dh_m"] < 0).mean()),
        },
        "trend": {
            "frac_declining": frac_decl,
            "mean_sen_slope_m_per_yr": float(STATIONS["sen_slope"].mean()),
            "n_stations_trend": int(STATIONS["sen_slope"].notna().sum()),
        },
        "yearly_dh": [{"year": int(y), "dh": float(v)} for y, v in yearly.items()],
        "yearly_rain": [{"year": int(y), "rain": float(v)} for y, v in yearly_rain.items()],
        "model": {"best_ungauged_nse": best_nse, "best_semigauged_nse": best_b},
        "coverage": {
            "stations_per_district_median": float(DIST["n_stations"].median()),
            "monitoring_gap_districts": DIST.nsmallest(5, "n_stations")["district"].tolist(),
        },
    })


def _hist(v, lo, hi, nb):
    v = v[np.isfinite(v)]
    edges = np.linspace(lo, hi, nb + 1)
    counts, _ = np.histogram(v, bins=edges)
    return [{"bin": float(edges[i]), "count": int(counts[i])} for i in range(nb)]


# --------------------------------------------------------------------------- stations
@app.get("/api/stations")
def stations():
    out = STATIONS[["station_id", "name", "lat", "lon", "district", "basin", "split",
                    "elev", "aquifer", "aquifer_age", "n_obs", "mean_dtw", "mean_dh",
                    "sen_slope", "mk_p"]].copy()
    return _json({"count": int(len(out)), "stations": out.to_dict("records")})


@app.get("/api/station/{sid}")
def station_series(sid: str):
    g = D[D["station_id"] == sid].sort_values("dt")
    if len(g) == 0:
        raise HTTPException(404, "station not found")
    st = STATIONS[STATIONS.station_id == sid].iloc[0].to_dict()
    return _json({
        "station": st,
        "series": [{
            "month": m, "dtw": float(dtw) if pd.notna(dtw) else None,
            "dh": float(dh) if pd.notna(dh) else None,
            "head": float(hd) if pd.notna(hd) else None,
            "rain": float(rn) if pd.notna(rn) else None,
            "rain3m": float(r3) if pd.notna(r3) else None,
            "gwetroot": float(gw) if pd.notna(gw) else None,
            "grace": float(gr) if pd.notna(gr) else None,
        } for m, dtw, dh, hd, rn, r3, gw, gr in zip(
            g["month"], g["dtw_mbgl"], g["dh_m"], g["head_m"], g["gr_rain"],
            g["gr_rain_3m"], g["gwetroot"], g["g2"])],
    })


# --------------------------------------------------------------------------- districts
@app.get("/api/districts")
def districts():
    return _json({"districts": DIST.sort_values("mean_sen", ascending=False).to_dict("records")})


@app.get("/api/district/{name}")
def district_series(name: str):
    g = D[D["district"] == name]
    if len(g) == 0:
        raise HTTPException(404, "district not found")
    m = g.groupby("month").agg(dtw=("dtw_mbgl", "mean"), dh=("dh_m", "mean"),
                               rain=("gr_rain", "mean"), rain3m=("gr_rain_3m", "mean"),
                               gwetroot=("gwetroot", "mean"), grace=("g2", "mean")).reset_index()
    daily = _district_rain(name)
    st = DIST[DIST.district == name].iloc[0].to_dict()
    return _json({
        "district": st,
        "monthly": m.to_dict("records"),
        "daily_rain": daily,
    })


def _district_rain(name):
    p = STATIC / "district_daily_rain.parquet"
    if not p.exists():
        return []
    r = pd.read_parquet(p)
    r = r[r.district == name]
    if len(r) == 0:
        return []
    r = r[(r.date >= "2013-01-01") & (r.date <= "2022-12-31")]
    return [{"date": d.strftime("%Y-%m-%d"), "rain": float(v)}
            for d, v in zip(r["date"], r["rain_mm"])]


# --------------------------------------------------------------------------- hydrogeology
@app.get("/api/hydrogeology")
def hydrogeology():
    g = STATIONS.groupby("aquifer").agg(
        n_stations=("station_id", "size"),
        mean_dtw=("mean_dtw", "mean"),
        mean_sen=("sen_slope", "mean"),
        std_sen=("sen_slope", "std"),
        mean_elev=("elev", "mean"),
    ).reset_index().sort_values("n_stations", ascending=False)
    ages = STATIONS.groupby("aquifer_age").agg(
        n=("station_id", "size"), mean_dtw=("mean_dtw", "mean"),
        mean_sen=("sen_slope", "mean")).reset_index()
    by_district = (STATIONS.groupby(["aquifer", "district"]).size()
                   .reset_index(name="n").sort_values("n", ascending=False).head(40))
    return _json({"aquifers": g.to_dict("records"),
                  "ages": ages.to_dict("records"),
                  "aquifer_district": by_district.to_dict("records")})


# --------------------------------------------------------------------------- rainfall lag
@app.get("/api/rainfall/lag")
def rainfall_lag(group: str = Query("district"), name: str = Query(None),
                 max_lag: int = 6):
    if group == "district" and name:
        g = D[D["district"] == name]
    elif group == "aquifer" and name:
        g = D[D["aquifer_pas_name"] == name]
    else:
        g = D
    # monthly state/group mean anomaly and monthly mean rain
    m = g.groupby("month").agg(dh=("dh_m", "mean"), rain=("gr_rain", "mean"),
                               rain3m=("gr_rain_3m", "mean"), gw=("gwetroot", "mean")).reset_index()
    m = m.sort_values("month")
    out = []
    for lag in range(0, max_lag + 1):
        rain_l = m["rain3m"].shift(lag)
        gw_l = m["gw"].shift(lag)
        valid = rain_l.notna() & m["dh"].notna()
        r_rain = float(np.corrcoef(rain_l[valid], m["dh"][valid])[0, 1]) if valid.sum() > 10 else None
        vg = gw_l.notna() & m["dh"].notna()
        r_gw = float(np.corrcoef(gw_l[vg], m["dh"][vg])[0, 1]) if vg.sum() > 10 else None
        out.append({"lag_months": lag, "corr_rain3m": r_rain, "corr_soilmoisture": r_gw})
    # per-district peak lag correlation
    dist_lag = []
    for dname, gg in D.groupby("district"):
        mm = gg.groupby("month").agg(dh=("dh_m", "mean"), rain3m=("gr_rain_3m", "mean")).reset_index().sort_values("month")
        best = None
        for lag in range(0, max_lag + 1):
            rl = mm["rain3m"].shift(lag)
            v = rl.notna() & mm["dh"].notna()
            if v.sum() > 10:
                r = float(np.corrcoef(rl[v], mm["dh"][v])[0, 1])
                if best is None or abs(r) > abs(best["corr"]):
                    best = {"corr": r, "lag": lag}
        if best:
            dist_lag.append({"district": dname, **best})
    return _json({"lag_curve": out, "district_peak": dist_lag,
                  "note": "Correlation, not causation. dh is anomaly vs station 2013-2019 baseline."})


# --------------------------------------------------------------------------- models
@app.get("/api/models")
def models():
    """Curated model registry. Tracks are never mixed: A = fully ungauged,
    B = semi-gauged (monitored neighbours), C = forecasting (gauged, own history)."""
    fe = _read_json("final_eval.json", {})
    adv = _read_json("track_a_advanced.json", {})
    ab = _read_json("ablation_features.json", {})
    kr = _read_json("track_a_kriging_ensemble.json", {})
    tb = _read_json("track_b_semigauged.json", {})
    br = _read_json("baseline_repro.json", {})
    fc = _read_json("../telemetry/telemetry_forecast.json", {}) or {}

    rows = []

    def add(name, track, m, note="", per_well=None):
        if not isinstance(m, dict):
            return
        nse = m.get("pooled_nse")
        if nse is None:
            return
        rows.append({
            "model": name, "track": track,
            "pooled_nse": nse,
            "per_well_nse": per_well if per_well is not None else m.get("per_well_median_nse"),
            "rmse": m.get("rmse"), "kge": m.get("kge"),
            "note": note,
        })

    # ---- Track A: fully ungauged (no test observation anywhere) ----
    base = br if isinstance(br, dict) and br.get("pooled_nse") is not None else fe.get("A_histgbt")
    add("HistGBDT (baseline)", "A", base, "13 GRACE/static features")
    add("CatBoost", "A", fe.get("A_catboost"), "same features")
    add("LightGBM", "A", fe.get("A_lgbm"), "same features")
    add("Ensemble · HistGBDT+CatBoost", "A", fe.get("trackA_equal"), "equal blend")
    add("Ensemble · val-weighted", "A", fe.get("trackA_weight"), "weights fitted on validation")
    add("Shared linear response", "A", adv.get("A6_shared_ridge"), "station-agnostic ridge — diagnostic")
    add("LightGBM station-agnostic", "A", adv.get("A2_lgbm_agnostic"), "no lat/lon — diagnostic")
    add("β-kriging (k=8)", "A", kr.get("beta_kriging_k8"), "spatial kriging of response coefficients")

    # ---- Track B: semi-gauged (uses monitored neighbouring wells) ----
    add("nb20 · in-region 20 km", "B", fe.get("B_nb20"), "HistGBDT + neighbour IDW features")
    add("Semi-gauged ensemble", "B", fe.get("trackB_equal"), "HistGBDT+CatBoost+nb20")
    add("Semi-gauged val-weighted", "B", fe.get("trackB_weight"), "weights fitted on validation")
    for r, note in ((5, "in-region, 5 km"), (10, "in-region, 10 km")):
        add(f"In-region {r} km", "B", tb.get(f"inregion_{r}km"), note)
    add("Strict 20 km", "B", tb.get("strict_20km"), "train-only neighbours — coverage-limited")

    # ---- Track C: forecasting (gauged: target's own history required) ----
    ckey = "AR3+grace+met|train<=2021_test2022_2026"
    cblk = fc.get(ckey, {}) if isinstance(fc, dict) else {}
    for lead, label in ((1, "1-month lead"), (2, "2-month lead"), (3, "3-month lead")):
        v = cblk.get(f"lead_{lead}m")
        if isinstance(v, dict):
            add(f"AR3+GRACE+met · {label}", "C",
                {"pooled_nse": v.get("pooled_nse"), "rmse": v.get("rmse")},
                f"gauged · test 2022–26", per_well=v.get("median_station_nse"))

    rows.sort(key=lambda r: (r["track"], -(r["pooled_nse"] or -9)))
    return _json({
        "leaderboard": rows,
        "ablation": ab,
        "significance": fe.get("significance_vs_baseline"),
        "baseline": br,
        "track_notes": {
            "A": "Fully ungauged: no observation from the target well is used at any stage.",
            "B": "Semi-gauged: same-month observations of monitored neighbouring wells are used as predictors.",
            "C": "Forecasting: the target well's own past observations are required. Not comparable to A/B.",
        },
        "feature_groups": {
            "baseline_13": ["lat", "lon", "ground_elev_m", "moy", "g2", "g3", "g5",
                            "g6", "g8", "g9", "greg", "gl90", "gl180"],
        },
    })


@app.get("/api/predictions")
def predictions():
    p = RESEARCH / "final_test_predictions.csv"
    if not p.exists():
        raise HTTPException(404, "no predictions")
    df = pd.read_csv(p)
    models_ = [c for c in df.columns if c not in ("station_id", "month", "dh_m")]
    per_model = {}
    for m in models_:
        per_st = []
        for sid, g in df.groupby("station_id"):
            err = g["dh_m"] - g[m]
            ss = ((g["dh_m"] - g["dh_m"].mean()) ** 2).sum()
            nse = 1 - (err ** 2).sum() / ss if ss > 1e-9 else None
            per_st.append({"station_id": sid, "rmse": float(np.sqrt((err ** 2).mean())),
                           "bias": float(err.mean()), "nse": nse})
        per_model[m] = per_st
    # a sampled scatter per model so the UI selector is meaningful
    sample = df.sample(min(900, len(df)), random_state=0)
    scatter_by_model = {
        m: [{"obs": float(o), "pred": float(pv)} for o, pv in zip(sample["dh_m"], sample[m])]
        for m in models_
    }
    return _json({"models": models_, "per_station": per_model,
                  "scatter": scatter_by_model[models_[0]],
                  "scatter_by_model": scatter_by_model,
                  "default_model": models_[0]})


@app.get("/api/forecast")
def forecast():
    t = ROOT / "reports" / "telemetry" / "telemetry_forecast.json"
    if not t.exists():
        return {"available": False}
    d = json.load(open(t))
    return _json({"available": True, "raw_keys": list(d.keys()),
                  "baselines": d.get("baselines", {}), "data": d})


# --------------------------------------------------------------------------- risk + insights
@app.get("/api/risk")
def risk():
    df = DIST.copy()
    # project-defined risk: decline + depth + monitoring gap (z-scores)
    def z(s):
        s = s.astype(float)
        return (s - s.mean()) / (s.std() if s.std() > 0 else 1)
    df["z_decline"] = z(df["median_sen"])
    df["z_depth"] = z(df["mean_dtw"])
    df["z_gap"] = z(-df["n_stations"])
    df["risk_score"] = 0.5 * df["z_decline"] + 0.3 * df["z_depth"] + 0.2 * df["z_gap"]
    df = df.sort_values("risk_score", ascending=False)
    cols = ["district", "n_stations", "mean_dtw", "median_sen", "frac_declining",
            "risk_score", "z_decline", "z_depth", "z_gap"]
    return _json({
        "ranking": df[cols].to_dict("records"),
        "note": "Project-defined composite risk = 0.5*decline + 0.3*depth + 0.2*monitoring-gap "
                "(z-scored). NOT an official government classification.",
    })


@app.get("/api/insights")
def insights():
    out = []
    dd = DIST.sort_values("median_sen", ascending=False)
    # declining districts
    top = dd.head(3)
    for _, r in top.iterrows():
        out.append({
            "kind": "declining_district", "title": f"{r.district}: steepest water-table decline",
            "region": r.district, "period": "2013-2022",
            "evidence": f"median Sen slope {r.median_sen:+.2f} m/yr across {int(r.n_stations)} stations; "
                        f"{r.frac_declining*100:.0f}% of stations declining",
            "metric": {"median_sen": r.median_sen, "n_stations": int(r.n_stations)},
            "confidence": "moderate (project-defined trend on annual means)",
            "link": f"/district/{r.district}"})
    rec = dd.tail(3).iloc[::-1]
    for _, r in rec.iterrows():
        out.append({
            "kind": "recovering_district", "title": f"{r.district}: strongest recovery / shallowest trend",
            "region": r.district, "period": "2013-2022",
            "evidence": f"median Sen slope {r.median_sen:+.2f} m/yr across {int(r.n_stations)} stations",
            "metric": {"median_sen": r.median_sen, "n_stations": int(r.n_stations)},
            "confidence": "moderate", "link": f"/district/{r.district}"})
    # monitoring gaps
    for _, r in DIST.nsmallest(3, "n_stations").iterrows():
        out.append({
            "kind": "monitoring_gap", "title": f"{r.district}: sparse monitoring network",
            "region": r.district, "period": "2013-2022",
            "evidence": f"only {int(r.n_stations)} monitoring stations in the panel",
            "metric": {"n_stations": int(r.n_stations)},
            "confidence": "high (count)", "link": f"/district/{r.district}"})
    # aquifer variability
    aq = STATIONS.groupby("aquifer")["sen_slope"].agg(["std", "mean", "size"]).dropna()
    if len(aq):
        top_aq = aq.sort_values("std", ascending=False).iloc[0]
        name = aq.sort_values("std", ascending=False).index[0]
        out.append({
            "kind": "aquifer_variability", "title": f"{name}: most variable response",
            "region": name, "period": "2013-2022",
            "evidence": f"Sen-slope std {top_aq['std']:.2f} m/yr over {int(top_aq['size'])} stations",
            "metric": {"slope_std": float(top_aq['std']), "n": int(top_aq['size'])},
            "confidence": "moderate", "link": "/hydrogeology"})
    # rainfall lag
    lag = rainfall_lag("district", None, 6)
    dp = sorted(lag["district_peak"], key=lambda x: -abs(x["corr"]))
    if dp:
        b = dp[0]
        out.append({
            "kind": "rainfall_lag", "title": f"{b['district']}: strongest rain-groundwater coupling",
            "region": b["district"], "period": "2013-2022",
            "evidence": f"peak |r|={abs(b['corr']):.2f} at {b['lag']}-month lag (3-month rain vs dh)",
            "metric": {"corr": b["corr"], "lag": b["lag"]},
            "confidence": "correlation, not causation", "link": "/rainfall"})
    # statewide trend
    out.append({
        "kind": "state_trend", "title": "Statewide water-table trend",
        "region": "Karnataka", "period": "2013-2022",
        "evidence": f"mean Sen slope {STATIONS['sen_slope'].mean():+.2f} m/yr; "
                    f"{float((STATIONS['sen_slope']>0).mean())*100:.0f}% of stations declining",
        "metric": {"mean_sen": float(STATIONS['sen_slope'].mean())},
        "confidence": "moderate", "link": "/"})
    return _json({"insights": out})


# --------------------------------------------------------------------------- compact time grid
@app.get("/api/station_grid")
def station_grid():
    """Per-station dtw / dh aligned to a common quarter axis (for map slider + 3D animation)."""
    months = sorted(D["month"].unique().tolist())
    idx = {m: i for i, m in enumerate(months)}
    meta = STATIONS.set_index("station_id")
    out = []
    for sid, g in D.groupby("station_id"):
        dtw = [None] * len(months)
        dh = [None] * len(months)
        for m, a, b in zip(g["month"], g["dtw_mbgl"], g["dh_m"]):
            j = idx[m]
            dtw[j] = None if pd.isna(a) else round(float(a), 2)
            dh[j] = None if pd.isna(b) else round(float(b), 2)
        if sid in meta.index:
            r = meta.loc[sid]
            out.append({"id": sid, "lat": float(r["lat"]), "lon": float(r["lon"]),
                        "name": r["name"],
                        "district": r["district"], "aquifer": r["aquifer"],
                        "split": r["split"], "sen": None if pd.isna(r["sen_slope"]) else round(float(r["sen_slope"]), 3),
                        "dtw": dtw, "dh": dh})
    return _json({"months": months, "stations": out})


# --------------------------------------------------------------------------- geo + static
@app.get("/api/geo/{name}")
def geo(name: str):
    p = STATIC / f"{name}.geojson"
    if not p.exists():
        raise HTTPException(404, "not found")
    return FileResponse(p, media_type="application/geo+json")


# serve built frontend if present
DIST_DIR = ROOT / "dashboard" / "frontend" / "dist"
if DIST_DIR.exists():
    app.mount("/", StaticFiles(directory=str(DIST_DIR), html=True), name="frontend")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8010)
