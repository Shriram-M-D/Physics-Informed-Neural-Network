#!/usr/bin/env python3
"""Builds frontend/data/explore_data.js for frontend/explore.html.

Reads (read-only):
  backend/data/processed/wells/{stations,wells_monthly}.csv
  backend/results/predictions_wells_v2.csv  (shared-protocol file: R6 PDE-only and PDE+GRACE 5-seed ensembles, stored LSTM and
      XGBoost, tree ensemble, average blend, regional climatology; task simulation_ungauged)
  backend/data/raw/boundaries/karnataka.geojson (outline only)
No model is refit. Everything is on the 251 held-out test stations, target dh_m (anomaly, metres).
Run: python3 frontend/build_explore.py
"""
import json, numpy as np, pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FE = Path(__file__).resolve().parent
B = ROOT / "backend"

st = pd.read_csv(B / "data/processed/wells/stations.csv").set_index("station_id")
w = pd.read_csv(B / "data/processed/wells/wells_monthly.csv")
te = w[w.split == "test"][["station_id", "month", "dh_m"]].set_index(["station_id", "month"])

# All members come from the shared-protocol file written by the PINN thread (test rows only).
p = pd.read_csv(B / "results/predictions_wells_v2.csv")
p = p[p.task == "simulation_ungauged"]
want = {"pinn_pdeonly_ens": "r6", "pinn_pdegrace_ens": "r6g", "lstm_stored": "lstm", "xgboost_sim_stored": "xgboost_sim",
        "trees_ens": "trees", "blend_avg_ens": "blend", "climatology_regional_stored": "climatology_regional"}
P = p[p.model.isin(want)].pivot_table(index=["station_id", "month"], columns="model", values="value").rename(columns=want)
df = te.join(P)
assert len(df) == 6351 and df.isna().sum().sum() == 0
MODELS = {"r6": "R6 (PDE only)", "r6g": "R6 (PDE + soft GRACE)", "lstm": "LSTM", "xgboost_sim": "XGBoost",
          "trees": "Tree ensemble", "blend": "Blend (average of 4)", "climatology_regional": "Climatology"}
KEYS = list(MODELS)

nse = lambda y, q: float(1 - ((y - q) ** 2).sum() / ((y - y.mean()) ** 2).sum())
months = sorted(df.index.get_level_values(1).unique()); mi = {m: i for i, m in enumerate(months)}
r1 = lambda a: [None if (x is None or not np.isfinite(x)) else round(float(x), 2) for x in a]

wells = []
for sid, g in df.groupby(level=0):
    g = g.droplevel(0); s = st.loc[sid]
    row = dict(id=sid, name=s.station_name, lat=round(float(s.lat), 4), lon=round(float(s.lon), 4), district=s.district,
               basin=s.basin, n=len(g), std=round(float(g.dh_m.std()), 2))
    obs = [None] * len(months)
    for m, v in g.dh_m.items(): obs[mi[m]] = v
    row["obs"] = r1(obs)
    for k in KEYS:
        a = [None] * len(months)
        for m, v in g[k].items(): a[mi[m]] = v
        row[k] = r1(a)
        row["nse_" + k] = round(nse(g.dh_m.values, g[k].values), 3)
    wells.append(row)
wells.sort(key=lambda r: -r["nse_r6"])

def agg(sub):
    gm = sub.groupby(level=1).mean()
    n = sub.groupby(level=1).size()
    out = dict(n_wells=int(sub.index.get_level_values(0).nunique()), n_rows=len(sub),
               obs=r1([gm.dh_m.get(m) for m in months]), nobs=[int(n.get(m, 0)) for m in months])
    for k in KEYS:
        out[k] = r1([gm[k].get(m) for m in months])
        out["agg_nse_" + k] = round(nse(gm.dh_m.values, gm[k].values), 3)
        per = sub.groupby(level=0).apply(lambda s: nse(s.dh_m.values, s[k].values))
        out["med_nse_" + k] = round(float(per.median()), 3)
        out["pooled_nse_" + k] = round(nse(sub.dh_m.values, sub[k].values), 3)
    return out

state = agg(df)
sid_basin = st.basin; sid_dist = st.district
bas = {}; dis = {}
for name, grp in df.groupby(df.index.get_level_values(0).map(sid_basin)):
    bas[name] = agg(grp)
for name, grp in df.groupby(df.index.get_level_values(0).map(sid_dist)):
    dis[name] = agg(grp)

gj = json.loads((B / "data/raw/boundaries/karnataka.geojson").read_text())
rings = []
def take(geom):
    if geom["type"] == "Polygon": polys = [geom["coordinates"]]
    elif geom["type"] == "MultiPolygon": polys = geom["coordinates"]
    else: return
    for poly in polys:
        r = poly[0]; k = max(1, len(r) // 500)
        rings.append([[round(x, 3), round(y, 3)] for x, y in r[::k]])
for f in gj["features"]: take(f["geometry"])

data = dict(months=months, models=MODELS, wells=wells, state=state, basin=bas, district=dis, outline=rings,
            note="Test stations only (251). Targets and predictions are the anomaly dh_m in metres; model predictions are not refit.")
(FE / "data").mkdir(exist_ok=True)
(FE / "data/explore_data.js").write_text("window.DATA=" + json.dumps(data, separators=(",", ":")) + ";\n")
print("wells", len(wells), "months", len(months), "rings", len(rings), sum(len(r) for r in rings), "points")
print("state agg NSE", {k: state["agg_nse_" + k] for k in KEYS})
print("state pooled", {k: state["pooled_nse_" + k] for k in KEYS}, "median", {k: state["med_nse_" + k] for k in KEYS})
