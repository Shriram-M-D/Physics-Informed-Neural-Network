"""Does dense (six-hourly -> monthly) telemetry sampling raise the skill ceiling?

Experiment: same features, same model (HistGradientBoosting), spatial GroupKFold.
Ablate the temporal sampling of the *training* set (all 12 months vs the CGWB
quarterly months Jan/May/Aug/Nov) and the evaluation set.

Run:  python3.13 src/analysis/telemetry_experiment.py
Out:  reports/telemetry/telemetry_experiment.json
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold

sys.path.insert(0, "src")
from data import telemetry as T  # noqa: E402

QUARTER_MONTHS = {1, 5, 8, 11}
OUT = "reports/telemetry"
ERA5 = "data_external/era5land/era5land_stations_daily.parquet"
DEM = "backend/data/processed/dem/dem_karnataka_005deg.nc"
GRACE = "backend/data/processed/grace/mascon_series_karnataka.csv"
MASCONS = "backend/data/processed/grace/mascons_karnataka.csv"


def load_panel(min_months: int = 24) -> pd.DataFrame:
    d = T.load_cached()
    d["month"] = d["time"].dt.to_period("M")
    m = (
        d.groupby(["station_code", "month"])
        .agg(gw=("gw_depth", "mean"), n=("gw_depth", "size"),
             lat=("lat", "first"), lon=("lon", "first"))
        .reset_index()
    )
    m = m[m.n >= 80]  # >= ~1/3 of a month of 6-hourly readings
    cnt = m.groupby("station_code").size()
    keep = cnt[cnt >= min_months].index
    m = m[m.station_code.isin(keep)].copy()
    m["year"] = m.month.dt.year
    m["moy"] = m.month.dt.month
    m["date"] = m.month.dt.to_timestamp()
    return m.sort_values(["station_code", "month"]).reset_index(drop=True)


def add_static(panel: pd.DataFrame) -> pd.DataFrame:
    import xarray as xr

    ds = xr.open_dataset(DEM)
    lat = ds.lat.values
    lon = ds.lon.values
    z = ds.elevation.values
    li = np.abs(panel.lat.values[:, None] - lat[None, :]).argmin(1)
    lj = np.abs(panel.lon.values[:, None] - lon[None, :]).argmin(1)
    panel["elev"] = z[li, lj].astype(float)
    # nearest mascon centroid
    mc = pd.read_csv(MASCONS)
    dd = (
        (panel.lat.values[:, None] - mc.lat_c.values[None, :]) ** 2
        + (panel.lon.values[:, None] - mc.lon_c.values[None, :]) ** 2
    )
    panel["mascon_id"] = mc.mascon_id.values[dd.argmin(1)]
    return panel


def add_grace(panel: pd.DataFrame) -> pd.DataFrame:
    g = pd.read_csv(GRACE)
    g["month"] = pd.PeriodIndex(g.month, freq="M")
    g = (g[["mascon_id", "month", "tws_mm"]].dropna()
         .groupby(["mascon_id", "month"], as_index=False).tws_mm.mean())
    panel = panel.merge(g, on=["mascon_id", "month"], how="left")
    # lags 1..6 months of TWS, per mascon
    wide = g.pivot(index="month", columns="mascon_id", values="tws_mm").sort_index()
    # GRACE has 3-7 missing months per year plus the 2017-07..2018-05 gap.
    # Reindex to a complete calendar before interpolating, else rows disappear.
    wide = wide.reindex(pd.period_range(wide.index.min(), wide.index.max(), freq="M"))
    wide = wide.interpolate(limit_direction="both", axis=0)
    for lag in range(1, 7):
        col = f"tws_lag{lag}"
        shifted = wide.copy()
        shifted.index = shifted.index + lag
        long = shifted.stack().rename(col).reset_index()
        long.columns = ["month", "mascon_id", col]
        panel = panel.merge(long, on=["month", "mascon_id"], how="left")
    # 3 and 6 month change
    wide3 = wide.copy()
    wide3.index = wide3.index + 3
    long3 = wide3.stack().rename("tws_d3").reset_index()
    long3.columns = ["month", "mascon_id", "tws_d3"]
    panel = panel.merge(long3, on=["month", "mascon_id"], how="left")
    wide6 = wide.copy()
    wide6.index = wide6.index + 6
    long6 = wide6.stack().rename("tws_d6").reset_index()
    long6.columns = ["month", "mascon_id", "tws_d6"]
    panel = panel.merge(long6, on=["month", "mascon_id"], how="left")
    return panel


def add_era5(panel: pd.DataFrame) -> pd.DataFrame:
    e = pd.read_parquet(ERA5)
    e["date"] = pd.to_datetime(e.date)
    e["month"] = e.date.dt.to_period("M")
    g = e.groupby(["station_code", "month"]).agg(
        precip_mm=("precip_mm", "sum"),
        et0_mm=("et0_mm", "sum"),
        sm0_7=("sm0_7", "mean"),
        sm7_28=("sm7_28", "mean"),
        sm28_100=("sm28_100", "mean"),
        t2m=("t2m", "mean"),
    ).reset_index()
    g = g.sort_values(["station_code", "month"])
    for w in (3, 6, 12):
        g[f"precip_{w}m"] = (
            g.groupby("station_code")["precip_mm"]
            .transform(lambda s: s.rolling(w, min_periods=max(2, w // 2)).sum())
        )
        g[f"et0_{w}m"] = (
            g.groupby("station_code")["et0_mm"]
            .transform(lambda s: s.rolling(w, min_periods=max(2, w // 2)).sum())
        )
    g["precip_anom_12m"] = g.precip_12m - g.groupby("station_code").precip_12m.transform("mean")
    panel = panel.merge(
        g.drop(columns=["month"]).assign(month=g.month),
        on=["station_code", "month"], how="left",
    )
    return panel


FEATURES = [
    "lat", "lon", "elev", "moy_sin", "moy_cos", "moy_sin2", "moy_cos2",
    "year", "tws_mm", "tws_lag1", "tws_lag3", "tws_lag6", "tws_d3", "tws_d6",
    "precip_mm", "precip_3m", "precip_6m", "precip_12m", "precip_anom_12m",
    "et0_3m", "et0_12m", "sm0_7", "sm7_28", "sm28_100", "t2m",
]


def design(panel: pd.DataFrame) -> pd.DataFrame:
    p = panel.copy()
    ang = 2 * np.pi * (p.moy - 1) / 12
    p["moy_sin"], p["moy_cos"] = np.sin(ang), np.cos(ang)
    p["moy_sin2"], p["moy_cos2"] = np.sin(2 * ang), np.cos(2 * ang)
    p["station_anom"] = p.gw - p.groupby("station_code").gw.transform("mean")
    p["target"] = -p.station_anom  # head anomaly (positive = rising)
    return p


def evaluate(df: pd.DataFrame, feats: list[str], n_splits: int = 5, seed: int = 0):
    gkf = GroupKFold(n_splits=n_splits)
    pred = pd.Series(index=df.index, dtype=float)
    for tr, te in gkf.split(df, groups=df.station_code):
        dtr, dte = df.iloc[tr], df.iloc[te]
        model = HistGradientBoostingRegressor(
            max_iter=400, learning_rate=0.03, max_leaf_nodes=15,
            min_samples_leaf=40, l2_regularization=1.0, random_state=seed,
        )
        model.fit(dtr[feats], dtr["target"])
        pred.iloc[te] = model.predict(dte[feats])
    df = df.assign(pred=pred)
    out = {}
    for name, g in [("all", df), ("quarterly", df[df.moy.isin(QUARTER_MONTHS)])]:
        sse = ((g.target - g.pred) ** 2).groupby(g.station_code).sum()
        sst = ((g.target - g.groupby("station_code").target.transform("mean")) ** 2).groupby(g.station_code).sum()
        nse = 1 - sse / sst
        out[name] = {
            "n": int(len(g)),
            "pooled_nse": float(1 - ((g.target - g.pred) ** 2).sum() / ((g.target - g.groupby("station_code").target.transform("mean")) ** 2).sum()),
            "median_station_nse": float(nse.median()),
            "rmse": float(np.sqrt(((g.target - g.pred) ** 2).mean())),
        }
    return out, df


def main():
    os.makedirs(OUT, exist_ok=True)
    panel = load_panel()
    panel = add_static(panel)
    panel = add_grace(panel)
    panel = add_era5(panel)
    df = design(panel)
    df = df[df.year.between(2018, 2026)].copy()
    df = df.dropna(subset=[f for f in FEATURES if f not in ("elev",)])
    print("panel", df.shape, "stations", df.station_code.nunique(),
          "months", df.month.nunique())

    results = {}
    # A: monthly training
    r, _ = evaluate(df, FEATURES)
    results["A_monthly_train_all_months_eval"] = r
    # B: quarterly training only
    r, _ = evaluate(df[df.moy.isin(QUARTER_MONTHS)], FEATURES)
    results["B_quarterly_train_monthly_eval"] = r
    # C: no met features
    base = ["lat", "lon", "elev", "moy_sin", "moy_cos", "moy_sin2", "moy_cos2", "year", "tws_mm"]
    r, _ = evaluate(df, base)
    results["C_monthly_no_met"] = r
    # D: 2018-2022 only (CGWB overlap + GRACE era)
    d2 = df[df.year.between(2018, 2022)]
    r, _ = evaluate(d2, FEATURES)
    results["D_2018_2022"] = r
    r, _ = evaluate(d2[d2.moy.isin(QUARTER_MONTHS)], FEATURES)
    results["D_2018_2022_quarterly_train"] = r

    # E: spatial block holdout (whole districts) to mimic unseen regions
    results["panel_summary"] = {
        "rows": int(len(df)), "stations": int(df.station_code.nunique()),
        "months": int(df.month.nunique()),
        "quarterly_rows": int(df.moy.isin(QUARTER_MONTHS).sum()),
    }
    with open(f"{OUT}/telemetry_experiment.json", "w") as fh:
        json.dump(results, fh, indent=1)
    print(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
