"""Does the NWIC telemetry network improve the project's actual target?

Target: CGWB ``dh_m`` at the 251 spatially held-out test wells (the existing
``simulation_ungauged`` protocol).

Training sets compared (same model, same features):
  * CGWB only (reproduces the ~0.22 HistGBDT reference)
  * CGWB + telemetry, all stations
  * CGWB + telemetry, dropping stations <5 km / <10 km from a test well
  * telemetry only

The 5/10 km variants answer the honest question: is a gain from *knowing the
test well through a co-located sensor* (not generalisation), or from a better
learned spatial-temporal response?

Run: python3.13 src/analysis/telemetry_ungauged.py
Out: reports/telemetry/telemetry_ungauged.json
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

sys.path.insert(0, "src")
from data import telemetry as T  # noqa: E402

OUT = "reports/telemetry"
GRACE = "backend/data/processed/grace/mascon_series_karnataka.csv"
MASCONS = "backend/data/processed/grace/mascons_karnataka.csv"
POWER = "data_external/power_cells/power_cells_daily.parquet"
WELLS = "backend/data/processed/wells/wells_monthly.csv"
STATIONS = "backend/data/processed/wells/stations.csv"
DEM = "backend/data/processed/dem/dem_karnataka_005deg.nc"

FEATS = ["lat", "lon", "elev", "moy_sin", "moy_cos", "year_since2013",
         "tws_l1", "tws_l2", "tws_l3", "tws_l6", "tws_12mchg_l1",
         "rain", "rain_s3", "rain_s6", "rain_s12", "gwetroot", "gwetroot_r3",
         "gwettop", "evland", "t2m", "rh2m"]


def hav(lat1, lon1, lat2, lon2):
    R = 6371.0
    p1, p2 = np.radians(lat1), np.radians(lat2)
    a = np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(np.radians(lon2 - lon1) / 2) ** 2
    return 2 * R * np.arcsin(np.sqrt(a))


def load_dem():
    import xarray as xr

    ds = xr.open_dataset(DEM)
    return ds.lat.values, ds.lon.values, ds.elevation.values


def add_static(df: pd.DataFrame, dem) -> pd.DataFrame:
    lat, lon, z = dem
    li = np.abs(df.lat.values[:, None] - lat[None, :]).argmin(1)
    lj = np.abs(df.lon.values[:, None] - lon[None, :]).argmin(1)
    df["elev"] = z[li, lj].astype(float)
    g0 = pd.read_csv(GRACE)
    g0["month"] = pd.PeriodIndex(g0.month, freq="M")
    valid = sorted(g0.dropna(subset=["tws_mm"]).mascon_id.unique())
    mc = pd.read_csv(MASCONS)
    mc = mc[mc.mascon_id.isin(valid)].reset_index(drop=True)
    dd = ((df.lat.values[:, None] - mc.lat_c.values[None, :]) ** 2
          + (df.lon.values[:, None] - mc.lon_c.values[None, :]) ** 2)
    df["mascon_id"] = mc.mascon_id.values[dd.argmin(1)]
    return df


def add_grace(df: pd.DataFrame) -> pd.DataFrame:
    g = pd.read_csv(GRACE)
    g["month"] = pd.PeriodIndex(g.month, freq="M")
    g = g.groupby(["mascon_id", "month"], as_index=False).tws_mm.mean()
    wide = g.pivot(index="month", columns="mascon_id", values="tws_mm").sort_index()
    # GRACE has 3-7 missing months per year plus the 2017-07..2018-05 gap.
    # Reindex to a complete calendar before interpolating, else rows disappear.
    wide = wide.reindex(pd.period_range(wide.index.min(), wide.index.max(), freq="M"))
    wide = wide.interpolate(limit_direction="both", axis=0)
    for lag in (1, 2, 3, 6):
        sh = wide.copy()
        sh.index = sh.index + lag
        lg = sh.stack().rename(f"tws_l{lag}").reset_index()
        lg.columns = ["month", "mascon_id", f"tws_l{lag}"]
        df = df.merge(lg, on=["month", "mascon_id"], how="left")
    cum = wide - wide.shift(12)
    cum.index = cum.index + 1
    lg = cum.stack().rename("tws_12mchg_l1").reset_index()
    lg.columns = ["month", "mascon_id", "tws_12mchg_l1"]
    df = df.merge(lg, on=["month", "mascon_id"], how="left")
    return df


def add_power(df: pd.DataFrame) -> pd.DataFrame:
    from data import power
    st = df[["station_code", "lat", "lon"]].drop_duplicates("station_code")
    g = power.monthly_features(st)
    return df.merge(g.drop(columns=["lat", "lon"]), on=["station_code", "month"], how="left")


def calendar(df: pd.DataFrame) -> pd.DataFrame:
    df["year"] = df.month.dt.year
    df["moy"] = df.month.dt.month
    df["moy_sin"] = np.sin(2 * np.pi * (df.moy - 1) / 12)
    df["moy_cos"] = np.cos(2 * np.pi * (df.moy - 1) / 12)
    df["year_since2013"] = df["year"] - 2013
    return df


def cgwb_panel(sta: pd.DataFrame) -> pd.DataFrame:
    w = pd.read_csv(WELLS)
    w["month"] = pd.PeriodIndex(w.month, freq="M")
    df = w[["station_id", "month", "dh_m", "lat", "lon", "split", "district"]].copy()
    df = df.rename(columns={"station_id": "station_code", "dh_m": "y"})
    df["source"] = "cgwb"
    return df


def tel_panel() -> pd.DataFrame:
    c = T.clean_monthly3(T.load_cached())
    c = c.sort_values(["segment_id", "month"])
    c["y"] = -c.gw_anom
    c["source"] = "telemetry"
    df = c[["station_code", "month", "y", "lat", "lon", "district"]].copy()
    df = df[df.month >= pd.Period("2018-01", freq="M")]
    df = df.drop_duplicates(["station_code", "month"])
    # align with CGWB dh_m: anomaly about the station mean over the window used
    df["y"] = df.y - df.groupby("station_code").y.transform("mean")
    return df


def fit_eval(train: pd.DataFrame, test: pd.DataFrame, label: str) -> dict:
    tr = train.dropna(subset=FEATS)
    te = test.dropna(subset=FEATS)
    model = HistGradientBoostingRegressor(
        max_iter=400, learning_rate=0.04, max_leaf_nodes=31,
        min_samples_leaf=160, l2_regularization=1.0, random_state=0,
    )
    model.fit(tr[FEATS], tr.y)
    pred = model.predict(te[FEATS])
    d = te.assign(pred=pred)
    def _score(g):
        return {
            "n": int(len(g)),
            "pooled_nse": float(1 - ((g.y - g.pred) ** 2).sum()
                                / ((g.y - g.groupby("station_code").y.transform("mean")) ** 2).sum()),
            "median_station_nse": float((1 - ((g.y - g.pred) ** 2).groupby(g.station_code).sum()
                                         / ((g.y - g.groupby("station_code").y.transform("mean")) ** 2).groupby(g.station_code).sum()).median()),
            "rmse": float(np.sqrt(((g.y - g.pred) ** 2).mean())),
        }
    out = {"all_years": _score(d),
           "2018_2022": _score(d[d.month >= pd.Period("2018-01", freq="M")]),
           "n_train": int(len(tr)), "n_train_stations": int(tr.station_code.nunique())}
    print(label, json.dumps(out, indent=1))
    return out


def main():
    os.makedirs(OUT, exist_ok=True)
    dem = load_dem()
    sto = pd.read_csv(STATIONS)
    cg = cgwb_panel(sto)
    tel = tel_panel()

    cg = add_static(cg, dem)
    tel = add_static(tel, dem)
    cg = add_grace(cg); tel = add_grace(tel)
    cg = add_power(cg); tel = add_power(tel)
    cg = calendar(cg); tel = calendar(tel)
    cg = cg[cg.month <= pd.Period("2022-04", freq="M")]
    tel = tel[tel.month <= pd.Period("2022-04", freq="M")]

    test_ids = set(sto[sto.split == "test"].station_id)
    test_pts = sto[sto.split == "test"][["lat", "lon"]].values
    test = cg[cg.station_code.isin(test_ids)]
    train_cg = cg[cg.split == "train"]

    # distance of each telemetry station to the nearest test well
    dmat = np.array([[hav(t.lat, t.lon, p[0], p[1]) for p in test_pts] for t in tel.itertuples()])
    tel["d_test_km"] = dmat.min(1)
    tel_sta = tel.groupby("station_code")[["lat", "lon", "d_test_km"]].first()

    res = {}
    res["cgwb_only"] = fit_eval(train_cg, test, "cgwb_only")
    res["cgwb_plus_tel_all"] = fit_eval(pd.concat([train_cg, tel]), test, "cgwb_plus_tel_all")
    for th in (2, 5, 10):
        keep = set(tel_sta[tel_sta.d_test_km >= th].index)
        res[f"cgwb_plus_tel_ge{th}km"] = fit_eval(
            pd.concat([train_cg, tel[tel.station_code.isin(keep)]]), test, f"cgwb_plus_tel_ge{th}km")
    res["tel_only"] = fit_eval(tel, test, "tel_only")
    res["feature_importance_note"] = "HistGBDT internal; see reports/telemetry"
    with open(f"{OUT}/telemetry_ungauged.json", "w") as fh:
        json.dump(res, fh, indent=1)


if __name__ == "__main__":
    main()
