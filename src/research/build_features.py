"""Phase 3 — build the full feature frame for ungauged groundwater prediction.

One row per (station_id, month) on the project's 1,542 wells / 2013-01..2022-04.

Feature groups
  static   : lat, lon, ground_elev_m, slope, relief, aquifer material/age, basin
  temporal : annual + semi-annual harmonics
  grace    : 6 mascon lags, mascon mean, 90/180-day lags   (baseline features)
  power    : monthly rain / soil wetness / ET / T2M / RH2M + rolling sums
  gauge    : daily gauge rainfall interpolated to the well (IDW k=5), monthly sums,
             3/6/12-month rolling sums, anomalies vs 2001-2025 well climatology,
             dry days, wet days, max daily, intensity

No groundwater observation is used in any feature.  Gauge rainfall is external.

Run: python3.13 src/research/build_features.py
Out: reports/research/features.parquet
"""
from __future__ import annotations

import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT / "src"))
from data import power  # noqa: E402
from data.loader import GroundwaterDataset  # noqa: E402

OUT = PROJECT / "reports" / "research"
OUT.mkdir(parents=True, exist_ok=True)
RAIN_GLOB = str(PROJECT / "data_external/nwic/ka_rain_*.csv")


# --------------------------------------------------------------------------- gauge rain
def gauge_daily_matrix() -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Return (daily date-indexed gauge matrix, gauge lat, gauge lon)."""
    parts = []
    for f in sorted(glob.glob(RAIN_GLOB)):
        parts.append(pd.read_csv(
            f, usecols=["Station Code", "Latitude", "Longitude",
                        "Monitoring Date", "Rainfall (MM)"], low_memory=False))
    r = pd.concat(parts, ignore_index=True)
    r["dt"] = pd.to_datetime(r["Monitoring Date"], format="mixed",
                             dayfirst=True, errors="coerce")
    r["val"] = pd.to_numeric(r["Rainfall (MM)"], errors="coerce")
    r.loc[r.val < 0, "val"] = np.nan
    r = r.dropna(subset=["dt"])
    meta = (r.groupby("Station Code")
              .agg(lat=("Latitude", "first"), lon=("Longitude", "first"))
              .reset_index())
    wide = r.pivot_table(index="dt", columns="Station Code", values="val",
                         aggfunc="mean")
    idx = pd.date_range("2001-01-01", "2025-12-31", freq="D")
    wide = wide.reindex(idx)
    cols = [c for c in wide.columns if c in set(meta["Station Code"])]
    wide = wide[cols]
    meta = meta.set_index("Station Code").loc[cols].reset_index()
    print(f"  gauge matrix: {wide.shape[0]} days x {wide.shape[1]} gauges")
    return wide, meta.lat.values, meta.lon.values


def well_daily_rain(wells: pd.DataFrame, wide: pd.DataFrame,
                    glat: np.ndarray, glon: np.ndarray, k: int = 5) -> pd.DataFrame:
    """IDW (k nearest gauges) daily rainfall series for each well."""
    lat0 = wells.lat.mean()
    def pr(lo, la):
        return lo * 111.32 * np.cos(np.radians(lat0)), la * 110.57
    gx, gy = pr(glon, glat)
    tree = cKDTree(np.column_stack([gx, gy]))
    vals = wide.values.astype(np.float32)            # (days, gauges)
    out = {}
    for sid, lat, lon in wells[["station_id", "lat", "lon"]].itertuples(index=False):
        x, y = pr(lon, lat)
        d, i = tree.query([x, y], k=k)
        w = 1.0 / np.maximum(d, 1.0) ** 2
        sub = vals[:, i]                              # (days, k)
        m = np.isfinite(sub)
        num = np.nansum(sub * w[None, :] * m, axis=1)
        den = np.sum(w[None, :] * m, axis=1)
        out[sid] = np.where(den > 0, num / np.maximum(den, 1e-9), np.nan)
    df = pd.DataFrame(out, index=wide.index)
    return df


def rain_monthly_features(daily: pd.DataFrame, months: list[str]) -> pd.DataFrame:
    """Monthly aggregates + climatological anomalies for every well."""
    mon = daily.resample("MS").sum(min_count=1)
    wet = (daily >= 1.0).resample("MS").sum(min_count=1)
    dry = (daily < 1.0).resample("MS").sum(min_count=1)
    mx = daily.resample("MS").max()
    # climatology per calendar month over 2001-2025
    clim = mon.groupby(mon.index.month).mean()
    rows = []
    for sid in mon.columns:
        s = mon[sid]
        d = pd.DataFrame({
            "month": s.index.strftime("%Y-%m"),
            "gr_rain": s.values,
            "gr_wet": wet[sid].values,
            "gr_dry": dry[sid].values,
            "gr_max": mx[sid].values,
        })
        d["gr_intensity"] = d.gr_rain / d.gr_wet.clip(lower=1)
        d["gr_rain_3m"] = d.gr_rain.rolling(3, min_periods=2).sum()
        d["gr_rain_6m"] = d.gr_rain.rolling(6, min_periods=4).sum()
        d["gr_rain_12m"] = d.gr_rain.rolling(12, min_periods=8).sum()
        cm = d.month.str[5:].astype(int).map(clim[sid])
        d["gr_anom"] = d.gr_rain - cm
        d["gr_rain_3m_anom"] = d.gr_rain_3m - d.gr_rain.rolling(3, min_periods=2).sum().groupby(d.month.str[5:].astype(int)).transform("mean")
        d["station_id"] = sid
        rows.append(d)
    f = pd.concat(rows, ignore_index=True)
    f = f[f.month.isin(months)]
    return f


# --------------------------------------------------------------------------- static
def terrain_features(wells: pd.DataFrame) -> pd.DataFrame:
    import xarray as xr
    ds = xr.open_dataset(PROJECT / "backend/data/processed/dem/dem_karnataka_005deg.nc")
    var = list(ds.data_vars)[0]
    z = ds[var].values.astype(float)
    lat = ds["lat"].values if "lat" in ds.coords else ds["latitude"].values
    lon = ds["lon"].values if "lon" in ds.coords else ds["longitude"].values
    ds.close()
    dlat = float(np.abs(np.diff(lat)).mean())
    dlon = float(np.abs(np.diff(lon)).mean())
    dy = dlat * 110_570.0
    dx = dlon * 111_320.0 * np.cos(np.radians(wells.lat.mean()))
    gy, gx = np.gradient(z)
    slope = np.degrees(np.arctan(np.hypot(gx / dx, gy / dy)))
    # local relief: 5x5 window max-min
    from scipy.ndimage import maximum_filter, minimum_filter
    relief = maximum_filter(z, size=5) - minimum_filter(z, size=5)
    def sample(arr, la, lo):
        i = np.clip(np.abs(lat[None, :] - la[:, None]).argmin(1), 0, len(lat) - 1)
        j = np.clip(np.abs(lon[None, :] - lo[:, None]).argmin(1), 0, len(lon) - 1)
        return arr[i, j]
    return pd.DataFrame({
        "station_id": wells.station_id.values,
        "slope_deg": sample(slope, wells.lat.values, wells.lon.values),
        "relief_m": sample(relief, wells.lat.values, wells.lon.values),
    })


def aquifer_features(wells: pd.DataFrame) -> pd.DataFrame:
    import geopandas as gpd
    shp = glob.glob(str(PROJECT / "data_external/nwic/aquifer_shp/*.shp"))[0]
    aq = gpd.read_file(shp).to_crs(4326)
    aq = aq[aq.pas_name != "Unclassified"]
    pts = gpd.GeoDataFrame(wells[["station_id"]].copy(),
                           geometry=gpd.points_from_xy(wells.lon, wells.lat),
                           crs=4326)
    j = gpd.sjoin(pts, aq[["pas_name", "mas_name", "age", "geometry"]],
                  how="left", predicate="within")
    j = j[~j.index.duplicated()]
    j["aquifer_pas"] = j.pas_name.fillna("NA").astype("category").cat.codes
    j["aquifer_age"] = j.age.fillna("NA").astype("category").cat.codes
    j["aquifer_mas"] = j.mas_name.fillna("NA").astype("category").cat.codes
    return j[["station_id", "aquifer_pas", "aquifer_age", "aquifer_mas"]].reset_index(drop=True)


# --------------------------------------------------------------------------- main
def main():
    ds = GroundwaterDataset(device="cpu")
    w = pd.read_csv(PROJECT / "backend/data/processed/wells/wells_monthly.csv")
    months = sorted(w.month.unique())
    print(f"wells: {w.shape}, months {months[0]}..{months[-1]}")

    # GRACE (baseline features)
    gu, gt = ds.get_grace_tensor("cpu"); gu, gt = gu.numpy(), gt.numpy()
    w["moy"] = w.month.str[5:].astype(int)
    w["tn"] = w.month.apply(lambda m: (pd.Timestamp(m + "-01") - pd.Timestamp("2013-01-01")).days) / ds.t_max
    gcols = []
    for k, c in enumerate([2, 3, 5, 6, 8, 9]):
        w[f"g{c}"] = np.interp(w.tn, gt, gu[:, k]); gcols.append(f"g{c}")
    w["greg"] = w[gcols].mean(1)
    w["gl90"] = np.interp(w.tn - 90 / ds.t_max, gt, gu.mean(1))
    w["gl180"] = np.interp(w.tn - 180 / ds.t_max, gt, gu.mean(1))

    # POWER
    print("POWER features...")
    pst = w[["station_id", "lat", "lon"]].drop_duplicates("station_id").rename(columns={"station_id": "station_code"})
    pw = power.monthly_features(pst).rename(columns={"station_code": "station_id"})
    pw["month"] = pw["month"].astype(str)
    pw = pw[["station_id", "month", "rain", "gwetroot", "gwettop", "evland",
             "t2m", "rh2m", "rain_s3", "rain_s6", "rain_s12",
             "gwetroot_r3", "gwetroot_r6", "gwettop_r3", "gwettop_r6"]]
    w = w.merge(pw, on=["station_id", "month"], how="left")

    # gauge rainfall
    print("gauge rainfall...")
    wide, glat, glon = gauge_daily_matrix()
    wells_u = w[["station_id", "lat", "lon"]].drop_duplicates("station_id")
    daily = well_daily_rain(wells_u, wide, glat, glon, k=5)
    gr = rain_monthly_features(daily, months)
    w = w.merge(gr, on=["station_id", "month"], how="left")

    # static
    print("terrain + aquifer...")
    w = w.merge(terrain_features(wells_u), on="station_id", how="left")
    w = w.merge(aquifer_features(wells_u), on="station_id", how="left")

    # harmonics
    w["sin1"] = np.sin(2 * np.pi * w.moy / 12); w["cos1"] = np.cos(2 * np.pi * w.moy / 12)
    w["sin2"] = np.sin(4 * np.pi * w.moy / 12); w["cos2"] = np.cos(4 * np.pi * w.moy / 12)

    w.to_parquet(OUT / "features.parquet", index=False)
    print(f"saved {OUT/'features.parquet'}  shape={w.shape}")
    print("nulls per feature:")
    print(w.isna().sum().sort_values(ascending=False).head(12).to_string())


if __name__ == "__main__":
    main()
