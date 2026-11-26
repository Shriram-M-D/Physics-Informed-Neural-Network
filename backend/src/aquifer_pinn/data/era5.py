"""ERA5-Land monthly means from the Copernicus Climate Data Store (free CDS account + API key).

Dataset: reanalysis-era5-land-monthly-means (Muñoz-Sabater et al. 2021, ESSD 13:4349).
Monthly-averaged accumulated fields (tp, e, ro) are in metres of water *per day*;
we convert to mm/month. Evaporation follows the ECMWF sign convention (negative = upward),
so ET = −e.

Soil water layers (m3/m3): 0–7, 7–28, 28–100, 100–289 cm → column storage in mm.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from aquifer_pinn.config import (
    ANOMALY_BASELINE,
    KARNATAKA,
    PROCESSED_DIR,
    RAW_DIR,
    TIME_END,
    TIME_START,
    Region,
)

DATASET = "reanalysis-era5-land-monthly-means"
RAW = RAW_DIR / "era5land"
VARIABLES = [
    "total_precipitation",
    "total_evaporation",
    "runoff",
    "volumetric_soil_water_layer_1",
    "volumetric_soil_water_layer_2",
    "volumetric_soil_water_layer_3",
    "volumetric_soil_water_layer_4",
    "2m_temperature",
]
SOIL_LAYER_MM = {"swvl1": 70.0, "swvl2": 210.0, "swvl3": 720.0, "swvl4": 1890.0}


def download(region: Region = KARNATAKA, start: str = TIME_START, end: str = TIME_END) -> list[Path]:
    """One request per year (keeps each CDS job small). Skips years already on disk."""
    import cdsapi

    if not os.getenv("CDSAPI_KEY"):
        raise RuntimeError(
            "Set CDSAPI_KEY in backend/.env (free account: https://cds.climate.copernicus.eu ; "
            "accept the ERA5-Land licence on the dataset page first)"
        )
    client = cdsapi.Client(url=os.getenv("CDSAPI_URL", "https://cds.climate.copernicus.eu/api"),
                           key=os.environ["CDSAPI_KEY"])
    w, s, e, n = region.padded_bbox
    RAW.mkdir(parents=True, exist_ok=True)
    paths = []
    y0, y1 = int(start[:4]), int(end[:4])
    for year in range(y0, y1 + 1):
        path = RAW / f"era5land_{region.id}_{year}.nc"
        paths.append(path)
        if path.exists():
            continue
        print(f"requesting ERA5-Land {year} ...", flush=True)
        client.retrieve(
            DATASET,
            {
                "product_type": ["monthly_averaged_reanalysis"],
                "variable": VARIABLES,
                "year": [str(year)],
                "month": [f"{m:02d}" for m in range(1, 13)],
                "time": ["00:00"],
                "area": [n, w, s, e],
                "data_format": "netcdf",
                "download_format": "unarchived",
            },
            str(path),
        )
    return paths


def _open_raw(region: Region) -> xr.Dataset:
    files = sorted(RAW.glob(f"era5land_{region.id}_*.nc"))
    if not files:
        raise FileNotFoundError(f"No ERA5-Land files in {RAW}; run scripts/download_era5.py")
    parts = []
    for f in files:  # files are small (< 1 MB/yr): load and concatenate, no dask needed
        d = xr.open_dataset(f).load()
        if "valid_time" in d.dims or "valid_time" in d.coords:
            d = d.rename({"valid_time": "time"})
        parts.append(d.drop_vars([v for v in ("number", "expver") if v in d.coords or v in d]))
    ds = xr.concat(parts, dim="time").sortby("time")
    return ds.rename({"latitude": "lat", "longitude": "lon"}).sortby("lat")


def process(region: Region = KARNATAKA) -> Path:
    """Raw yearly files -> one NetCDF with P, ET, runoff (mm/month), SM column (mm), T2m (°C)."""
    ds = _open_raw(region)
    days = xr.DataArray(pd.to_datetime(ds.time.values).days_in_month, coords={"time": ds.time})
    out = xr.Dataset(
        {
            "precip": (ds["tp"] * 1000 * days).assign_attrs(units="mm/month"),
            "et": (-ds["e"] * 1000 * days).assign_attrs(units="mm/month"),
            "runoff": (ds["ro"] * 1000 * days).assign_attrs(units="mm/month"),
            "sm_column": sum(ds[k] * mm for k, mm in SOIL_LAYER_MM.items()).assign_attrs(
                units="mm", long_name="soil water 0–289 cm"
            ),
            "t2m": (ds["t2m"] - 273.15).assign_attrs(units="degC"),
        }
    )
    out = out.assign_coords(month=("time", pd.to_datetime(out.time.values).strftime("%Y-%m")))
    path = PROCESSED_DIR / "era5land" / f"era5land_{region.id}.nc"
    path.parent.mkdir(parents=True, exist_ok=True)
    out.load().to_netcdf(path)
    return path


def anomaly(da: xr.DataArray, baseline: tuple[str, str] = ANOMALY_BASELINE) -> xr.DataArray:
    """Anomaly relative to the common baseline-period mean (config.ANOMALY_BASELINE)."""
    t = pd.to_datetime(da.time.values)
    sel = (t >= pd.Timestamp(baseline[0])) & (t <= pd.Timestamp(baseline[1]) + pd.offsets.MonthEnd(0))
    return da - da.isel(time=np.where(sel)[0]).mean("time")
