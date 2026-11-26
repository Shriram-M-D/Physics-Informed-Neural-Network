"""Ground elevation from the Copernicus DEM GLO-90 (AWS Open Data; free, no account).

Product: Copernicus DEM GLO-90 (3-arcsecond, ~90 m), heights in metres relative to the EGM2008
geoid (≈ metres above mean sea level). Licence: free for any use with attribution —
"© DLR e.V. 2010–2014 and © Airbus Defence and Space GmbH 2014–2018, provided under COPERNICUS
by the European Union and ESA; all rights reserved."

Tiles are 1° × 1°, named after their south-west corner, e.g.
    Copernicus_DSM_COG_30_N12_00_E075_00_DEM.tif  (covers 12–13° N, 75–76° E)
Ocean-only tiles do not exist (HTTP 404) and are skipped.

Uses:
  * `grid_elevation`: mean elevation on the 0.05° model grid (used for aquifer geometry).
  * `add_head`: ground elevation at each well -> hydraulic head h = z_ground − depth_to_water.
"""

from __future__ import annotations

import math
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from aquifer_pinn.config import KARNATAKA, PROCESSED_DIR, RAW_DIR, Region

BUCKET = "https://copernicus-dem-90m.s3.amazonaws.com"
RAW = RAW_DIR / "dem"
USER_AGENT = "aquifer-pinn/0.1 (academic research project; python-urllib)"


def tile_name(lat_sw: int, lon_sw: int) -> str:
    ns = f"N{lat_sw:02d}" if lat_sw >= 0 else f"S{-lat_sw:02d}"
    ew = f"E{lon_sw:03d}" if lon_sw >= 0 else f"W{-lon_sw:03d}"
    return f"Copernicus_DSM_COG_30_{ns}_00_{ew}_00_DEM"


def tiles_for_bbox(bbox: tuple[float, float, float, float]) -> list[tuple[int, int]]:
    """(lat_sw, lon_sw) of every 1° tile intersecting bbox = (west, south, east, north)."""
    w, s, e, n = bbox
    lats = range(math.floor(s), math.ceil(n))
    lons = range(math.floor(w), math.ceil(e))
    return [(la, lo) for la in lats for lo in lons]


def tile_path(lat_sw: int, lon_sw: int) -> Path:
    return RAW / f"{tile_name(lat_sw, lon_sw)}.tif"


def download(region: Region = KARNATAKA) -> list[Path]:
    """Download all tiles for the padded region (cached). Returns paths of tiles that exist."""
    RAW.mkdir(parents=True, exist_ok=True)
    got = []
    for la, lo in tiles_for_bbox(region.padded_bbox):
        path, name = tile_path(la, lo), tile_name(la, lo)
        missing_marker = path.with_suffix(".missing")
        if path.exists():
            got.append(path)
            continue
        if missing_marker.exists():
            continue
        url = f"{BUCKET}/{name}/{name}.tif"
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=300) as r:
                path.write_bytes(r.read())
            got.append(path)
            print(f"  {name}: ok")
        except urllib.error.HTTPError as e:
            if e.code in (403, 404):  # no tile (ocean)
                missing_marker.touch()
                print(f"  {name}: no tile (ocean)")
            else:
                raise
    return got


def grid_elevation(region: Region = KARNATAKA, res: float = 0.05) -> xr.DataArray:
    """
    Mean elevation on a regular `res`-degree grid over the padded region, built tile by tile
    (each 1° tile is block-averaged straight to res — no full-resolution mosaic in memory).
    Cells with no DEM tile (open ocean) are NaN.
    """
    import rasterio
    from rasterio.enums import Resampling

    w, s, e, n = region.padded_bbox
    w, s, e, n = math.floor(w), math.floor(s), math.ceil(e), math.ceil(n)
    k = round(1 / res)
    ny, nx = (n - s) * k, (e - w) * k
    out = np.full((ny, nx), np.nan, dtype=np.float32)
    for la, lo in tiles_for_bbox(region.padded_bbox):
        p = tile_path(la, lo)
        if not p.exists():
            continue
        with rasterio.open(p) as ds:
            block = ds.read(1, out_shape=(k, k), resampling=Resampling.average, masked=True)
        row0 = (n - (la + 1)) * k  # rows run north -> south
        col0 = (lo - w) * k
        out[row0:row0 + k, col0:col0 + k] = block.filled(np.nan)
    lat = n - (np.arange(ny) + 0.5) * res
    lon = w + (np.arange(nx) + 0.5) * res
    da = xr.DataArray(out, coords={"lat": lat, "lon": lon}, dims=("lat", "lon"), name="elevation")
    return da.sortby("lat").assign_attrs(units="m", vertical_datum="EGM2008", source="Copernicus DEM GLO-90")


def sample_points(lon: np.ndarray, lat: np.ndarray) -> np.ndarray:
    """Ground elevation (m) at each point, from the ~90 m pixel containing it. NaN if no tile."""
    import rasterio

    lon, lat = np.asarray(lon, float), np.asarray(lat, float)
    z = np.full(len(lon), np.nan)
    # Tile rows run north->south and a tile's south edge is exclusive, so a point exactly on a
    # whole-degree latitude belongs to the tile below: ceil(lat) - 1 (== floor(lat) otherwise).
    keys = np.stack([np.ceil(lat) - 1, np.floor(lon)], 1).astype(int)
    for la, lo in {tuple(k) for k in keys}:
        p = tile_path(la, lo)
        if not p.exists():
            continue
        sel = (keys[:, 0] == la) & (keys[:, 1] == lo)
        with rasterio.open(p) as ds:
            vals = np.array([np.ma.filled(v.astype(float), np.nan)[0]
                             for v in ds.sample(zip(lon[sel], lat[sel]), masked=True)])
        z[sel] = vals
    return z


def add_head(stations: pd.DataFrame, monthly: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Add ground elevation to stations and hydraulic head h = z_ground − dtw to monthly records.
    Note: CGWB coordinates are not survey-grade; in hilly terrain a few hundred metres of
    position error can mean several metres of elevation error. That is a constant per-station
    offset (it does not affect anomalies dh) but it matters for absolute head gradients.
    """
    st = stations.copy()
    st["ground_elev_m"] = sample_points(st["lon"].to_numpy(), st["lat"].to_numpy())
    mon = monthly.merge(st[["ground_elev_m"]], left_on="station_id", right_index=True, how="left")
    mon["head_m"] = mon["ground_elev_m"] - mon["dtw_mbgl"]
    return st, mon


def process(region: Region = KARNATAKA) -> dict[str, Path]:
    download(region)
    out = PROCESSED_DIR / "dem"
    out.mkdir(parents=True, exist_ok=True)
    paths = {"grid": out / f"dem_{region.id}_005deg.nc"}
    grid_elevation(region).to_netcdf(paths["grid"])

    wdir = PROCESSED_DIR / "wells"
    if (wdir / "stations.csv").exists():
        st = pd.read_csv(wdir / "stations.csv", index_col="station_id")
        mon = pd.read_csv(wdir / "wells_monthly.csv")
        st, mon = add_head(st.drop(columns="ground_elev_m", errors="ignore"),
                           mon.drop(columns=["ground_elev_m", "head_m"], errors="ignore"))
        st.to_csv(wdir / "stations.csv")
        mon.to_csv(wdir / "wells_monthly.csv", index=False)
        paths["stations"] = wdir / "stations.csv"
        paths["monthly"] = wdir / "wells_monthly.csv"
    return paths
