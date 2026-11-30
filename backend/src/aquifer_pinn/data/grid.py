"""The 0.05° model/display grid, masked to the Karnataka polygon (shared by all /grid producers)."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from aquifer_pinn.config import RAW_DIR

RES = 0.05


@dataclass(frozen=True)
class DisplayGrid:
    lon: np.ndarray      # (nx,) cell centres, west -> east
    lat: np.ndarray      # (ny,) cell centres, south -> north
    inside: np.ndarray   # (ny, nx) bool, cell centre inside Karnataka

    @property
    def mesh(self) -> tuple[np.ndarray, np.ndarray]:
        return np.meshgrid(self.lon, self.lat)


@lru_cache(maxsize=1)
def karnataka_grid() -> DisplayGrid:
    import geopandas as gpd
    from shapely import contains_xy

    poly = gpd.read_file(RAW_DIR / "boundaries" / "karnataka.geojson").geometry.iloc[0]
    w, s, e, n = poly.bounds
    w, s = np.floor(w / RES) * RES, np.floor(s / RES) * RES
    e, n = np.ceil(e / RES) * RES, np.ceil(n / RES) * RES
    lon = np.round(np.arange(w + RES / 2, e, RES), 4)
    lat = np.round(np.arange(s + RES / 2, n, RES), 4)
    LON, LAT = np.meshgrid(lon, lat)
    return DisplayGrid(lon, lat, contains_xy(poly, LON, LAT))
