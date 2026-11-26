"""Administrative boundaries from geoBoundaries (gbOpen, CC BY 4.0, no account needed).

Runfola et al. (2020), "geoBoundaries: A global database of political administrative
boundaries", PLoS ONE 15(4): e0231866. https://www.geoboundaries.org
"""

from __future__ import annotations

import json
import urllib.request
from pathlib import Path

from aquifer_pinn.config import RAW_DIR

API = "https://www.geoboundaries.org/api/current/gbOpen/{iso}/{level}/"
# Official release files in the geoBoundaries GitHub repository (fallback if the API refuses)
GITHUB = (
    "https://github.com/wmgeolab/geoBoundaries/raw/main/releaseData/gbOpen/"
    "{iso}/{level}/geoBoundaries-{iso}-{level}.geojson"
)
USER_AGENT = "aquifer-pinn/0.1 (academic research project; python-urllib)"
OUT_DIR = RAW_DIR / "boundaries"


def _get(url: str, timeout: int = 120) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def download_adm(iso: str = "IND", level: str = "ADM1") -> Path:
    """Download a geoBoundaries layer as GeoJSON; returns the local path (cached)."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / f"geoBoundaries-{iso}-{level}.geojson"
    if path.exists():
        return path
    try:
        meta = json.loads(_get(API.format(iso=iso, level=level), timeout=60))
        url = meta["gjDownloadURL"]
        (OUT_DIR / f"geoBoundaries-{iso}-{level}.meta.json").write_text(json.dumps(meta, indent=2))
    except urllib.error.HTTPError as e:
        url = GITHUB.format(iso=iso, level=level)
        print(f"geoBoundaries API returned {e.code}; using GitHub release file")
    print(f"downloading {url}")
    path.write_bytes(_get(url))
    return path


def state_boundary(name: str = "Karnataka", iso: str = "IND"):
    """Return a GeoDataFrame with the single state polygon (EPSG:4326)."""
    import geopandas as gpd

    gdf = gpd.read_file(download_adm(iso, "ADM1"))
    sel = gdf[gdf["shapeName"].str.casefold() == name.casefold()]
    if sel.empty:
        raise KeyError(f"{name!r} not found; available: {sorted(gdf['shapeName'])}")
    return sel.to_crs("EPSG:4326").reset_index(drop=True)


def save_state_boundary(name: str = "Karnataka") -> Path:
    out = OUT_DIR / f"{name.lower()}.geojson"
    state_boundary(name).to_file(out, driver="GeoJSON")
    return out
