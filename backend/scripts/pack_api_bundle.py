"""Zip exactly the files the API reads, so someone without the download pipeline can serve real data.

Usage:  python scripts/pack_api_bundle.py            -> backend/api_bundle.zip (gitignored; share it directly)
Unpack: extract into backend/ (paths inside the zip are relative to backend/), then run uvicorn.

Excludes ERA5-Land and raw downloads (only needed for training) and model weights (*.pt).
"""

from __future__ import annotations

import zipfile
from pathlib import Path

from aquifer_pinn.config import BACKEND_DIR

INCLUDE = [
    "data/processed/wells/*.csv",
    "data/processed/wells/*.json",
    "data/processed/grace/*",
    "data/processed/gws/*",
    "data/processed/dem/*",
    "data/raw/boundaries/karnataka.geojson",
    "results/*.json",
    "results/*.csv",
    "results/grids/*.nc",
    "runs/*/config.json",
    "runs/*/losses.json",
    "runs/*/metrics.json",
]


def main() -> None:
    out = BACKEND_DIR / "api_bundle.zip"
    files = sorted({p for pat in INCLUDE for p in BACKEND_DIR.glob(pat) if p.is_file()})
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for p in files:
            z.write(p, p.relative_to(BACKEND_DIR).as_posix())
    print(f"{out}: {len(files)} files, {out.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
