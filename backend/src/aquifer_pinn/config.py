"""Paths, study region and run bookkeeping shared by every module."""

from __future__ import annotations

import json
import os
import subprocess
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import yaml
from dotenv import load_dotenv

BACKEND_DIR = Path(__file__).resolve().parents[2]
load_dotenv(BACKEND_DIR / ".env")


def _dir(env_key: str, default: str) -> Path:
    p = Path(os.getenv(env_key, default))
    if not p.is_absolute():
        p = BACKEND_DIR / p
    p.mkdir(parents=True, exist_ok=True)
    return p


DATA_DIR = _dir("DATA_DIR", "data")
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
RESULTS_DIR = _dir("RESULTS_DIR", "results")
RUNS_DIR = _dir("RUNS_DIR", "runs")
for _p in (RAW_DIR, PROCESSED_DIR):
    _p.mkdir(parents=True, exist_ok=True)


@dataclass(frozen=True)
class Region:
    """Study region. bbox = (west, south, east, north) in degrees, EPSG:4326."""

    id: str
    name: str
    bbox: tuple[float, float, float, float]
    pad_deg: float = 0.5  # extra margin when downloading gridded products

    @property
    def padded_bbox(self) -> tuple[float, float, float, float]:
        w, s, e, n = self.bbox
        p = self.pad_deg
        return (w - p, s - p, e + p, n + p)


# Karnataka state extent, from the geoBoundaries gbOpen IND ADM1 polygon (191,745 km²)
KARNATAKA = Region(id="karnataka", name="Karnataka, India", bbox=(74.08, 11.59, 78.59, 18.46))

# Analysis period: full GRACE + GRACE-FO record
TIME_START = "2002-04"
TIME_END = "2025-12"

# Common anomaly baseline for wells, GRACE and ERA5-Land. JPL publishes GRACE relative to
# 2004–2009, but the CGWB well records (India Data Portal export) start in 2013, so every
# series is re-referenced to its own 2013–2019 mean (2020–21 well coverage is sparse).
ANOMALY_BASELINE = ("2013-01", "2019-12")


def load_yaml(path: str | Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def git_hash() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=BACKEND_DIR, text=True
        ).strip()
    except Exception:
        return "unknown"


@dataclass
class Run:
    """A single experiment run: runs/<run_id>/{config.json, losses.json, metrics.json, model.pt}."""

    name: str
    config: dict
    run_id: str = field(default="")
    dir: Path = field(default=Path())

    def __post_init__(self) -> None:
        if not self.run_id:
            self.run_id = time.strftime("%Y%m%d-%H%M%S") + f"_{self.name}"
        self.dir = RUNS_DIR / self.run_id
        self.dir.mkdir(parents=True, exist_ok=True)
        meta = {"run_id": self.run_id, "name": self.name, "git": git_hash(), "config": self.config}
        self.save_json("config.json", meta)

    def save_json(self, filename: str, obj) -> Path:
        path = self.dir / filename
        with open(path, "w", encoding="utf-8") as f:
            json.dump(obj, f, indent=2, default=_json_default)
        return path


def _json_default(o):
    if hasattr(o, "tolist"):
        return o.tolist()
    if hasattr(o, "__dataclass_fields__"):
        return asdict(o)
    return str(o)
