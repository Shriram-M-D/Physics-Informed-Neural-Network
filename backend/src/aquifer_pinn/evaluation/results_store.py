"""Writes results in the shapes defined by docs/api/API_CONTRACT.md (served later by the API)."""

from __future__ import annotations

import json
from pathlib import Path

from aquifer_pinn.config import RESULTS_DIR

BENCHMARKS_FILE = RESULTS_DIR / "benchmarks.json"


def upsert_benchmark(entry: dict, path: Path = BENCHMARKS_FILE) -> Path:
    """Insert or replace one benchmark entry (matched on `id`) in results/benchmarks.json."""
    data = {"benchmarks": []}
    if path.exists():
        data = json.loads(path.read_text(encoding="utf-8"))
    rows = [b for b in data["benchmarks"] if b["id"] != entry["id"]]
    rows.append(entry)
    data["benchmarks"] = sorted(rows, key=lambda b: b["id"])
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return path
