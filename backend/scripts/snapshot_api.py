"""Save real API responses to docs/api/examples/live/ so the frontend can mock with real shapes and sizes.

Usage:  python scripts/snapshot_api.py

The hand-written files in docs/api/examples/ stay the contract reference; live/ is a convenience copy
of what the backend actually returns today (Karnataka, real data). Re-run after new results.
"""

from __future__ import annotations

import json
from pathlib import Path
from urllib.parse import quote

from fastapi.testclient import TestClient

from aquifer_pinn.api.main import app

OUT = Path(__file__).resolve().parents[2] / "docs" / "api" / "examples" / "live"


def main() -> None:
    c = TestClient(app)
    meta = c.get("/api/v1/meta").json()
    issue = meta["forecast"]["latest_issue_date"]
    wells = c.get("/api/v1/wells").json()
    test_wells = [f["properties"]["well_id"] for f in wells["features"] if f["properties"]["split"] == "test"]
    runs = c.get("/api/v1/runs").json()
    run_with_losses = next(r["run_id"] for r in reversed(runs["runs"]) if r["has_losses"])
    wid = quote(test_wells[0], safe="")
    urls = {
        "meta": "/meta",
        "benchmarks": "/benchmarks",
        "metrics": "/metrics?split=test",
        "wells": "/wells",
        "well_timeseries": f"/wells/{wid}/timeseries",
        "mascons": "/mascons?date=2017-05",
        "grid_gws_anomaly_grace_obs": "/grid/gws_anomaly?date=2017-05&model=grace_obs",
        "grid_ggdi_grace_obs": "/grid/ggdi?date=2017-05&model=grace_obs",
        "grid_head_anomaly_pinn": "/grid/head_anomaly?date=2017-05&model=pinn_inverse",
        "grid_specific_yield_pinn": "/grid/specific_yield?date=2017-05&model=pinn_inverse",
        "forecast": f"/forecast?issue_date={issue}&lead=1&variable=gws_anomaly",
        "forecast_ggdi": f"/forecast?issue_date={issue}&lead=1&variable=ggdi",
        "drought_alerts_2017-05": "/drought/alerts?issue_date=2017-05",
        "drought_alerts": f"/drought/alerts?issue_date={issue}",
        "runs": "/runs",
        "run_losses": f"/runs/{run_with_losses}/losses",
        "error_not_available": "/grid/mass_balance_error?date=2017-05",
    }
    OUT.mkdir(parents=True, exist_ok=True)
    index = {}
    for name, url in urls.items():
        r = c.get("/api/v1" + url)
        (OUT / f"{name}.json").write_text(json.dumps(r.json(), separators=(",", ":")), encoding="utf-8")
        index[name] = {"url": "/api/v1" + url, "status": r.status_code}
        print(f"{r.status_code} {name:32s} {url}")
    (OUT / "_index.json").write_text(json.dumps(index, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
