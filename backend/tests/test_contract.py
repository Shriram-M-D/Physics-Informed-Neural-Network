"""API contract conformance: every implemented endpoint must return the same structure as the
matching example in docs/api/examples/ (keys present, compatible types). Extra keys are allowed
(additive), and null is allowed wherever the example has a value (data not produced yet).

Endpoints whose processed data is missing on this machine are skipped, not failed.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from aquifer_pinn.api import store
from aquifer_pinn.api.main import app

EXAMPLES = Path(__file__).resolve().parents[2] / "docs" / "api" / "examples"
client = TestClient(app)


def conforms(resp, example, path="$") -> list[str]:
    errs = []
    if resp is None or example is None:
        return errs
    if isinstance(example, dict):
        if not isinstance(resp, dict):
            return [f"{path}: expected object, got {type(resp).__name__}"]
        for k, v in example.items():
            if k not in resp:
                # dict keyed by data values (e.g. model ids, lead times) — only check value shape
                if path.endswith(("metrics", "prob_by_lead", "losses", "weights", "skill_vs_persistence")):
                    continue
                errs.append(f"{path}.{k}: missing")
            else:
                errs += conforms(resp[k], v, f"{path}.{k}")
    elif isinstance(example, list):
        if not isinstance(resp, list):
            return [f"{path}: expected array, got {type(resp).__name__}"]
        if example and resp:
            errs += conforms(resp[0], example[0], f"{path}[0]")
    elif isinstance(example, bool):
        if not isinstance(resp, bool):
            errs.append(f"{path}: expected bool")
    elif isinstance(example, (int, float)):
        if not isinstance(resp, (int, float)) or isinstance(resp, bool):
            errs.append(f"{path}: expected number, got {type(resp).__name__}")
    elif isinstance(example, str) and not isinstance(resp, str):
        errs.append(f"{path}: expected string, got {type(resp).__name__}")
    return errs


def example(name: str):
    return json.loads((EXAMPLES / name).read_text(encoding="utf-8"))


def get_or_skip(url: str):
    r = client.get(url)
    if r.status_code == 404 and r.json()["error"]["code"] == "not_available":
        pytest.skip(f"{url}: {r.json()['error']['message']}")
    assert r.status_code == 200, r.text
    return r.json()


def test_health():
    r = client.get("/api/v1/health").json()
    assert r == {"status": "ok", "contract_version": store.CONTRACT_VERSION}
    assert example("meta.json")["contract_version"] == store.CONTRACT_VERSION


def test_meta_conforms():
    assert conforms(get_or_skip("/api/v1/meta"), example("meta.json")) == []


def test_benchmarks_conform():
    r = get_or_skip("/api/v1/benchmarks")
    assert conforms(r, example("benchmarks.json")) == []


def test_wells_conform_and_timeseries():
    r = get_or_skip("/api/v1/wells")
    assert conforms(r, example("wells.json")) == []
    assert len(r["features"]) > 0
    wid = r["features"][0]["properties"]["well_id"]
    ts = get_or_skip(f"/api/v1/wells/{wid}/timeseries?start=2013-01&end=2021-12")
    assert conforms(ts, example("well_timeseries.json")) == []
    assert ts["observed"] and all("2013-01" <= o["date"] <= "2021-12" for o in ts["observed"])


def test_mascons_conform():
    r = get_or_skip("/api/v1/mascons?date=2015-01")
    assert conforms(r, example("mascons.json")) == []


def test_run_losses_conform():
    resp = get_or_skip("/api/v1/runs")
    assert conforms(resp, example("runs.json")) == []
    runs = resp["runs"]
    with_losses = [x for x in runs if x["has_losses"]]
    if not with_losses:
        pytest.skip("no training runs on this machine")
    r = get_or_skip(f"/api/v1/runs/{with_losses[-1]['run_id']}/losses")
    assert conforms(r, example("run_losses.json")) == []


def test_error_shape():
    for url, status in [
        ("/api/v1/wells/NOPE/timeseries", 404),
        ("/api/v1/mascons?date=2015-13", 400),
        ("/api/v1/grid/not_a_var?date=2015-01", 400),
        ("/api/v1/forecast?issue_date=1990-01", 404),
        ("/api/v1/runs/..%2F..%2Fetc/losses", 404),
    ]:
        r = client.get(url)
        assert r.status_code == status, (url, r.status_code, r.text)
        assert set(r.json()["error"]) == {"code", "message"}


def test_conforms_catches_mismatch():
    assert conforms({"a": "x"}, {"a": 1, "b": 2}) == ["$.a: expected number, got str", "$.b: missing"]


def test_metrics_conform():
    r = get_or_skip("/api/v1/metrics?split=test")
    assert conforms(r, example("metrics.json")) == []
    assert {m["model"] for m in r["metrics"]} >= {"persistence", "climatology"}


def test_grid_conforms():
    r = get_or_skip("/api/v1/grid/gws_anomaly?date=2015-11")
    assert conforms(r, example("grid.json")) == []
    assert len(r["values"]) == r["nx"] * r["ny"]
    s = get_or_skip("/api/v1/grid/specific_yield?date=2015-11")
    finite = [v for v in s["values"] if v is not None]
    assert finite and 0.005 <= min(finite) and max(finite) <= 0.05


def test_grace_obs_grid_conforms():
    r = get_or_skip("/api/v1/grid/ggdi?date=2017-05&model=grace_obs")
    assert conforms(r, example("grid.json")) == []
    assert len(r["values"]) == r["nx"] * r["ny"] and r["model"] == "grace_obs"
    assert any(v is not None for v in r["values"]) and any(v is None for v in r["values"])
    # contract orientation: first row is the northernmost
    assert r["bbox"][3] > r["bbox"][1]


def test_forecast_and_alerts_conform():
    m = get_or_skip("/api/v1/meta")
    issue = m["forecast"]["latest_issue_date"]
    if issue is None:
        pytest.skip("no forecasts on this machine")
    for var in ("gws_anomaly", "ggdi"):
        r = get_or_skip(f"/api/v1/forecast?issue_date={issue}&lead=2&variable={var}")
        assert conforms(r, example("forecast.json")) == []
        n = r["nx"] * r["ny"]
        assert len(r["values"]) == len(r["lower"]) == len(r["upper"]) == len(r["exceedance_prob"]) == n
        for v, lo, hi, p in zip(r["values"], r["lower"], r["upper"], r["exceedance_prob"]):
            if v is not None:
                assert lo <= v <= hi and 0.0 <= p <= 1.0
    a = get_or_skip(f"/api/v1/drought/alerts?issue_date={issue}")
    assert conforms(a, example("drought_alerts.json")) == []
    p1 = [x["prob_by_lead"]["1"] for x in a["alerts"]]
    assert p1 == sorted(p1, reverse=True)


def test_grid_unavailable_message_names_all_models():
    r = client.get("/api/v1/grid/mass_balance_error?date=2017-05")
    assert r.status_code == 404 and r.json()["error"]["code"] == "not_available"
    assert r.json()["error"]["message"].startswith("no model provides 'mass_balance_error'")
