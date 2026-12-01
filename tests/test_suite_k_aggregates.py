"""
Suite K – Aggregate (state / mascon / basin / district) scoring.

Checks that reports/aggregate_scores.json (written by src/training/aggregate_eval.py) is reproducible from the stored predictions with an
independent recomputation, and that the R6 ensembles beat regional climatology at every aggregation level. Group counts are small
(1 state, 6 mascon regions, 5 basins, 15 districts), so no stronger claim is asserted.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from conftest import DATA_DIR, REPORTS_DIR, RESULTS_DIR, indep_nse, indep_rmse

REPORT = REPORTS_DIR / "aggregate_scores.json"
pytestmark = pytest.mark.benchmark


@pytest.fixture(scope="module")
def report():
    if not REPORT.exists():
        pytest.skip("reports/aggregate_scores.json missing (python src/training/aggregate_eval.py)")
    return json.load(open(REPORT))


def test_state_level_lstm_scores_reproduce_independently(report):
    w = pd.read_csv(DATA_DIR / "wells" / "wells_monthly.csv")
    te = w[w.split == "test"]
    p = pd.read_csv(RESULTS_DIR / "predictions_wells.csv")
    p = p[(p.model == "lstm") & (p.task == "simulation_ungauged")][["station_id", "month", "value"]]
    d = te.merge(p, on=["station_id", "month"])
    g = d.groupby("month").agg(obs=("dh_m", "mean"), pred=("value", "mean"), n=("station_id", "nunique"))
    g = g[g.n >= report["min_stations_per_cell"]]
    s = report["levels"]["state"]["scores"]["LSTM"]
    assert abs(indep_nse(g.obs.values, g.pred.values) - s["nse"]) < 1e-9
    assert abs(indep_rmse(g.obs.values, g.pred.values) - s["rmse"]) < 1e-9
    assert report["levels"]["state"]["info"]["n_cells"] == len(g)


def test_group_counts_are_reported_and_small(report):
    lv = report["levels"]
    assert lv["state"]["info"]["n_groups"] == 1
    assert lv["mascon_region"]["info"]["n_groups"] <= 6
    assert lv["basin"]["info"]["n_groups"] <= 8
    for name, v in lv.items():
        assert v["info"]["n_cells"] > 0 and np.isfinite(v["info"]["median_stations_per_cell"])


@pytest.mark.parametrize("level", ["state", "mascon_region", "basin", "district"])
def test_r6_ensembles_beat_regional_climatology_at_every_level(report, level):
    sc = report["levels"][level]["scores"]
    clim = sc["Climatology-regional"]["nse"]
    assert sc["R6 PDE+GRACE (ensemble)"]["nse"] > clim
    assert sc["R6 PDE-only (ensemble)"]["nse"] > clim
