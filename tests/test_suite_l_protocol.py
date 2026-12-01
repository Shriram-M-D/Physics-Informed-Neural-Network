"""
Suite L – Shared evaluation protocol (experiments 1-3): format, leakage and reference reproduction.

  * the prediction files follow backend/results/predictions_wells.csv (station_id, month, model, value, task) and cover every test row
  * the validation file (the only place blend weights are fitted) contains validation wells only; the test file contains test wells only
  * the scorer reproduces the plan's published references: stored LSTM district/basin/state = 0.18 / 0.17 / 0.86, XGBoost 0.17 / 0.11 / 0.81,
    basin same-month mean pooled NSE ~ 0.17, tree ensemble ~ 0.225
  * mascon assignment is the 0.5-degree GRACE-cell rule (only mascons 2,3,5,6,8,9 are scored)
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from conftest import DATA_DIR, PROJECT_ROOT, REPORTS_DIR, RESULTS_DIR

TEST_FILE = RESULTS_DIR / "predictions_wells_v2.csv"
VAL_FILE = RESULTS_DIR / "predictions_wells_v2_val.csv"
pytestmark = pytest.mark.benchmark


@pytest.fixture(scope="module")
def files():
    if not (TEST_FILE.exists() and VAL_FILE.exists()):
        pytest.skip("run src/training/build_members.py first")
    return pd.read_csv(TEST_FILE), pd.read_csv(VAL_FILE)


@pytest.fixture(scope="module")
def wells():
    return pd.read_csv(DATA_DIR / "wells" / "wells_monthly.csv")


def test_format_and_split_separation(files, wells):
    test, val = files
    assert list(test.columns) == ["station_id", "month", "model", "value", "task"]
    assert list(val.columns) == list(test.columns)
    test_st, val_st = set(wells[wells.split == "test"].station_id), set(wells[wells.split == "val"].station_id)
    stored = test.model.str.endswith("_stored")
    assert set(test[~stored].station_id) <= test_st
    assert set(val.station_id) <= val_st
    assert not (set(test.station_id) & val_st)
    assert not test.value.isna().any() and not val.value.isna().any()


def test_every_member_covers_all_test_rows(files, wells):
    test, _ = files
    n = int((wells.split == "test").sum())
    for m in ("pinn_pdeonly_ens", "trees_ens", "lstm_ens", "basin_month_ens", "lstm_stored"):
        assert (test.model == m).sum() == n, m


def test_plan_reference_values_reproduce():
    from training.protocol_eval import build_frames, score_frame
    frames, meta = build_frames(TEST_FILE, ["lstm_stored", "xgboost_sim_stored", "basin_month_ens", "trees_ens"])
    s = {k: score_frame(v) for k, v in frames.items()}
    assert abs(s["lstm_stored"]["agg_district_min1"] - 0.183) < 0.002
    assert abs(s["lstm_stored"]["agg_basin_min1"] - 0.173) < 0.002
    assert abs(s["lstm_stored"]["agg_state_min1"] - 0.865) < 0.002
    assert abs(s["xgboost_sim_stored"]["agg_district_min1"] - 0.166) < 0.002
    assert abs(s["xgboost_sim_stored"]["agg_basin_min1"] - 0.111) < 0.002
    assert abs(s["xgboost_sim_stored"]["agg_state_min1"] - 0.806) < 0.002
    assert abs(s["basin_month_ens"]["pooled_nse"] - 0.168) < 0.005
    assert abs(s["trees_ens"]["pooled_nse"] - 0.225) < 0.01
    assert s["lstm_stored"]["agg_state_min1_cells"] == 33


def test_mascon_assignment_rule_only_valid_mascons():
    from training.protocol_eval import build_frames
    _, meta = build_frames(TEST_FILE, ["lstm_stored"])
    ids = set(meta.mascon.dropna())
    assert ids <= {"M2", "M3", "M5", "M6", "M8", "M9"}
    assert meta.mascon.notna().sum() > 150
