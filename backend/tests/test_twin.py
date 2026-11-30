import numpy as np
import pandas as pd

from aquifer_pinn.data import twin as TW
from aquifer_pinn.data.assemble import month_mid_days

LON, LAT = np.meshgrid(np.linspace(74.0, 78.6, 47), np.linspace(11.5, 18.5, 71))


def test_truth_fields_inside_pinn_bounds():
    sy, cr, cp = TW.sy_true(LON, LAT), TW.cr_true(LON, LAT), TW.cp_true_mm_yr(LON, LAT)
    assert 0.005 < sy.min() and sy.max() < 0.05          # sy_range in configs/pinn_inverse_v*.yaml
    assert 0.0 < cr.min() and cr.max() < 0.2             # cr_max
    assert 40 < cp.min() and cp.max() < 400 and cp.std() > 20  # a spatial pattern to recover


def test_pumping_profile_normalised_and_low_in_monsoon():
    months = pd.period_range("2013-01", "2019-12", freq="M").strftime("%Y-%m").tolist()
    base = month_mid_days(months)
    rel = TW.relative_profile_true(base, base)
    assert abs(rel.mean() - 1) < 1e-9
    jjas = np.isin([int(m[5:]) for m in months], [6, 7, 8, 9])
    assert rel[jjas].mean() < 0.5
    assert rel[~jjas].max() > 1.5


def test_score_baselines_are_consistent():
    t = np.array([1.0, 2.0, 3.0])
    assert TW._rel_l2(t, t) == 0 and abs(TW._corr(t, 2 * t) - 1) < 1e-12
