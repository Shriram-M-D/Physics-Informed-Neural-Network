import numpy as np
import pandas as pd
import torch
import xarray as xr

from aquifer_pinn.data.gws import anomaly_by_group, cell_to_mascon, mascon_mean
from aquifer_pinn.physics.grace_operator import MasconOperator, grace_loss

# two mascons on a 2 x 2 GRACE grid (0.5°): left column = 0, right column = 1
LABELS = xr.DataArray([[0, 1], [0, 1]], coords={"lat": [10.25, 10.75], "lon": [75.25, 75.75]}, dims=("lat", "lon"))


def test_cell_to_mascon_lookup_and_outside():
    m = cell_to_mascon(np.array([10.1, 10.9, 10.6, 12.0]), np.array([75.1, 75.9, 75.4, 75.1]), LABELS)
    assert list(m) == [0, 1, 0, -1]


def test_mascon_mean_skips_nan_cells():
    lat, lon = np.array([10.15, 10.65]), np.array([75.15, 75.85])
    data = np.array([[[1.0, 10.0], [3.0, np.nan]]])  # (time, lat, lon)
    da = xr.DataArray(data, coords={"time": pd.to_datetime(["2015-01-01"]), "lat": lat, "lon": lon}, dims=("time", "lat", "lon"))
    out = mascon_mean(da, LABELS).set_index("mascon_id")["value"]
    w = np.cos(np.deg2rad(lat))
    assert np.isclose(out[0], (1 * w[0] + 3 * w[1]) / w.sum())
    assert np.isclose(out[1], 10.0)


def test_anomaly_by_group():
    df = pd.DataFrame({"mascon_id": [0, 0, 1, 1], "month": ["2013-01", "2020-01", "2013-01", "2020-01"], "v": [1.0, 4.0, 5.0, 5.0]})
    assert list(anomaly_by_group(df, "v", ("2013-01", "2019-12"))) == [0.0, 3.0, 0.0, 0.0]


def test_operator_constant_field_and_gradients():
    lat = np.repeat(np.linspace(10.05, 10.95, 10), 10)
    lon = np.tile(np.linspace(75.05, 75.95, 10), 10)
    op = MasconOperator(lat, lon, LABELS)
    assert op.mascon_ids == [0, 1] and list(op.n_points) == [50, 50]
    f = torch.full((100,), 7.0, requires_grad=True)
    out = op(f)
    assert torch.allclose(out, torch.tensor([7.0, 7.0]))
    grace_loss(out, torch.tensor([6.0, float("nan")]), torch.tensor([2.0, 2.0])).backward()
    assert f.grad is not None and torch.isfinite(f.grad).all()
    assert torch.allclose(f.grad[torch.tensor(lon) > 75.5], torch.zeros(50))  # NaN obs -> no gradient
