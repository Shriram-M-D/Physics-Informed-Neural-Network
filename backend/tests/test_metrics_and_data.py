import numpy as np
import pandas as pd
import pytest
import xarray as xr

from aquifer_pinn.data.grace import identify_mascons, mascon_table, rebaseline
from aquifer_pinn.data.wells import (
    _normalise_columns,
    _parse_dates,
    anomaly,
    clean,
    drop_placeholder_dates,
    monthly,
    spatial_block_split,
)
from aquifer_pinn.evaluation import metrics as M


def test_metrics_hand_values():
    obs = np.array([1.0, 2.0, 3.0, 4.0])
    sim = np.array([1.0, 2.0, 3.0, 5.0])
    assert M.rmse(sim, obs) == pytest.approx(0.5)
    assert M.mae(sim, obs) == pytest.approx(0.25)
    assert M.nse(sim, obs) == pytest.approx(1 - 1 / 5.0)
    assert M.nse(obs, obs) == 1.0
    assert M.kge(obs, obs) == pytest.approx(1.0)
    assert M.nse(np.full(4, obs.mean()), obs) == pytest.approx(0.0)
    assert M.relative_l2(sim, obs) == pytest.approx(1 / np.sqrt(30))


def test_metrics_ignore_nan_pairs():
    assert M.rmse([1.0, np.nan, 3.0], [1.0, 2.0, np.nan]) == 0.0


def test_skill_and_reference_forecasts():
    y = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
    p = M.persistence_forecast(y)
    assert np.isnan(p[0]) and np.allclose(p[1:], y[:-1])
    assert M.skill_score(y, y, p) == 1.0
    assert M.skill_score(p, y, p) == pytest.approx(0.0)
    clim = M.climatology_forecast([1.0, 3.0, 5.0, 7.0], months=[1, 2, 1, 2])
    assert np.allclose(clim, [3.0, 5.0, 3.0, 5.0])
    assert M.interval_coverage([1, 2, 3], [0, 2.5, 2], [2, 3, 4]) == pytest.approx(2 / 3)


def test_identify_mascons_groups_identical_cells():
    t = 5
    a, b = np.arange(t, dtype=float), np.arange(t, dtype=float) * 2
    data = np.empty((2, 3, t))
    data[0, 0] = data[0, 1] = data[1, 0] = a
    data[0, 2] = data[1, 1] = data[1, 2] = b
    da = xr.DataArray(
        np.moveaxis(data, -1, 0),
        coords={"time": np.arange(t), "lat": [10.25, 10.75], "lon": [75.25, 75.75, 76.25]},
        dims=("time", "lat", "lon"),
    )
    lab = identify_mascons(da).values
    assert len(np.unique(lab)) == 2
    assert lab[0, 0] == lab[0, 1] == lab[1, 0] != lab[0, 2]

    times = pd.date_range("2010-01-15", periods=t, freq="MS") + pd.Timedelta(days=14)
    da = da.assign_coords(time=times)
    ds = xr.Dataset({"tws": da, "sigma": da * 0 + 20.0}).assign_coords(month=("time", times.strftime("%Y-%m")))
    mascons, series = mascon_table(ds, identify_mascons(da))
    assert "date" in series.columns
    assert set(mascons["n_cells"]) == {3}
    assert len(series) == 2 * t


def _wells_frame():
    dates = pd.date_range("2004-01-01", periods=36, freq="MS")
    rows = []
    for sid, lon, lat, depth in [("A", 75.1, 12.1, 10.0), ("B", 77.6, 15.6, 20.0)]:
        for i, d in enumerate(dates):
            rows.append((sid, sid, lat, lon, d, depth + np.sin(i / 12 * 2 * np.pi)))
    df = pd.DataFrame(rows, columns=["station_id", "station_name", "lat", "lon", "date", "dtw_mbgl"])
    df.loc[5, "dtw_mbgl"] = 150.0  # spike outlier at station A
    return df


def test_well_cleaning_removes_spike_and_keeps_rest():
    out = clean(_wells_frame(), min_obs=24)
    assert 150.0 not in out["dtw_mbgl"].values
    assert len(out) == 71


def test_well_anomaly_sign_and_baseline():
    mon = anomaly(monthly(clean(_wells_frame())), baseline=("2004-01", "2009-12"))
    a = mon[mon.station_id == "A"]
    assert abs(a["dh_m"].mean()) < 0.1  # anomaly about the baseline mean
    deeper = a.loc[a["dtw_mbgl"].idxmax()]
    assert deeper["dh_m"] < 0  # deeper water => negative head anomaly
    assert set(mon["baseline"]) == {"2004-01_2009-12"}


def test_spatial_split_keeps_blocks_together():
    st = pd.DataFrame({"station_id": list("abcd"), "lon": [75.1, 75.2, 77.6, 77.7], "lat": [12.1, 12.2, 15.6, 15.7]})
    split = spatial_block_split(st, block_deg=0.5, frac=(0.5, 0.0, 0.5))
    assert split["a"] == split["b"] and split["c"] == split["d"]


def test_cgwb_india_data_portal_format_maps_to_standard():
    raw = pd.DataFrame({
        "id": ["0"], "date": ["2015-05-14"], "state_name": ["Karnataka"], "state_code": ["29"],
        "district_name": ["Kolar"], "district_code": ["563"], "station_name": ["Mulbagal"],
        "latitude": ["13.16"], "longitude": ["78.39"], "basin": ["Pennar"], "sub_basin": ["Palar"],
        "source": ["CGWB"], "currentlevel": ["12.5"], "level_diff": ["1.2"],
    })
    df = _normalise_columns(raw)
    assert df.loc[0, "dtw_mbgl"] == "12.5" and df.loc[0, "district"] == "Kolar"
    assert df.loc[0, "station_id"] == "Mulbagal|13.16|78.39"


def test_iso_dates_never_read_day_first():
    d = _parse_dates(pd.Series(["2013-01-04", "2014-11-04", "14/05/2015"]))
    assert list(d.dt.month) == [1, 11, 5] and list(d.dt.day) == [4, 4, 14]


def test_placeholder_jan1_dropped_only_when_month_duplicated():
    df = pd.DataFrame({
        "station_id": ["A", "A", "B"],
        "date": pd.to_datetime(["2013-01-01", "2013-01-04", "2013-01-01"]),
        "dtw_mbgl": [8.0, 13.3, 5.0],
    })
    out = drop_placeholder_dates(df)
    assert list(out["dtw_mbgl"]) == [13.3, 5.0]  # B's lone Jan-1 record is kept


def test_grace_rebaseline_zero_mean_over_baseline():
    s = pd.DataFrame({"mascon_id": [1] * 4, "month": ["2012-12", "2013-01", "2019-12", "2020-01"],
                      "tws_mm": [5.0, 10.0, 20.0, 40.0], "sigma_mm": 20.0})
    out = rebaseline(s, ("2013-01", "2019-12"))
    assert list(out["tws_mm"]) == [-10.0, -5.0, 5.0, 25.0]


def test_dem_tile_names_and_bbox_coverage():
    from aquifer_pinn.data.dem import tile_name, tiles_for_bbox

    assert tile_name(12, 75) == "Copernicus_DSM_COG_30_N12_00_E075_00_DEM"
    assert tile_name(-3, -60) == "Copernicus_DSM_COG_30_S03_00_W060_00_DEM"
    tiles = tiles_for_bbox((74.5, 11.2, 76.1, 12.9))
    assert set(tiles) == {(11, 74), (11, 75), (11, 76), (12, 74), (12, 75), (12, 76)}
