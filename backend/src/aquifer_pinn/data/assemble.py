"""Assemble real observations into nondimensional tensors for the regional aquifer PINN.

Inputs (all produced by the data pipeline):
  data/processed/wells/wells_monthly.csv       head anomalies dh_m (2013–2019 baseline), split
  data/processed/gws/mascon_gws_<region>.csv   GRACE ΔGWS per mascon (same baseline) and σ
  data/processed/grace/grace_<region>.nc       mascon labels on the 0.5° grid
  data/processed/era5land/era5land_<region>.nc monthly P and ET → recharge driver f_R = max(P−ET, 0)

Coordinates: local metres around the region centre (equirectangular), then x̂, ŷ, t̂ ∈ [−1, 1].
Time: days since 2013-01-01; observations are placed at mid-month.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import torch
import xarray as xr

from aquifer_pinn.config import ANOMALY_BASELINE, KARNATAKA, PROCESSED_DIR, Region
from aquifer_pinn.physics.boussinesq import Scales
from aquifer_pinn.physics.grace_operator import MasconOperator

M_PER_DEG_LAT = 110_570.0
EPOCH = pd.Timestamp("2013-01-01")


def month_mid_days(months) -> np.ndarray:
    """'YYYY-MM' -> days since EPOCH at the 15th of the month."""
    d = pd.to_datetime(pd.Series(months) + "-15")
    return ((d - EPOCH).dt.days).to_numpy(float)


@dataclass
class Geo:
    lon_c: float
    lat_c: float
    Lx: float
    Ly: float
    t_c: float
    tau: float

    @property
    def m_per_deg_lon(self) -> float:
        return 111_320.0 * np.cos(np.deg2rad(self.lat_c))

    def to_hat(self, lon, lat, t_days) -> np.ndarray:
        x = (np.asarray(lon) - self.lon_c) * self.m_per_deg_lon / self.Lx
        y = (np.asarray(lat) - self.lat_c) * M_PER_DEG_LAT / self.Ly
        t = (np.asarray(t_days) - self.t_c) / self.tau
        return np.stack([x, y, t], -1).astype(np.float32)

    def t_hat(self, t_days) -> np.ndarray:
        return ((np.asarray(t_days, float) - self.t_c) / self.tau).astype(np.float32)


@dataclass
class RegionalData:
    geo: Geo
    scales: Scales
    wells: dict[str, dict[str, torch.Tensor]]      # split -> {xyt, dh, station_idx}, plus "frames"
    well_frames: dict[str, pd.DataFrame]
    grace_months: list[str]
    grace_t: torch.Tensor                          # (n_months,) t̂
    grace_obs: torch.Tensor                        # (n_months, n_mascons) mm, NaN = missing
    grace_sigma: torch.Tensor
    grace_xy: torch.Tensor                         # (n_pts, 2) x̂ŷ of operator points
    operator: MasconOperator
    forcing_fr: torch.Tensor                       # (n_months_forcing, ny, nx) recharge-driver anomaly [m/day]
    forcing_months: list[str]
    forcing_lat: np.ndarray
    forcing_lon: np.ndarray
    land_xy: np.ndarray                            # (n_land, 2) lon/lat of ERA5 land cells
    baseline_t: torch.Tensor                       # t̂ of baseline months (for ḡ)
    meta: dict = field(default_factory=dict)

    # -------- forcing lookup at arbitrary (x̂, ŷ, t̂)
    def lookup_fr(self, xyt: torch.Tensor) -> torch.Tensor:
        g = self.geo
        lon = xyt[:, 0] * g.Lx / g.m_per_deg_lon + g.lon_c
        lat = xyt[:, 1] * g.Ly / M_PER_DEG_LAT + g.lat_c
        days = xyt[:, 2] * g.tau + g.t_c
        dates = EPOCH + pd.to_timedelta(days.detach().cpu().numpy(), unit="D")
        k = (dates.year - int(self.forcing_months[0][:4])) * 12 + dates.month - int(self.forcing_months[0][5:7])
        k = torch.as_tensor(np.clip(k, 0, len(self.forcing_months) - 1), device=xyt.device)
        dlat = self.forcing_lat[1] - self.forcing_lat[0]
        dlon = self.forcing_lon[1] - self.forcing_lon[0]
        j = torch.round((lat - self.forcing_lat[0]) / dlat).long().clamp(0, len(self.forcing_lat) - 1)
        i = torch.round((lon - self.forcing_lon[0]) / dlon).long().clamp(0, len(self.forcing_lon) - 1)
        return self.forcing_fr[k, j, i][:, None]

    def sample_collocation(self, n: int, rng: np.random.Generator, device) -> torch.Tensor:
        """Land points (ERA5 cells, jittered within the cell) × uniform time over the period."""
        idx = rng.integers(0, len(self.land_xy), n)
        lon = self.land_xy[idx, 0] + rng.uniform(-0.05, 0.05, n)
        lat = self.land_xy[idx, 1] + rng.uniform(-0.05, 0.05, n)
        t = rng.uniform(self.meta["t_start"], self.meta["t_end"], n)
        return torch.tensor(self.geo.to_hat(lon, lat, t), device=device, requires_grad=True)


def build(region: Region = KARNATAKA, period=("2013-01", "2022-04"), min_mascon_cells: int = 12,
          min_tws_std_mm: float = 50.0,
          operator_res: float = 0.25, s_h: float = 3.0, S_ref: float = 0.02, device="cpu") -> RegionalData:
    w, s, e, n = region.padded_bbox
    t_start, t_end = month_mid_days([period[0]])[0] - 14, month_mid_days([period[1]])[0] + 15
    geo = Geo(lon_c=(w + e) / 2, lat_c=(s + n) / 2,
              Lx=(e - w) / 2 * 111_320.0 * np.cos(np.deg2rad((s + n) / 2)), Ly=(n - s) / 2 * M_PER_DEG_LAT,
              t_c=(t_start + t_end) / 2, tau=(t_end - t_start) / 2)
    sc = Scales(Lx=geo.Lx, Ly=geo.Ly, tau=geo.tau, s_h=s_h, S_ref=S_ref)
    def T(a):  # copy: pandas 3 copy-on-write arrays are read-only
        return torch.tensor(np.array(a, dtype=np.float32), device=device)

    # ---- wells
    wm = pd.read_csv(PROCESSED_DIR / "wells" / "wells_monthly.csv")
    wm = wm[(wm.month >= period[0]) & (wm.month <= period[1])].reset_index(drop=True)
    wells, frames = {}, {}
    for split in ("train", "val", "test"):
        f = wm[wm.split == split].reset_index(drop=True)
        frames[split] = f
        wells[split] = {"xyt": T(geo.to_hat(f.lon, f.lat, month_mid_days(f.month))), "dh": T(f.dh_m.to_numpy()[:, None])}

    # ---- GRACE ΔGWS (soil moisture removed) and operator
    labels = xr.open_dataset(PROCESSED_DIR / "grace" / f"grace_{region.id}.nc")["mascon"].load()
    gws = pd.read_csv(PROCESSED_DIR / "gws" / f"mascon_gws_{region.id}.csv")
    gws = gws[(gws.month >= period[0]) & (gws.month <= period[1])]
    era = xr.open_dataset(PROCESSED_DIR / "era5land" / f"era5land_{region.id}.nc").load()
    land = np.isfinite(era["precip"].isel(time=0).values)

    lon_g = np.arange(w + operator_res / 2, e, operator_res)
    lat_g = np.arange(s + operator_res / 2, n, operator_res)
    LON, LAT = np.meshgrid(lon_g, lat_g)
    # keep operator points on ERA5 land
    jj = np.abs(era.lat.values[None, :] - LAT.ravel()[:, None]).argmin(1)
    ii = np.abs(era.lon.values[None, :] - LON.ravel()[:, None]).argmin(1)
    on_land = land[jj, ii]
    plon, plat = LON.ravel()[on_land], LAT.ravel()[on_land]
    # mascons with enough 0.5° cells in the padded box (drops CRI coastline slivers and edge cuts)
    from aquifer_pinn.data.gws import cell_to_mascon
    counts = pd.Series(labels.values.ravel()).value_counts()
    has_pts = set(np.unique(cell_to_mascon(plat, plon, labels)))
    # ...and coastal mascons whose CRI-filtered TWS barely varies (ocean-dominated): subtracting
    # ERA5 land soil moisture from them would manufacture a spurious groundwater signal
    tws_std = gws.groupby("mascon_id")["tws_mm"].std()
    keep_ids = sorted(int(m) for m, c in counts.items() if m >= 0 and c >= min_mascon_cells and m in has_pts
                      and tws_std.get(m, 0.0) >= min_tws_std_mm)
    op = MasconOperator(plat, plon, labels, mascon_ids=keep_ids).to(device)

    g = gws.groupby(["month", "mascon_id"]).agg(gws=("gws_mm", "mean"), sigma=("sigma_mm", "mean")).reset_index()
    months = sorted(g.month.unique())
    obs = g.pivot(index="month", columns="mascon_id", values="gws").reindex(index=months, columns=op.mascon_ids)
    sig = g.pivot(index="month", columns="mascon_id", values="sigma").reindex(index=months, columns=op.mascon_ids)
    xy_hat = geo.to_hat(plon, plat, np.zeros_like(plon))[:, :2]

    # ---- recharge driver f_R = max(P − ET, 0) [m/day], as anomaly vs baseline mean per cell
    days = pd.to_datetime(era.time.values).days_in_month.to_numpy()[:, None, None]
    fr = np.clip(era["precip"].values - era["et"].values, 0, None) / 1000.0 / days
    fmonths = list(pd.to_datetime(era.time.values).strftime("%Y-%m"))
    fm = np.array(fmonths)
    base = (fm >= ANOMALY_BASELINE[0]) & (fm <= ANOMALY_BASELINE[1])
    fr_base = np.where(np.isfinite(fr[base]).any(0), np.nanmean(np.where(np.isfinite(fr[base]), fr[base], 0), 0), 0.0)
    fr_anom = np.nan_to_num(fr - fr_base[None], nan=0.0)  # ocean cells (NaN in ERA5-Land) -> 0
    lat2, lon2 = np.meshgrid(era.lat.values, era.lon.values, indexing="ij")
    land_xy = np.stack([lon2[land], lat2[land]], 1)

    base_months = [m for m in fmonths if ANOMALY_BASELINE[0] <= m <= ANOMALY_BASELINE[1]]
    return RegionalData(
        geo=geo, scales=sc, wells=wells, well_frames=frames,
        grace_months=months, grace_t=T(geo.t_hat(month_mid_days(months))),
        grace_obs=T(obs.to_numpy()), grace_sigma=T(sig.to_numpy()), grace_xy=T(xy_hat), operator=op,
        forcing_fr=T(fr_anom), forcing_months=fmonths, forcing_lat=era.lat.values, forcing_lon=era.lon.values,
        land_xy=land_xy, baseline_t=T(geo.t_hat(month_mid_days(base_months))),
        meta={"t_start": t_start, "t_end": t_end, "period": period, "mascons": op.mascon_ids,
              "n_operator_points": int(len(plon)), "n_wells": {k: int(len(v)) for k, v in frames.items()},
              "n_grace_months": len(months)},
    )
