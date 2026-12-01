"""
Data loader for Karnataka Groundwater PINN project.
Loads wells_monthly.csv + GRACE mascon series + DEM into normalized tensors.
"""

import numpy as np
import pandas as pd
import xarray as xr
import torch
from pathlib import Path
from typing import Tuple, Dict, Optional

# ── Paths ────────────────────────────────────────────────────────────────────
ROOT = Path(__file__).parent.parent.parent / "backend" / "data" / "processed"
WELLS_CSV   = ROOT / "wells"  / "wells_monthly.csv"
STATIONS_CSV= ROOT / "wells"  / "stations.csv"
GRACE_CSV   = ROOT / "grace"  / "mascon_series_karnataka.csv"
GWS_CSV     = ROOT / "gws"    / "mascon_gws_karnataka.csv"
MASCONS_CSV = ROOT / "grace"  / "mascons_karnataka.csv"
DEM_NC      = ROOT / "dem"    / "dem_karnataka_005deg.nc"

# Mascons that pass QA (≥12 cells, ≥50 mm std)
VALID_MASCONS = [2, 3, 5, 6, 8, 9]

# Period
T_START_STR = "2013-01"
T_END_STR   = "2022-04"

# ── Time helpers ─────────────────────────────────────────────────────────────
def month_to_day(month_str: str, ref: str = T_START_STR) -> float:
    """Convert 'YYYY-MM' string to days since ref month (1st of month)."""
    ref_dt  = pd.Timestamp(ref + "-01")
    this_dt = pd.Timestamp(month_str + "-01")
    return float((this_dt - ref_dt).days)


# ── Main loader ───────────────────────────────────────────────────────────────
class GroundwaterDataset:
    """
    Loads and normalises all data for the PINN project.

    After construction:
      self.wells_train / val / test  — dicts with keys:
        'lat', 'lon', 't', 'head_m', 'head_norm', 'station_id'
        all as np.ndarray of shape (N,)
      self.grace  — dict per mascon_id with keys: 't', 'tws_mm', 'sigma_mm'
      self.mascon_meta — DataFrame with mascon centroids
      self.norm   — normalization stats dict
    """

    def __init__(self, device: str = "cpu"):
        self.device = device
        self._load_wells()
        self._load_grace()
        self._compute_norm()
        self._normalize()
        self._build_station_index()

    # ── load ──────────────────────────────────────────────────────────────────
    def _load_wells(self):
        df = pd.read_csv(WELLS_CSV)
        # Convert month to days since T_START
        df["t_days"] = df["month"].apply(month_to_day)

        # Normalize lat/lon to [0,1] over Karnataka bounding box
        lat_min, lat_max = 11.5, 18.5
        lon_min, lon_max = 73.8, 78.6
        df["lat_n"] = (df["lat"] - lat_min) / (lat_max - lat_min)
        df["lon_n"] = (df["lon"] - lon_min) / (lon_max - lon_min)

        self._df = df
        for split in ("train", "val", "test"):
            sub = df[df["split"] == split].reset_index(drop=True)
            setattr(self, f"wells_{split}", {
                "lat":        sub["lat"].values,
                "lon":        sub["lon"].values,
                "lat_n":      sub["lat_n"].values,
                "lon_n":      sub["lon_n"].values,
                "t_days":     sub["t_days"].values,
                "head_m":     sub["head_m"].values,
                "dh_m":       sub["dh_m"].values,            # anomaly vs station 2013-01..2019-12 baseline
                "ground_elev_m": sub["ground_elev_m"].values,
                "basin":      sub["basin"].values,
                "station_id": sub["station_id"].values,
                "month":      sub["month"].values,
            })

        self.lat_min, self.lat_max = lat_min, lat_max
        self.lon_min, self.lon_max = lon_min, lon_max
        self.t_max = df["t_days"].max()   # 3406 days

    def _load_grace(self):
        grace = pd.read_csv(GRACE_CSV)
        grace["t_days"] = grace["month"].apply(month_to_day)
        grace = grace[grace["mascon_id"].isin(VALID_MASCONS)].copy()
        grace = grace[(grace["month"] >= T_START_STR) & (grace["month"] <= T_END_STR)]

        mascons = pd.read_csv(MASCONS_CSV)
        self.mascon_meta = mascons[mascons["mascon_id"].isin(VALID_MASCONS)].set_index("mascon_id")

        self.grace = {}
        for mid in VALID_MASCONS:
            sub = grace[grace["mascon_id"] == mid].sort_values("t_days").reset_index(drop=True)
            self.grace[mid] = {
                "t_days":   sub["t_days"].values,
                "tws_mm":   sub["tws_mm"].values,
                "sigma_mm": sub["sigma_mm"].values,
            }

    # ── normalisation ─────────────────────────────────────────────────────────
    def _compute_norm(self):
        h = self.wells_train["head_m"]
        self.norm = {
            "head_mean": float(h.mean()),
            "head_std":  float(h.std()),
            "t_scale":   float(self.t_max),  # days → [0,1]
        }
        dh = self.wells_train["dh_m"]
        self.norm["dh_mean"] = float(dh.mean())
        self.norm["dh_std"]  = float(dh.std())
        # GRACE normalization per mascon
        for mid in VALID_MASCONS:
            tws = self.grace[mid]["tws_mm"]
            self.norm[f"tws_mean_{mid}"] = float(tws.mean())
            self.norm[f"tws_std_{mid}"]  = max(float(tws.std()), 1.0)

    def _normalize(self):
        for split in ("train", "val", "test"):
            w = getattr(self, f"wells_{split}")
            w["head_norm"] = (w["head_m"] - self.norm["head_mean"]) / self.norm["head_std"]
            w["t_norm"]    = w["t_days"] / self.norm["t_scale"]
            w["dh_norm"]   = (w["dh_m"] - self.norm["dh_mean"]) / self.norm["dh_std"]

        for mid in VALID_MASCONS:
            g = self.grace[mid]
            m = self.norm[f"tws_mean_{mid}"]
            s = self.norm[f"tws_std_{mid}"]
            g["tws_norm"] = (g["tws_mm"] - m) / s
            g["t_norm"]   = g["t_days"] / self.norm["t_scale"]

    def _build_station_index(self):
        """Build a global station_id → integer index map across all splits."""
        all_ids = sorted(set(
            sid
            for split in ("train", "val", "test")
            for sid in getattr(self, f"wells_{split}")["station_id"]
        ))
        self.station_to_idx = {sid: i for i, sid in enumerate(all_ids)}
        self.n_stations = len(self.station_to_idx)   # 1542
        for split in ("train", "val", "test"):
            w = getattr(self, f"wells_{split}")
            w["station_idx"] = np.array(
                [self.station_to_idx[s] for s in w["station_id"]], dtype=np.int64
            )

    # ── tensor helpers ────────────────────────────────────────────────────────
    def get_well_tensors(self, split: str, device: Optional[str] = None) -> Dict[str, torch.Tensor]:
        """Return well data for the given split as PyTorch tensors."""
        d = device or self.device
        w = getattr(self, f"wells_{split}")
        return {
            "lat_n":       torch.tensor(w["lat_n"],       dtype=torch.float32, device=d),
            "lon_n":       torch.tensor(w["lon_n"],       dtype=torch.float32, device=d),
            "t_norm":      torch.tensor(w["t_norm"],      dtype=torch.float32, device=d),
            "head_norm":   torch.tensor(w["head_norm"],   dtype=torch.float32, device=d),
            "head_m":      torch.tensor(w["head_m"],      dtype=torch.float32, device=d),
            "dh_m":        torch.tensor(w["dh_m"],        dtype=torch.float32, device=d),
            "dh_norm":     torch.tensor(w["dh_norm"],     dtype=torch.float32, device=d),
            "station_idx": torch.tensor(w["station_idx"], dtype=torch.long,    device=d),
        }

    def get_grace_tensor(self, device: Optional[str] = None) -> torch.Tensor:
        """
        Returns a stacked GRACE input tensor of shape (n_months, n_mascons)
        where each column is the normalised TWS of one mascon,
        linearly interpolated onto a common time grid.
        """
        d = device or self.device
        # Common time grid: all training GRACE months
        all_t = sorted(set(
            t for mid in VALID_MASCONS for t in self.grace[mid]["t_norm"]
        ))
        all_t = np.array(all_t)

        cols = []
        for mid in VALID_MASCONS:
            g = self.grace[mid]
            interp = np.interp(all_t, g["t_norm"], g["tws_norm"])
            cols.append(interp)

        # shape: (n_months, n_mascons)
        stacked = np.stack(cols, axis=-1)
        return torch.tensor(stacked, dtype=torch.float32, device=d), torch.tensor(all_t, dtype=torch.float32, device=d)

    def sample_collocation(self, n: int, device: Optional[str] = None) -> Dict[str, torch.Tensor]:
        """
        Random collocation points inside Karnataka × [0, t_max].
        Returns normalised (lat_n, lon_n, t_norm) for PDE residual evaluation.
        """
        d = device or self.device
        rng = np.random.default_rng()
        lat_n = rng.uniform(0, 1, n).astype(np.float32)
        lon_n = rng.uniform(0, 1, n).astype(np.float32)
        t_n   = rng.uniform(0, 1, n).astype(np.float32)
        return {
            "lat_n": torch.tensor(lat_n, device=d),
            "lon_n": torch.tensor(lon_n, device=d),
            "t_norm": torch.tensor(t_n,  device=d),
        }

    # ── R6 additions: physical geometry, DEM, GRACE-GWS, masked collocation ──
    @property
    def lat_span_m(self) -> float:
        return (self.lat_max - self.lat_min) * 111_195.0

    @property
    def lon_span_m(self) -> float:
        """Zonal extent in metres at the domain-mean latitude (metric factor cos(phi))."""
        lat0 = 0.5 * (self.lat_min + self.lat_max)
        return (self.lon_max - self.lon_min) * 111_195.0 * float(np.cos(np.radians(lat0)))

    def get_gws_tensor(self, device: Optional[str] = None):
        """GRACE-derived groundwater-storage anomaly [m of water] per valid mascon on the
        same time grid as get_grace_tensor(); baseline = 2013-01..2019-12 (same as dh_m).
        Returns (gws_m[n_months, n_mascons], sigma_m[n_months, n_mascons])."""
        d = device or self.device
        g = pd.read_csv(GWS_CSV)
        g = g[g["mascon_id"].isin(VALID_MASCONS) & (g["month"] >= T_START_STR) & (g["month"] <= T_END_STR)].copy()
        g["t_norm"] = g["month"].apply(month_to_day) / self.norm["t_scale"]
        _, t_grid = self.get_grace_tensor("cpu")
        t_grid = t_grid.numpy()
        gm, sm = [], []
        for mid in VALID_MASCONS:
            sub = g[g["mascon_id"] == mid].sort_values("t_norm")
            gm.append(np.interp(t_grid, sub["t_norm"].values, sub["gws_mm"].values) / 1000.0)
            sm.append(np.interp(t_grid, sub["t_norm"].values, sub["sigma_mm"].values) / 1000.0)
        return (torch.tensor(np.stack(gm, -1), dtype=torch.float32, device=d),
                torch.tensor(np.stack(sm, -1), dtype=torch.float32, device=d))

    def domain_mask_fn(self, radius_deg: float = 0.5):
        """Boolean function(lat, lon) -> inside-domain mask, defined from TRAIN station
        coordinates only (no val/test coordinates are used)."""
        from scipy.spatial import cKDTree
        tw = self.wells_train
        pts = np.unique(np.c_[tw["lat"], tw["lon"]], axis=0)
        tree = cKDTree(pts)
        def fn(lat, lon):
            dist, _ = tree.query(np.c_[lat, lon])
            return dist <= radius_deg
        return fn

    def get_mascon_grid(self, device: Optional[str] = None, step_deg: float = 0.1):
        """Points inside each valid GRACE mascon box AND inside the (train-station) domain.
        Returns dict(lat_n, lon_n, mascon_idx[0..5], counts)."""
        d = device or self.device
        mm = self.mascon_meta
        inside = self.domain_mask_fn(0.5)
        lats, lons, idx = [], [], []
        for k, mid in enumerate(VALID_MASCONS):
            r = mm.loc[mid]
            la = np.arange(max(r["lat_min"], self.lat_min) + step_deg / 2, min(r["lat_max"], self.lat_max), step_deg)
            lo = np.arange(max(r["lon_min"], self.lon_min) + step_deg / 2, min(r["lon_max"], self.lon_max), step_deg)
            LA, LO = np.meshgrid(la, lo, indexing="ij")
            LA, LO = LA.ravel(), LO.ravel()
            m = inside(LA, LO)
            lats.append(LA[m]); lons.append(LO[m]); idx.append(np.full(int(m.sum()), k))
        lat = np.concatenate(lats); lon = np.concatenate(lons); mi = np.concatenate(idx)
        return {
            "lat_n": torch.tensor((lat - self.lat_min) / (self.lat_max - self.lat_min), dtype=torch.float32, device=d),
            "lon_n": torch.tensor((lon - self.lon_min) / (self.lon_max - self.lon_min), dtype=torch.float32, device=d),
            "mascon_idx": torch.tensor(mi, dtype=torch.long, device=d),
            "counts": [int((mi == k).sum()) for k in range(len(VALID_MASCONS))],
        }

    def get_dem_features(self):
        """Elevation [m], slope [m/km] and 5x5 local relief [m] on the 0.05-deg DEM grid
        (read-only use of backend/data). Returns dict of numpy arrays + lat/lon axes."""
        ds = xr.open_dataset(DEM_NC)
        elev = ds["elevation"].values.astype(np.float64)
        lat = ds["lat"].values; lon = ds["lon"].values
        ds.close()
        elev = np.nan_to_num(elev, nan=np.nanmean(elev))
        dy = 0.05 * 111.195; dx = 0.05 * 111.195 * np.cos(np.radians(15.0))
        gy, gx = np.gradient(elev, dy, dx)
        slope = np.hypot(gx, gy)
        from scipy.ndimage import generic_filter
        relief = generic_filter(elev, np.std, size=5, mode="nearest")
        return {"lat": lat, "lon": lon, "elev": elev, "slope": slope, "relief": relief}

    def sample_collocation_masked(self, n: int, device: Optional[str] = None) -> Dict[str, torch.Tensor]:
        """Collocation points uniform in time and in the train-station domain (not the whole
        bounding box, where the field is unconstrained by data)."""
        d = device or self.device
        inside = self.domain_mask_fn(0.5)
        rng = np.random.default_rng()
        lat = np.empty(0); lon = np.empty(0)
        while lat.size < n:
            la = rng.uniform(self.lat_min, self.lat_max, 4 * n)
            lo = rng.uniform(self.lon_min, self.lon_max, 4 * n)
            m = inside(la, lo)
            lat = np.concatenate([lat, la[m]]); lon = np.concatenate([lon, lo[m]])
        lat, lon = lat[:n], lon[:n]
        return {
            "lat_n": torch.tensor((lat - self.lat_min) / (self.lat_max - self.lat_min), dtype=torch.float32, device=d),
            "lon_n": torch.tensor((lon - self.lon_min) / (self.lon_max - self.lon_min), dtype=torch.float32, device=d),
            "t_norm": torch.tensor(rng.uniform(0, 1, n), dtype=torch.float32, device=d),
        }

    def get_rows(self, mask_fn, norm=None):
        """Rows of wells_monthly (ALL splits) selected by mask_fn(df)->bool array, in the same dict layout as
        wells_<split>. Used by the forecast mode (gauged stations, time-based split). `norm` = (dh_mean, dh_std)."""
        df = self._df[mask_fn(self._df)].reset_index(drop=True)
        mean, std = norm if norm is not None else (self.norm["dh_mean"], self.norm["dh_std"])
        return {
            "lat": df["lat"].values, "lon": df["lon"].values,
            "lat_n": df["lat_n"].values, "lon_n": df["lon_n"].values,
            "t_days": df["t_days"].values, "t_norm": df["t_days"].values / self.norm["t_scale"],
            "head_m": df["head_m"].values, "dh_m": df["dh_m"].values,
            "dh_norm": (df["dh_m"].values - mean) / std,
            "station_id": df["station_id"].values, "month": df["month"].values, "split": df["split"].values,
        }

    def denorm_dh(self, h_norm):
        return h_norm * self.norm["dh_std"] + self.norm["dh_mean"]

    # ── convenience ───────────────────────────────────────────────────────────
    def denorm_head(self, h_norm: torch.Tensor) -> torch.Tensor:
        return h_norm * self.norm["head_std"] + self.norm["head_mean"]

    def __repr__(self):
        return (f"GroundwaterDataset("
                f"train={len(self.wells_train['head_m'])} "
                f"val={len(self.wells_val['head_m'])} "
                f"test={len(self.wells_test['head_m'])} "
                f"grace_mascons={VALID_MASCONS})")


if __name__ == "__main__":
    ds = GroundwaterDataset()
    print(ds)
    t = ds.get_well_tensors("train")
    print("Train head_norm:", t["head_norm"].shape, t["head_norm"].mean().item())
    gt, gt_t = ds.get_grace_tensor()
    print("GRACE tensor:", gt.shape, "t grid:", gt_t.shape)
    col = ds.sample_collocation(1024)
    print("Collocation:", col["lat_n"].shape)
