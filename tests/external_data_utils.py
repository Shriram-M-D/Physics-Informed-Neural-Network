"""
External Dataset Validation & Provenance Utilities (Section 4 of Validation Guide).

Supports inspecting, deduplicating, unit-checking, and comparing:
  Dataset A: Karnataka Groundwater Department hourly telemetry (NWDP)
  Dataset B: Central Ground Water Board (CGWB) / India-WRIS stations
  Dataset C: Independent GRACE mascon products (CSR RL06.3 vs JPL)
  Dataset D: USGS NWIS groundwater levels API (cross-region transfer)
  Dataset E: ERA5-Land climate variables (P, E, Qs, Qss -> potential recharge indicator)

Does NOT fabricate data. If external files are not present in `backend/data/external/`,
functions report exact availability status (`INCONCLUSIVE` / not downloaded) cleanly.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


DATASET_CATALOG = {
    "A_karnataka_nwdp_telemetry": {
        "name": "Karnataka Ground Water Department Telemetry (6-hourly / Hourly)",
        "url": "https://nwdp.nwic.gov.in/en/dataset/ground-water-level-telemetry-hourly-karnataka-ground-water-department",
        "provider": "National Water Informatics Centre (NWIC) / Karnataka GWD",
        "expected_local_glob": "nwdp_*.csv",
        "units": "metres below ground level (m bgl)",
        "temporal_coverage": "2021-2025 (expected)",
        "notes": "Requires checking station overlap against 1,542 CGWB stations before claiming spatial independence.",
    },
    "B_cgwb_yearbook_wris": {
        "name": "CGWB National Hydrograph Network / India-WRIS",
        "url": "https://cgwb.gov.in/en/ground-water-level-monitoring",
        "url_secondary": "https://indiawris.gov.in/",
        "provider": "Central Ground Water Board / India-WRIS",
        "expected_local_glob": "cgwb_*.csv",
        "units": "m bgl (pre/post-monsoon, Jan/Aug/Nov)",
        "notes": "Original 1,542 stations in wells_monthly.csv already have source='CGWB'. New stations must be deduplicated.",
    },
    "C_grace_csr_rl063": {
        "name": "CSR GRACE / GRACE-FO RL06.3 Mascons",
        "url": "https://www2.csr.utexas.edu/grace/RL0603_mascons.html",
        "jpl_reference_url": "https://grace.jpl.nasa.gov/data/get-data/jpl_global_mascons/",
        "provider": "University of Texas Center for Space Research (CSR)",
        "expected_local_glob": "csr_grace*.*",
        "units": "cm or mm equivalent water height (LWE)",
        "notes": "Check reference baseline period (2004-2009 vs 2013-2019), GIA correction, and coastline leakage.",
    },
    "D_usgs_nwis": {
        "name": "USGS National Water Information System Groundwater Levels",
        "url": "https://waterservices.usgs.gov/docs/groundwater-levels/groundwater-levels-details/",
        "provider": "U.S. Geological Survey",
        "expected_local_glob": "usgs_*.csv",
        "units": "ft below land surface -> convert 1 ft = 0.3048 m",
        "notes": "Cross-region transfer test only; does NOT validate Karnataka accuracy.",
    },
    "E_era5_land": {
        "name": "ERA5-Land Monthly / Hourly Reanalysis",
        "url": "https://cds.climate.copernicus.eu/datasets/reanalysis-era5-land",
        "provider": "Copernicus Climate Change Service (ECMWF)",
        "expected_local_glob": "era5_*.nc",
        "units": "m water equivalent (tp, e, sro, ssro), m3/m3 (swvl1-4), K (stl)",
        "notes": "Requires CDS API key. P - E - Q_surf - Q_subsurf is a soil-column surplus proxy, NOT direct recharge.",
    },
}


def haversine_km(lat1: float, lon1: float, lat2: np.ndarray, lon2: np.ndarray) -> np.ndarray:
    """Great-circle distance in km between (lat1, lon1) and arrays (lat2, lon2)."""
    r = 6371.0088
    p1 = math.radians(lat1)
    p2 = np.radians(lat2)
    dp = np.radians(lat2 - lat1)
    dl = np.radians(lon2 - lon1)
    a = np.sin(dp / 2.0) ** 2 + math.cos(p1) * np.cos(p2) * np.sin(dl / 2.0) ** 2
    return 2.0 * r * np.arcsin(np.minimum(1.0, np.sqrt(a)))


def check_station_overlap_against_baseline(
    ext_stations: pd.DataFrame,
    base_wells: pd.DataFrame,
    coord_tol_km: float = 0.25,
) -> Dict[str, object]:
    """
    Compare external stations (columns: station_id, lat, lon) against baseline 1,542 CGWB
    stations by exact ID, station name (if available), and coordinate proximity (< 250 m).
    """
    base_st = base_wells[["station_id", "station_name", "lat", "lon", "split"]].drop_duplicates()
    base_ids = set(base_st["station_id"].astype(str))
    base_lats = base_st["lat"].to_numpy(dtype=np.float64)
    base_lons = base_st["lon"].to_numpy(dtype=np.float64)

    overlapping = []
    independent = []
    for _, row in ext_stations.iterrows():
        sid = str(row["station_id"])
        dists = haversine_km(float(row["lat"]), float(row["lon"]), base_lats, base_lons)
        min_idx = int(np.argmin(dists))
        min_dist_km = float(dists[min_idx])
        is_id_match = sid in base_ids
        is_coord_match = min_dist_km <= coord_tol_km
        rec = {
            "ext_station_id": sid,
            "lat": float(row["lat"]),
            "lon": float(row["lon"]),
            "nearest_base_id": str(base_st.iloc[min_idx]["station_id"]),
            "nearest_dist_km": round(min_dist_km, 4),
            "id_match": is_id_match,
            "coord_match": is_coord_match,
        }
        if is_id_match or is_coord_match:
            overlapping.append(rec)
        else:
            independent.append(rec)

    return {
        "n_external": int(len(ext_stations)),
        "n_overlapping": int(len(overlapping)),
        "n_independent": int(len(independent)),
        "overlapping_records": overlapping,
        "independent_records": independent,
    }


def compare_grace_products(
    jpl_df: pd.DataFrame,
    csr_df: pd.DataFrame,
    baseline_months: Tuple[str, str] = ("2013-01", "2019-12"),
) -> Dict[str, object]:
    """
    Align JPL and CSR GRACE monthly TWS anomalies to a shared baseline period and
    quantify cross-product agreement (correlation, RMSE, trend difference).
    Expected columns: month ('YYYY-MM'), tws_mm.
    """
    jpl = jpl_df.groupby("month", as_index=False)["tws_mm"].mean().rename(columns={"tws_mm": "jpl_mm"})
    csr = csr_df.groupby("month", as_index=False)["tws_mm"].mean().rename(columns={"tws_mm": "csr_mm"})
    merged = pd.merge(jpl, csr, on="month", how="inner").sort_values("month")
    if merged.empty:
        return {"status": "INCONCLUSIVE", "reason": "No overlapping months between JPL and CSR"}

    b_mask = (merged["month"] >= baseline_months[0]) & (merged["month"] <= baseline_months[1])
    if b_mask.any():
        merged["jpl_anom_mm"] = merged["jpl_mm"] - merged.loc[b_mask, "jpl_mm"].mean()
        merged["csr_anom_mm"] = merged["csr_mm"] - merged.loc[b_mask, "csr_mm"].mean()
    else:
        merged["jpl_anom_mm"] = merged["jpl_mm"] - merged["jpl_mm"].mean()
        merged["csr_anom_mm"] = merged["csr_mm"] - merged["csr_mm"].mean()

    diff = merged["jpl_anom_mm"] - merged["csr_anom_mm"]
    r = float(np.corrcoef(merged["jpl_anom_mm"], merged["csr_anom_mm"])[0, 1])
    t_yr = np.arange(len(merged), dtype=np.float64) / 12.0
    slope_jpl = float(np.polyfit(t_yr, merged["jpl_anom_mm"], 1)[0])
    slope_csr = float(np.polyfit(t_yr, merged["csr_anom_mm"], 1)[0])

    return {
        "status": "OK",
        "n_months": int(len(merged)),
        "pearson_r": r,
        "cross_product_rmse_mm": float(np.sqrt(np.mean(diff**2))),
        "max_abs_diff_mm": float(np.max(np.abs(diff))),
        "trend_jpl_mm_per_yr": slope_jpl,
        "trend_csr_mm_per_yr": slope_csr,
        "trend_disagreement_mm_per_yr": abs(slope_jpl - slope_csr),
    }


def fetch_usgs_nwis_sample(
    state_cd: str = "CA",
    start_dt: str = "2013-01-01",
    end_dt: str = "2022-04-30",
    timeout_s: int = 15,
) -> Dict[str, object]:
    """
    Attempt to query USGS NWIS Groundwater Levels JSON API for cross-region transfer checks.
    Returns structured status (never raises on offline/firewall blocks).
    """
    import requests

    url = "https://waterservices.usgs.gov/nwis/gwlevels/"
    params = {
        "format": "json",
        "stateCd": state_cd,
        "startDT": start_dt,
        "endDT": end_dt,
        "siteType": "GW",
        "siteStatus": "active",
    }
    try:
        resp = requests.get(url, params=params, timeout=timeout_s)
        if resp.status_code != 200:
            return {"status": "INCONCLUSIVE", "http_status": resp.status_code, "url": url}
        payload = resp.json()
        ts_list = payload.get("value", {}).get("timeSeries", [])
        return {
            "status": "OK",
            "n_series": len(ts_list),
            "url": resp.url,
        }
    except Exception as exc:
        return {"status": "INCONCLUSIVE", "error": repr(exc), "url": url}


def scan_external_directory(external_dir: Path) -> Dict[str, object]:
    """Check which external datasets (A-E) exist locally and compute SHA-256 manifests."""
    report = {}
    for key, info in DATASET_CATALOG.items():
        files = sorted(external_dir.glob(info["expected_local_glob"])) if external_dir.exists() else []
        file_records = []
        for f in files:
            h = hashlib.sha256()
            with open(f, "rb") as fh:
                for chunk in iter(lambda: fh.read(65536), b""):
                    h.update(chunk)
            file_records.append(
                {
                    "path": str(f),
                    "size_bytes": f.stat().st_size,
                    "sha256": h.hexdigest(),
                }
            )
        report[key] = {
            "metadata": info,
            "available_locally": len(file_records) > 0,
            "files": file_records,
            "status": "AVAILABLE" if file_records else "NOT_DOWNLOADED_INCONCLUSIVE",
        }
    return report
