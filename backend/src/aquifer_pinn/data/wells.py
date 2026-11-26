"""Observation-well water levels (CGWB) — loading, cleaning and splitting.

Current source: India Data Portal export "CGWB – Changes in Depth to Water Level"
(`cgwb-changes-in-depth-to-water-level.csv`, extracted from India-WRIS). Columns:
    id, date, state_name, state_code, district_name, district_code, station_name,
    latitude, longitude, basin, sub_basin, source, currentlevel, level_diff
`currentlevel` = depth to water (m below ground level); `level_diff` = change since the
station's previous record (verified: equals diff(currentlevel) for 100% of Karnataka rows).
CGWB measures four rounds a year (Jan, pre-monsoon May, monsoon Aug, post-monsoon Nov), so
the series are quarterly — never interpolated to monthly here.

Other exports can be added in data/raw/wells/; `load_raw` maps them onto the standard long
format via COLUMN_ALIASES:
    station_id, station_name, lat, lon, date, dtw_mbgl, district, basin, sub_basin, source
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from aquifer_pinn.config import ANOMALY_BASELINE, PROCESSED_DIR, RAW_DIR

RAW = RAW_DIR / "wells"
REQUIRED = ["station_name", "lat", "lon", "date", "dtw_mbgl"]
META = ["district", "basin", "sub_basin", "source"]
STANDARD = ["station_id", *REQUIRED, *META]
COLUMN_ALIASES = {
    "station_id": ["station_code", "stationcode", "well_id", "wellid", "site_id", "station id"],
    "station_name": ["station_name", "stationname", "site_name", "station", "well name", "location"],
    "lat": ["lat", "latitude", "y"],
    "lon": ["lon", "long", "longitude", "x"],
    "date": ["date", "data_time", "datetime", "observation_date", "date_time", "time"],
    "dtw_mbgl": ["dtw_mbgl", "currentlevel", "water_level", "waterlevel", "datavalue", "value",
                 "depth_to_water", "level (mbgl)", "gwl"],
    "state": ["state_name", "state"],
    "district": ["district_name", "district"],
    "basin": ["basin"],
    "sub_basin": ["sub_basin", "subbasin"],
    "source": ["source", "agency"],
}


def _normalise_columns(df: pd.DataFrame) -> pd.DataFrame:
    lower = {c.lower().strip(): c for c in df.columns}
    mapping = {}
    for std, aliases in COLUMN_ALIASES.items():
        for a in aliases:
            if a.lower() in lower:
                mapping[lower[a.lower()]] = std
                break
    df = df.rename(columns=mapping)
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise KeyError(f"could not map columns {missing}; found {list(df.columns)} — add aliases")
    for c in META + ["state"]:
        if c not in df.columns:
            df[c] = pd.NA
    if "station_id" not in df.columns:
        # No station code in the export: a station is its name + coordinates
        df["station_id"] = (df["station_name"].astype(str).str.strip() + "|"
                            + pd.to_numeric(df["lat"], errors="coerce").round(5).astype(str) + "|"
                            + pd.to_numeric(df["lon"], errors="coerce").round(5).astype(str))
    return df[STANDARD + ["state"]]


def _parse_dates(s: pd.Series) -> pd.Series:
    """ISO (YYYY-MM-DD) first — strict, so 2013-01-04 is never read as 1 April; then day-first."""
    iso = pd.to_datetime(s, errors="coerce", format="ISO8601")
    rest = iso.isna() & s.notna()
    if rest.any():
        iso[rest] = pd.to_datetime(s[rest], errors="coerce", dayfirst=True)
    return iso


def drop_placeholder_dates(df: pd.DataFrame) -> pd.DataFrame:
    """
    Records dated the 1st of January that share a station-month with another record are
    placeholders (e.g. 880 Karnataka rows dated 2013-01-01 next to the real 2013-01-04 round,
    up to 5 m apart). Drop them rather than average two different measurements.
    """
    ym = df["date"].dt.to_period("M")
    dup_month = df.assign(_ym=ym).duplicated(["station_id", "_ym"], keep=False)
    placeholder = (df["date"].dt.month == 1) & (df["date"].dt.day == 1) & dup_month
    return df[~placeholder]


def load_raw(folder: Path = RAW, state: str | None = "Karnataka") -> pd.DataFrame:
    files = [p for p in folder.glob("*") if p.suffix.lower() in {".csv", ".xlsx", ".xls"}]
    if not files:
        raise FileNotFoundError(f"No well exports in {folder}. See backend/DATA_SOURCES.md, section 3")
    frames = []
    for p in files:
        df = pd.read_csv(p, dtype=str) if p.suffix.lower() == ".csv" else pd.read_excel(p, dtype=str)
        df = _normalise_columns(df)
        if state is not None:
            df = df[df["state"].fillna("").str.casefold() == state.casefold()]
        if not df.empty:
            frames.append(df)
    if not frames:
        raise ValueError(f"No rows for state={state!r} in {folder}")
    df = pd.concat(frames, ignore_index=True)
    df["date"] = _parse_dates(df["date"])
    for c in ("lat", "lon", "dtw_mbgl"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["station_id"] = df["station_id"].astype(str).str.strip()
    df = df.dropna(subset=["date", "lat", "lon", "dtw_mbgl"]).drop_duplicates(["station_id", "date", "dtw_mbgl"])
    return drop_placeholder_dates(df).drop(columns="state").reset_index(drop=True)


def clean(
    df: pd.DataFrame,
    z_thresh: float = 3.5,
    window: int = 12,
    min_obs: int = 24,
    max_dtw: float = 200.0,
) -> pd.DataFrame:
    """
    1. Drop physically implausible values (negative > 5 m artesian, or deeper than max_dtw).
    2. Rolling robust-Z outlier removal per station (median / MAD over `window` samples).
    3. Keep stations with at least `min_obs` measurements.
    No values are filled or interpolated.
    """
    df = df[(df["dtw_mbgl"] > -5) & (df["dtw_mbgl"] < max_dtw)].sort_values(["station_id", "date"])

    def _robust_z(s: pd.Series) -> pd.Series:
        med = s.rolling(window, center=True, min_periods=3).median()
        mad = (s - med).abs().rolling(window, center=True, min_periods=3).median()
        return 0.6745 * (s - med) / mad.replace(0, np.nan)

    z = df.groupby("station_id")["dtw_mbgl"].transform(_robust_z)
    df = df[~(z.abs() > z_thresh)]
    counts = df.groupby("station_id")["dtw_mbgl"].transform("size")
    return df[counts >= min_obs].reset_index(drop=True)


def monthly(df: pd.DataFrame) -> pd.DataFrame:
    """Monthly mean per station (months without a measurement are simply absent)."""
    df = df.assign(month=df["date"].dt.strftime("%Y-%m"))
    agg = df.groupby(["station_id", "month"], as_index=False).agg(
        dtw_mbgl=("dtw_mbgl", "mean"), n=("dtw_mbgl", "size")
    )
    cols = ["station_name", "lat", "lon"] + [c for c in META if c in df.columns]
    meta = df.groupby("station_id", as_index=False)[cols].first()
    return agg.merge(meta, on="station_id")


def anomaly(mon: pd.DataFrame, baseline: tuple[str, str] = ANOMALY_BASELINE, min_base: int = 8) -> pd.DataFrame:
    """
    Head anomaly (m) relative to the station's baseline-period mean: dh = -(dtw - mean_baseline_dtw).
    Rising water table => positive anomaly, matching GRACE sign. GRACE is re-referenced to the
    same baseline (grace.rebaseline). Stations with fewer than `min_base` baseline measurements
    fall back to their full-record mean and are flagged in the `baseline` column.
    """
    in_base = (mon["month"] >= baseline[0]) & (mon["month"] <= baseline[1])
    base = mon[in_base].groupby("station_id")["dtw_mbgl"].agg(["mean", "size"])
    full = mon.groupby("station_id")["dtw_mbgl"].mean()
    ref = full.copy()
    ok = base["size"] >= min_base
    ref.loc[base.index[ok]] = base.loc[ok, "mean"]
    out = mon.copy()
    out["dh_m"] = -(out["dtw_mbgl"] - out["station_id"].map(ref))
    label = f"{baseline[0]}_{baseline[1]}"
    out["baseline"] = np.where(out["station_id"].isin(base.index[ok]), label, "full_record")
    return out


def spatial_block_split(
    stations: pd.DataFrame, block_deg: float = 0.5, frac=(0.7, 0.15, 0.15), seed: int = 0
) -> pd.Series:
    """
    Assign whole spatial blocks (block_deg x block_deg) to train/val/test so held-out wells are not
    neighbours of training wells (avoids spatial leakage). Returns split label per station_id.
    """
    st = stations.drop_duplicates("station_id").set_index("station_id")
    block = (np.floor(st["lon"] / block_deg).astype(int).astype(str) + "_"
             + np.floor(st["lat"] / block_deg).astype(int).astype(str))
    blocks = np.array(sorted(block.unique()), dtype=object)  # sorted => reproducible for a seed
    rng = np.random.default_rng(seed)
    rng.shuffle(blocks)
    n = len(blocks)
    n_tr, n_va = int(round(frac[0] * n)), int(round(frac[1] * n))
    label = {b: "train" for b in blocks[:n_tr]} | {b: "val" for b in blocks[n_tr:n_tr + n_va]} | {
        b: "test" for b in blocks[n_tr + n_va:]
    }
    return block.map(label).rename("split")


def process(min_obs: int = 16) -> dict[str, Path]:
    """
    Raw exports -> processed Karnataka well tables. With quarterly CGWB rounds, min_obs=16 means
    a station needs >= 4 years of records. Writes a QA summary alongside the data.
    """
    raw = load_raw()
    cleaned = clean(raw, min_obs=min_obs)
    mon = anomaly(monthly(cleaned))
    split = spatial_block_split(mon)
    mon["split"] = mon["station_id"].map(split)
    out = PROCESSED_DIR / "wells"
    out.mkdir(parents=True, exist_ok=True)
    paths = {"monthly": out / "wells_monthly.csv", "stations": out / "stations.csv", "qa": out / "qa_summary.json"}
    mon.to_csv(paths["monthly"], index=False)
    st = mon.groupby("station_id").agg(
        station_name=("station_name", "first"), lat=("lat", "first"), lon=("lon", "first"),
        district=("district", "first"), basin=("basin", "first"), sub_basin=("sub_basin", "first"),
        n_obs=("month", "size"), first_obs=("month", "min"), last_obs=("month", "max"),
        baseline=("baseline", "first"), split=("split", "first"),
    )
    st.to_csv(paths["stations"])
    qa = {
        "raw_rows": int(len(raw)), "raw_stations": int(raw["station_id"].nunique()),
        "clean_rows": int(len(cleaned)), "clean_stations": int(cleaned["station_id"].nunique()),
        "station_months": int(len(mon)), "months": [mon["month"].min(), mon["month"].max()],
        "split_stations": st["split"].value_counts().to_dict(),
        "baseline": st["baseline"].value_counts().to_dict(),
        "districts": int(st["district"].nunique()),
    }
    paths["qa"].write_text(json.dumps(qa, indent=2))
    return paths
