"""Loader / QA for NWIC Karnataka six-hourly groundwater telemetry (2018-2026).

Raw files live in ``data_external/`` (not inside backend/data).  The loader
normalises the two date formats used by the portal (ISO for 2018-2025,
``DD-MM-YYYY HH:MM`` for 2026), coerces the level column to float, drops
sentinel values, and caches a parquet copy.
"""
from __future__ import annotations

import glob
import os

import numpy as np
import pandas as pd

RAW_GLOB = "data_external/karnataka_tel_gw_wl_six_hourly_data_*.csv"
CACHE = "data_external/nwic/telemetry_6hourly.parquet"

COLS = {
    "Station Code": "station_code",
    "District": "district",
    "Block Name": "block",
    "block_name": "block",
    "Basin": "basin",
    "Sub Basin": "sub_basin",
    "Latitude": "lat",
    "Longitude": "lon",
    "Monitoring Date": "time_raw",
    "Ground Water Level": "gw_depth",
}


def _parse_time(s: pd.Series) -> pd.Series:
    out = pd.to_datetime(s, format="%Y-%m-%d %H:%M:%S", errors="coerce")
    # 2026 files use DD-MM-YYYY HH:MM
    bad = out.isna()
    if bad.any():
        out.loc[bad] = pd.to_datetime(
            s[bad], format="%d-%m-%Y %H:%M", errors="coerce"
        )
    bad = out.isna()
    if bad.any():
        out.loc[bad] = pd.to_datetime(s[bad], errors="coerce", dayfirst=True)
    return out


def load_raw(raw_glob: str = RAW_GLOB) -> pd.DataFrame:
    frames = []
    for path in sorted(glob.glob(raw_glob)):
        df = pd.read_csv(path, usecols=lambda c: c in COLS, low_memory=False)
        df = df.rename(columns=COLS)
        if "block" not in df:
            df["block"] = np.nan
        keep = ["station_code", "district", "block", "basin", "sub_basin",
                "lat", "lon", "time_raw", "gw_depth"]
        df = df[keep]
        df["source_file"] = os.path.basename(path)
        frames.append(df)
    out = pd.concat(frames, ignore_index=True)
    out["time"] = _parse_time(out.pop("time_raw"))
    out["gw_depth"] = pd.to_numeric(out["gw_depth"], errors="coerce")
    out["station_code"] = out["station_code"].astype(str).str.strip()
    return out


def qa(df: pd.DataFrame) -> dict:
    d = df.copy()
    d = d[d["time"].notna()]
    # sentinel / impossible values for depth-to-water below ground (m)
    src = d.groupby("source_file").size().to_dict()
    d["flag"] = "ok"
    d.loc[d["gw_depth"].isna(), "flag"] = "nan"
    d.loc[d["gw_depth"] <= 0, "flag"] = "nonpositive"
    d.loc[d["gw_depth"] > 300, "flag"] = "gt300"
    d.loc[d["gw_depth"].between(0, 300) & d["gw_depth"].isna(), "flag"] = "nan"
    dup = d.duplicated(subset=["station_code", "time"]).sum()
    per_station = d.groupby("station_code").agg(
        n=("gw_depth", "size"),
        n_valid=("gw_depth", "count"),
        first=("time", "min"),
        last=("time", "max"),
        lat=("lat", "first"),
        lon=("lon", "first"),
        district=("district", "first"),
    )
    return {
        "rows_raw": int(len(df)),
        "rows_with_time": int(len(d)),
        "source_rows": src,
        "n_stations": int(d["station_code"].nunique()),
        "duplicate_station_time": int(dup),
        "flag_counts": d["flag"].value_counts().to_dict(),
        "time_min": str(d["time"].min()),
        "time_max": str(d["time"].max()),
        "per_station": per_station,
    }


def clean(df: pd.DataFrame) -> pd.DataFrame:
    d = df.dropna(subset=["time"]).copy()
    d = d[d["gw_depth"].notna()]
    d = d[(d["gw_depth"] > 0) & (d["gw_depth"] < 300)]
    d = d.drop_duplicates(subset=["station_code", "time"], keep="first")
    d = d.sort_values(["station_code", "time"]).reset_index(drop=True)
    return d


def load_cached(raw_glob: str = RAW_GLOB, rebuild: bool = False) -> pd.DataFrame:
    if os.path.exists(CACHE) and not rebuild:
        return pd.read_parquet(CACHE)
    d = clean(load_raw(raw_glob))
    os.makedirs(os.path.dirname(CACHE), exist_ok=True)
    d.to_parquet(CACHE, index=False)
    return d


def monthly(df: pd.DataFrame) -> pd.DataFrame:
    """Monthly mean depth-to-water per station (m below ground)."""
    d = df.copy()
    d["month"] = d["time"].dt.to_period("M").astype(str)
    g = (
        d.groupby(["station_code", "month"])
        .agg(
            gw_depth=("gw_depth", "mean"),
            gw_std=("gw_depth", "std"),
            n=("gw_depth", "size"),
            lat=("lat", "first"),
            lon=("lon", "first"),
            district=("district", "first"),
        )
        .reset_index()
    )
    return g


def clean_monthly(
    df: pd.DataFrame,
    min_obs_per_month: int = 60,
    spike_thresh: float = 6.0,
    step_thresh: float = 8.0,
    min_segment_months: int = 12,
) -> pd.DataFrame:
    """Monthly median series with sensor spikes removed and datum steps split.

    Returns one row per station-month with ``gw`` (m below ground), ``segment``
    (integer, incremented at each detected datum step) and ``gw_anom`` = gw minus
    the segment median.  Spikes are interpolated from neighbours; segments
    shorter than ``min_segment_months`` are dropped.
    """
    d = df.copy()
    d["month"] = d["time"].dt.to_period("M")
    m = (
        d.groupby(["station_code", "month"])
        .agg(gw=("gw_depth", "median"), n=("gw_depth", "size"),
             lat=("lat", "first"), lon=("lon", "first"))
        .reset_index()
    )
    m = m[m.n >= min_obs_per_month]
    out = []
    for sid, g in m.groupby("station_code"):
        g = g.sort_values("month").set_index("month")
        x = g.gw.astype(float)
        # --- spike filter: centred 5-month median -------------------------
        med = x.rolling(5, center=True, min_periods=2).median()
        spike = (x - med).abs() > spike_thresh
        # a spike is a single-month excursion that returns; a step is not
        prev = x.shift(1)
        nxt = x.shift(-1)
        returns = (prev - nxt).abs() < 3.0
        spike = spike & returns
        x = x.where(~spike)
        x = x.interpolate(limit=2)
        # --- datum step detection: median 6 before vs 6 after --------------
        before = x.rolling(6, min_periods=4).median().shift(1)
        after = x[::-1].rolling(6, min_periods=4).median()[::-1].shift(-1)
        delta = (after - before).abs()
        step_idx = delta[delta > step_thresh].index
        # enforce min spacing of 6 months, biggest first
        chosen = []
        for t in delta[delta > step_thresh].sort_values(ascending=False).index:
            if all(abs((t - c).n) >= 6 for c in chosen):
                chosen.append(t)
        chosen = sorted(chosen)
        seg = pd.Series(0, index=x.index)
        for k, t in enumerate(chosen, start=1):
            seg.loc[seg.index >= t] = k
        g = g.assign(gw=x, segment=seg.values)
        g = g[g.gw.notna()]
        # drop short segments
        sizes = g.groupby("segment").size()
        g = g[g.segment.isin(sizes[sizes >= min_segment_months].index)]
        if len(g) < 2 * min_segment_months:
            continue
        g["gw_anom"] = g.gw - g.groupby("segment").gw.transform("median")
        g["station_code"] = sid
        out.append(g.reset_index())
    res = pd.concat(out, ignore_index=True)
    return res


def _harmonics(idx: pd.PeriodIndex) -> np.ndarray:
    moy = idx.month.values.astype(float)
    ang = 2 * np.pi * (moy - 1) / 12
    t = (idx - idx.min()).map(lambda d: d.n).values.astype(float) / 12.0
    return np.column_stack([
        np.ones(len(idx)), np.cos(ang), np.sin(ang),
        np.cos(2 * ang), np.sin(2 * ang), t,
    ])


def clean_monthly2(
    df: pd.DataFrame,
    min_obs_per_month: int = 60,
    spike_thresh: float = 8.0,
    step_thresh: float = 8.0,
    max_steps: int = 6,
    min_months: int = 24,
) -> pd.DataFrame:
    """Monthly medians -> datum-step homogenised series.

    Steps are detected iteratively with an OLS model that contains seasonal
    harmonics, a linear trend and one dummy per candidate step.  The fitted
    step coefficients are subtracted, so ``gw_adj`` is a continuous series in
    the original datum.  Isolated spikes are interpolated first.
    """
    d = df.copy()
    d["month"] = d["time"].dt.to_period("M")
    m = (
        d.groupby(["station_code", "month"])
        .agg(gw=("gw_depth", "median"), n=("gw_depth", "size"),
             lat=("lat", "first"), lon=("lon", "first"))
        .reset_index()
    )
    m = m[m.n >= min_obs_per_month]
    out = []
    for sid, g in m.groupby("station_code"):
        g = g.sort_values("month").set_index("month")
        x = g.gw.astype(float)
        if len(x) < min_months:
            continue
        # --- isolated spikes ------------------------------------------------
        med = x.rolling(5, center=True, min_periods=2).median()
        spike = ((x - med).abs() > spike_thresh) & ((x.shift(1) - x.shift(-1)).abs() < 3.0)
        x = x.where(~spike).interpolate(limit=2)
        x = x.dropna()
        if len(x) < min_months:
            continue
        # --- iterative step detection --------------------------------------
        idx = x.index
        H = _harmonics(idx)
        steps: list[int] = []
        pos = {p: i for i, p in enumerate(idx)}
        while len(steps) < max_steps:
            D = [np.ones(len(idx))]
            for st in steps:
                D.append((np.arange(len(idx)) >= pos[st]).astype(float))
            X = np.column_stack([H] + D[1:])
            beta, *_ = np.linalg.lstsq(X, x.values, rcond=None)
            r = x.values - X @ beta
            best, best_t = 0.0, None
            for i in range(6, len(idx) - 6):
                if any(abs(i - pos[st]) < 6 for st in steps):
                    continue
                delta = np.median(r[i:i + 6]) - np.median(r[i - 6:i])
                if abs(delta) > best:
                    best, best_t = abs(delta), idx[i]
            if best_t is None or best < step_thresh:
                break
            steps.append(best_t)
        # refit and subtract step effects
        D = [np.arange(len(idx)) >= pos[st] for st in steps]
        X = np.column_stack([H] + [d.astype(float) for d in D])
        beta, *_ = np.linalg.lstsq(X, x.values, rcond=None)
        adj = x.values - (X[:, 6:] @ beta[6:]) if steps else x.values.copy()
        # drop the transition month of every step (contaminated by the jump)
        keep = np.ones(len(idx), dtype=bool)
        for st in steps:
            keep[pos[st]] = False
        gg = g.loc[idx].copy()
        gg["gw_adj"] = adj
        gg["n_steps"] = len(steps)
        gg = gg[keep]
        gg["gw_anom"] = gg.gw_adj - gg.gw_adj.mean()
        gg["station_code"] = sid
        out.append(gg.reset_index())
    return pd.concat(out, ignore_index=True)


def clean_monthly3(
    df: pd.DataFrame,
    min_obs_per_month: int = 60,
    spike_thresh: float = 8.0,
    split_thresh: float = 8.0,
    min_segment_months: int = 18,
) -> pd.DataFrame:
    """Conservative cleaning: spike-filter, split at datum jumps, keep long segments.

    Every contiguous run of months without a jump larger than ``split_thresh``
    becomes a *pseudo-station* (``segment_id``).  No cross-jump arithmetic is
    performed, so no artificial junction is introduced.  ``gw_anom`` is the
    depth anomaly against the segment mean.
    """
    d = df.copy()
    d["month"] = d["time"].dt.to_period("M")
    m = (
        d.groupby(["station_code", "month"])
        .agg(gw=("gw_depth", "median"), n=("gw_depth", "size"),
             lat=("lat", "first"), lon=("lon", "first"),
             district=("district", "first"))
        .reset_index()
    )
    m = m[m.n >= min_obs_per_month]
    out = []
    for sid, g in m.groupby("station_code"):
        g = g.sort_values("month").set_index("month")
        x = g.gw.astype(float)
        med = x.rolling(5, center=True, min_periods=2).median()
        spike = ((x - med).abs() > spike_thresh) & ((x.shift(1) - x.shift(-1)).abs() < 4.0)
        x = x.where(~spike).interpolate(limit=2).dropna()
        if len(x) < min_segment_months:
            continue
        brk = x.diff().abs() > split_thresh
        seg = brk.cumsum()
        sizes = seg.value_counts()
        for k, size in sizes.items():
            if size < min_segment_months:
                continue
            gg = g.loc[seg.index[seg == k]].copy()
            gg["gw"] = x.loc[gg.index]
            gg["gw_anom"] = gg.gw - gg.gw.mean()
            gg["segment_id"] = f"{sid}_s{int(k)}"
            gg["segment_len"] = int(size)
            gg["station_code"] = sid
            out.append(gg.reset_index())
    return pd.concat(out, ignore_index=True)
