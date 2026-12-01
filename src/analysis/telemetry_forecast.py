"""What forecast skill does dense six-hourly telemetry buy?

Target: cleaned monthly head anomaly (m) from ``telemetry.clean_monthly3``.
Origins and targets are placed on a complete monthly grid per segment, so lead
h is exactly h calendar months.

Comparisons
  * persistence: yhat(t+h) = y(t)
  * seasonal climatology of the segment
  * Ridge on own history (t, t-1, t-2) + month harmonics
  * + GRACE lags (available at t)
  * + POWER rainfall / soil wetness / ET (available at t)
  * quarterly subsample (Jan/May/Aug/Nov): 1 step = 4 months, to show what the
    CGWB sampling cadence costs relative to monthly data at the same lead.

Run: python3.13 src/analysis/telemetry_forecast.py
Out: reports/telemetry/telemetry_forecast.json
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge

sys.path.insert(0, "src")
from data import telemetry as T  # noqa: E402

OUT = "reports/telemetry"
POWER = "data_external/power_cells/power_cells_daily.parquet"
GRACE = "backend/data/processed/grace/mascon_series_karnataka.csv"
MASCONS = "backend/data/processed/grace/mascons_karnataka.csv"
LEADS = [1, 2, 3, 4, 6, 9, 12]


def contiguous_grid(c: pd.DataFrame) -> pd.DataFrame:
    """Reindex every segment to a complete monthly grid (NaN where unobserved)."""
    rows = []
    for sid, g in c.groupby("segment_id"):
        g = g.sort_values("month")
        idx = pd.period_range(g.month.min(), g.month.max(), freq="M")
        if len(idx) != len(g):
            continue  # keep only gap-free segments
        g = g.set_index("month").reindex(idx)
        g.index.name = "month"
        g["segment_id"] = sid
        for col in ("lat", "lon"):
            g[col] = g[col].ffill().bfill()
        rows.append(g.reset_index())
    return pd.concat(rows, ignore_index=True)


def base_panel() -> pd.DataFrame:
    c = T.clean_monthly3(T.load_cached())
    c = c.sort_values(["segment_id", "month"]).reset_index(drop=True)
    c["moy"] = c.month.dt.month
    c["year"] = c.month.dt.year
    c["y"] = -c.gw_anom
    c = contiguous_grid(c)
    c = c[c.year.between(2018, 2026)].copy()
    return c


def add_grace(c: pd.DataFrame) -> pd.DataFrame:
    mc = pd.read_csv(MASCONS)
    dd = ((c.lat.values[:, None] - mc.lat_c.values[None, :]) ** 2
          + (c.lon.values[:, None] - mc.lon_c.values[None, :]) ** 2)
    c["mascon_id"] = mc.mascon_id.values[dd.argmin(1)]
    g = pd.read_csv(GRACE)
    g["month"] = pd.PeriodIndex(g.month, freq="M")
    g = g.groupby(["mascon_id", "month"], as_index=False).tws_mm.mean()
    wide = g.pivot(index="month", columns="mascon_id", values="tws_mm").sort_index()
    # GRACE has 3-7 missing months per year plus the 2017-07..2018-05 gap.
    # Reindex to a complete calendar before interpolating, else rows disappear.
    wide = wide.reindex(pd.period_range(wide.index.min(), wide.index.max(), freq="M"))
    wide = wide.interpolate(limit_direction="both", axis=0)
    for lag in (1, 2, 3, 6):
        sh = wide.copy()
        sh.index = sh.index + lag
        lg = sh.stack().rename(f"tws_l{lag}").reset_index()
        lg.columns = ["month", "mascon_id", f"tws_l{lag}"]
        c = c.merge(lg, on=["month", "mascon_id"], how="left")
    # cumulative 12-month change ending at t-1
    ch = wide.copy()
    ch.index = ch.index + 1
    cum = (wide - wide.shift(12))
    cum.index = cum.index + 1
    for nm, w in (("tws_12mchg_l1", cum),):
        lg = w.stack().rename(nm).reset_index()
        lg.columns = ["month", "mascon_id", nm]
        c = c.merge(lg, on=["month", "mascon_id"], how="left")
    return c


def add_power(c: pd.DataFrame) -> pd.DataFrame:
    if not os.path.exists(POWER):
        return c
    import sys
    sys.path.insert(0, "src")
    from data import power
    st = c[["station_code", "lat", "lon"]].drop_duplicates("station_code")
    g = power.monthly_features(st)
    return c.merge(g.drop(columns=["lat", "lon"]), on=["station_code", "month"], how="left")


def features_at_origin(c: pd.DataFrame) -> pd.DataFrame:
    c = c.sort_values(["segment_id", "month"])
    g = c.groupby("segment_id")
    c["y_t"] = c.y
    c["y_l1"] = g.y.shift(1)
    c["y_l2"] = g.y.shift(2)
    c["y_l3"] = g.y.shift(3)
    c["y_mean6"] = g.y.transform(lambda s: s.rolling(6, min_periods=3).mean())
    c["y_mean12"] = g.y.transform(lambda s: s.rolling(12, min_periods=6).mean())
    c["moy_sin"] = np.sin(2 * np.pi * (c.moy - 1) / 12)
    c["moy_cos"] = np.cos(2 * np.pi * (c.moy - 1) / 12)
    c["seg_mean"] = g.y.transform("mean")
    return c


def score(d: pd.DataFrame, pred: np.ndarray) -> dict:
    d = d.assign(pred=np.asarray(pred))
    m = d.dropna(subset=["y", "pred"])
    sse = ((m.y - m.pred) ** 2).groupby(m.segment_id).sum()
    sst = ((m.y - m.groupby("segment_id").y.transform("mean")) ** 2).groupby(m.segment_id).sum()
    return {
        "n": int(len(m)),
        "pooled_nse": float(1 - ((m.y - m.pred) ** 2).sum()
                            / ((m.y - m.groupby("segment_id").y.transform("mean")) ** 2).sum()),
        "median_station_nse": float((1 - sse / sst).median()),
        "rmse": float(np.sqrt(((m.y - m.pred) ** 2).mean())),
        "corr": float(m.y.corr(m.pred)),
    }


def target_at_lead(c: pd.DataFrame, h: int) -> pd.Series:
    s = c.groupby("segment_id").y.shift(-h)
    # keep only targets h months later on the calendar grid
    tgt = c[["segment_id", "month"]].copy()
    tgt["month"] = tgt.month + h
    tgt["y_future"] = s.values
    return tgt.y_future


def run(c: pd.DataFrame, feats: list[str], tr_end: str, te_start: str, te_end: str,
        label: str, quarterly: bool = False) -> dict:
    c = c.copy()
    if quarterly:
        c = c[c.moy.isin([1, 5, 8, 11])]
        # lead in rows == 4 calendar months; recompute targets on the quarter grid
    tr = c[c.month <= pd.Period(tr_end, freq="M")]
    te = c[(c.month >= pd.Period(te_start, freq="M")) & (c.month <= pd.Period(te_end, freq="M"))]
    if quarterly:
        tgt_tr = tr.groupby("segment_id").y.shift(-1)
        tgt_te = te.groupby("segment_id").y.shift(-1)
        leads = [4]  # 1 quarter ~ 4 months; label absolute lead separately
    else:
        tgt_tr = tr.groupby("segment_id").y.shift(-0)
        tgt_te = te.groupby("segment_id").y.shift(-0)
        leads = LEADS
    out = {}
    for h in leads:
        if not quarterly:
            tgt_tr = tr.groupby("segment_id").y.shift(-h)
            tgt_te = te.groupby("segment_id").y.shift(-h)
        mtr = tgt_tr.notna() & tr[feats].notna().all(axis=1)
        mte = tgt_te.notna() & te[feats].notna().all(axis=1)
        if mtr.sum() < 300 or mte.sum() < 50:
            continue
        model = Ridge(alpha=1.0)
        model.fit(tr.loc[mtr, feats], tgt_tr[mtr])
        pred = model.predict(te.loc[mte, feats])
        d = te.loc[mte].copy()
        d["y"] = tgt_te[mte].values
        out[f"lead_{h}m"] = score(d, pred)
    return {label: out}


def baselines(c: pd.DataFrame, tr_end: str, te_start: str, te_end: str) -> dict:
    tr = c[c.month <= pd.Period(tr_end, freq="M")]
    te = c[(c.month >= pd.Period(te_start, freq="M")) & (c.month <= pd.Period(te_end, freq="M"))]
    seg_mean = tr.groupby("segment_id").y.mean()
    clim = (tr.groupby(["segment_id", "moy"]).y.mean()
            - tr.groupby(["segment_id", "moy"]).y.mean().index.get_level_values("segment_id").map(seg_mean)).rename("clim")
    te = te.merge(clim.reset_index(), on=["segment_id", "moy"], how="left")
    out = {}
    for h in LEADS:
        tgt = te.groupby("segment_id").y.shift(-h)
        m = tgt.notna()
        d = te.loc[m].copy(); d["y"] = tgt[m].values
        out[f"lead_{h}m_persistence"] = score(d, d.y_t)
        out[f"lead_{h}m_climatology"] = score(d, d.clim)
    return out


def main():
    os.makedirs(OUT, exist_ok=True)
    c = base_panel()
    c = add_grace(c)
    c = add_power(c)
    c = features_at_origin(c)
    c = c[c.segment_id.map(c.groupby("segment_id").size()) >= 30]
    print("grid", c.shape, "segments", c.segment_id.nunique())

    met = [x for x in ["rain", "rain_s3", "rain_s6", "rain_s12", "gwetroot",
                       "gwetroot_r3", "gwettop", "evland", "t2m", "rh2m"] if x in c]
    grace = [x for x in c.columns if x.startswith("tws_")]
    cal = ["moy_sin", "moy_cos"]
    loc = ["lat", "lon"]
    hist1 = ["y_l1"]
    hist3 = ["y_l1", "y_l2", "y_l3"]

    splits = {
        "train<=2023_test2024_2026": ("2023-12", "2024-01", "2026-10"),
        "train<=2021_test2022_2026": ("2021-12", "2022-01", "2026-10"),
    }
    out = {"baselines": {}}
    for sp, (a, b, d) in splits.items():
        out["baselines"][sp] = baselines(c, a, b, d)
        out[f"persistence_l1+grace|{sp}"] = run(c, loc + hist1 + cal + grace, a, b, d, "m")["m"]
        out[f"AR3+grace|{sp}"] = run(c, loc + hist3 + cal + grace, a, b, d, "m")["m"]
        out[f"AR3+grace+met|{sp}"] = run(c, loc + hist3 + cal + grace + met, a, b, d, "m")["m"]
        out[f"nohistory+grace+met|{sp}"] = run(c, loc + cal + grace + met, a, b, d, "m")["m"]
        out[f"quarterly_1step|{sp}"] = run(c, loc + hist3 + cal + grace, a, b, d, "q", quarterly=True)["q"]
    with open(f"{OUT}/telemetry_forecast.json", "w") as fh:
        json.dump(out, fh, indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
