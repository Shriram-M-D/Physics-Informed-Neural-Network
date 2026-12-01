"""Figures for the NWIC telemetry data assessment.

Run after ``telemetry_ungauged.py`` and ``telemetry_forecast.py``:
    python3.13 src/analysis/telemetry_figures.py
Out: reports/telemetry/fig_*.png
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, "src")
from data import telemetry as T  # noqa: E402

OUT = "reports/telemetry"
STATIONS = "backend/data/processed/wells/stations.csv"
WELLS = "backend/data/processed/wells/wells_monthly.csv"


def hav(lat1, lon1, lat2, lon2):
    R = 6371.0
    p1, p2 = np.radians(lat1), np.radians(lat2)
    a = (np.sin((p2 - p1) / 2) ** 2
         + np.cos(p1) * np.cos(p2) * np.sin(np.radians(lon2 - lon1) / 2) ** 2)
    return 2 * R * np.arcsin(np.sqrt(a))


def pair_table(max_km=5.0):
    """Per-pair oracle transfer NSE for (a) CGWB<->CGWB and (b) telemetry->CGWB."""
    w = pd.read_csv(WELLS)
    w["p"] = pd.PeriodIndex(w.month, freq="M")
    sto = w.drop_duplicates("station_id")[["station_id", "lat", "lon"]].reset_index(drop=True)
    piv = w.pivot_table(index="month", columns="station_id", values="dh_m")

    def nse_pair(a, b):
        a = a - a.mean()
        b = b - b.mean()
        slope = np.polyfit(a, b, 1)[0]
        return 1 - ((b - slope * a) ** 2).sum() / (b ** 2).sum()

    rows = []
    for i in range(len(sto)):
        for j in range(i + 1, len(sto)):
            d = hav(sto.lat[i], sto.lon[i], sto.lat[j], sto.lon[j])
            if d >= max_km:
                continue
            pr = piv[[sto.station_id[i], sto.station_id[j]]].dropna()
            if len(pr) < 8:
                continue
            rows.append(("cgwb-cgwb", d, len(pr),
                         np.corrcoef(pr.iloc[:, 0], pr.iloc[:, 1])[0, 1],
                         nse_pair(pr.iloc[:, 0], pr.iloc[:, 1])))
    cg = pd.DataFrame(rows, columns=["kind", "d_km", "n", "corr", "nse"])

    match = pd.read_csv("data_external/nwic/tel_to_cgwb_match.csv")
    c = T.clean_monthly3(T.load_cached())
    c["m"] = c.month.astype(str)
    rows = []
    for _, r in match[match.d_km < max_km].iterrows():
        tel = c[c.station_code == r.tel].set_index("m").gw_anom
        obs = w[w.station_id == r.cgwb][["month", "dh_m"]].dropna()
        o = obs.set_index("month").dh_m
        common = o.index.intersection(tel.index)
        if len(common) < 8:
            continue
        a = -tel.loc[common].values  # head anomaly
        b = o.loc[common].values
        rows.append(("telemetry-cgwb", r.d_km, len(common),
                     np.corrcoef(a, b)[0, 1], nse_pair(a, b)))
    tl = pd.DataFrame(rows, columns=["kind", "d_km", "n", "corr", "nse"])
    return pd.concat([cg, tl], ignore_index=True)


def fig_ceiling():
    p = pair_table()
    fig, ax = plt.subplots(figsize=(7, 4.2))
    bins = np.linspace(-0.1, 1.0, 45)
    for kind, label, col in [
        ("telemetry-cgwb", "telemetry -> co-located CGWB (<5 km, n=%d)" % (p.kind == "telemetry-cgwb").sum(), "#1f77b4"),
        ("cgwb-cgwb", "CGWB -> co-located CGWB (<5 km, n=%d)" % (p.kind == "cgwb-cgwb").sum(), "#ff7f0e"),
    ]:
        s = p[p.kind == kind].nse
        ax.hist(s, bins=bins, alpha=0.55, label=label, color=col, density=True)
    ax.axvline(0.45, color="k", ls="--", lw=1.2, label="project target NSE 0.45")
    ax.axvline(0.33, color="crimson", ls=":", lw=1.2, label="documented ceiling 0.33")
    ax.set_xlabel("oracle per-pair transfer NSE (fitted slope and intercept)")
    ax.set_ylabel("density")
    ax.set_title("Even a perfect co-located sensor cannot reach 0.45")
    ax.legend(fontsize=8, loc="upper left")
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig_ceiling_hist.png", dpi=150)
    plt.close(fig)
    return p


def fig_coverage():
    sto = pd.read_csv(STATIONS)
    tel = pd.read_csv("data_external/nwic/tel_clean_station_meta.csv")
    c = T.clean_monthly3(T.load_cached())
    c["yr"] = c.month.dt.year
    sub = c[c.yr.between(2018, 2022)]
    d = np.array([[hav(a, b, y, x) for x, y in zip(sub.lon, sub.lat)]
                  for a, b in zip(sto.lat, sto.lon)])
    sto["d_tel"] = d.min(1)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), sharex=True, sharey=True)
    for ax, split, title in [
        (axes[0], "train", "training wells (CGWB)"),
        (axes[1], "test", "held-out test wells (CGWB)"),
    ]:
        s = sto[sto.split == split]
        near = s[s.d_tel < 5]
        far = s[s.d_tel >= 5]
        ax.scatter(far.lon, far.lat, s=8, c="#c7c7c7", label="no telemetry < 5 km")
        ax.scatter(near.lon, near.lat, s=16, c="#1f77b4",
                   label=f"telemetry < 5 km (n={len(near)})")
        ax.scatter(sub.lon, sub.lat, s=3, c="#2ca02c", alpha=0.35, label="2018-22 telemetry")
        ax.set_title(f"{title}: {len(near)}/{len(s)} ({len(near)/len(s)*100:.0f}%) covered")
        ax.set_xlabel("longitude")
        ax.grid(alpha=0.2)
    axes[0].set_ylabel("latitude")
    axes[0].legend(fontsize=7, loc="lower left")
    fig.suptitle("Spatial overlap of the NWIC network with the CGWB label set (2018-2022)", y=1.0)
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig_coverage_map.png", dpi=150)
    plt.close(fig)


def fig_forecast():
    path = f"{OUT}/telemetry_forecast.json"
    if not os.path.exists(path):
        return
    d = json.load(open(path))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, split in zip(axes, ["train<=2023_test2024_2026", "train<=2021_test2022_2026"]):
        base = d["baselines"][split]
        leads = sorted({int(k.split("_")[1].rstrip("m")) for k in base})
        for name, col, lab in [
            ("persistence", "#7f7f7f", "persistence (last observation)"),
            ("climatology", "#c7c7c7", "segment climatology"),
        ]:
            y = [base[f"lead_{h}m_{name}"]["pooled_nse"] for h in leads]
            ax.plot(leads, y, "o-", color=col, label=lab, ms=4)
        for key, col, lab in [
            (f"AR3+grace|{split}", "#1f77b4", "AR(3) + GRACE"),
            (f"AR3+grace+met|{split}", "#2ca02c", "AR(3) + GRACE + met"),
            (f"quarterly_1step|{split}", "#d62728", "quarterly 1-step (~4 mo)"),
        ]:
            if key not in d:
                continue
            pts = [(int(k.split("_")[1].rstrip("m")), v["pooled_nse"])
                   for k, v in d[key].items()]
            pts.sort()
            ax.plot([p[0] for p in pts], [p[1] for p in pts], "s-", color=col, label=lab, ms=4)
        ax.axhline(0.30, color="k", ls="--", lw=1, label="target 0.30")
        ax.axhline(0.0, color="k", lw=0.6)
        ax.set_title(split.replace("_", " "))
        ax.set_xlabel("lead time (months)")
        ax.grid(alpha=0.2)
    axes[0].set_ylabel("pooled NSE of the anomaly")
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig_forecast_skill.png", dpi=150)
    plt.close(fig)


def fig_quarterly():
    c = T.clean_monthly3(T.load_cached())
    rows = []
    for sid, g in c.groupby("segment_id"):
        g = g.set_index("month").sort_index()
        idx = pd.period_range(g.index.min(), g.index.max(), freq="M")
        if len(idx) != len(g) or not (idx[0].year <= 2018 and idx[-1].year >= 2024):
            continue
        y = -g.gw_anom.values
        qidx = np.array([i for i, m in enumerate(idx) if m.month in (1, 5, 8, 11)])
        yl = np.interp(np.arange(len(y)), qidx, y[qidx])
        rows.append((np.sqrt(np.mean((y - yl) ** 2)), np.std(y)))
    r = pd.DataFrame(rows, columns=["rmse", "std"])
    fig, ax = plt.subplots(figsize=(5.6, 4))
    ax.scatter(r["std"], r.rmse, s=14, alpha=0.7, c="#1f77b4")
    lim = max(r["std"].max(), r.rmse.max()) * 1.05
    ax.plot([0, lim], [0, lim], "k--", lw=1, label="1:1 (signal fully lost)")
    ax.plot([0, lim], [0, 0.1 * lim], "r:", lw=1, label="10 % of signal std")
    ax.set_xlabel("monthly series std (m)")
    ax.set_ylabel("RMSE of quarterly linear interpolation (m)")
    ax.set_title("Quarterly sampling loses ~10 % of the monthly signal")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig_quarterly_loss.png", dpi=150)
    plt.close(fig)
    print("quarterly: median RMSE %.2f m, median std %.2f m, median NSE %.3f"
          % (r.rmse.median(), r["std"].median(),
             1 - (r.rmse ** 2).median() / (r["std"] ** 2).median()))


def main():
    os.makedirs(OUT, exist_ok=True)
    p = fig_ceiling()
    print(p.groupby("kind").nse.describe().round(3).to_string())
    fig_coverage()
    fig_forecast()
    fig_quarterly()
    print("figures written to", OUT)


if __name__ == "__main__":
    main()
