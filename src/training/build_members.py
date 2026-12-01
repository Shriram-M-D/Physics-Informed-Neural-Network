"""
Build every blend member's predictions in the protocol format (station_id, month, model, value, task) for BOTH validation and test wells.

  python src/training/build_members.py

Outputs (backend/results/, never backend/data/):
  predictions_wells_v2.csv       test wells   (task = simulation_ungauged)
  predictions_wells_v2_val.csv   validation wells (task = simulation_ungauged_val)   <- the only place blend weights are fitted

Members (5 seeds each, model names <member>_s<k> plus <member>_ens = seed mean):
  pinn_pdeonly   R6 PirateNet-PINN, PDE only        (existing runs backend/runs/*_r6_abl_pdeonly_s*, since 20261201-0150)
  pinn_pdegrace  R6 PirateNet-PINN, PDE + soft GRACE (existing runs backend/runs/*_r6_final_s*)
  trees          sklearn HistGradientBoosting on lat/lon/elev/month/GRACE-lags, each seed fits a random 90 % of TRAIN stations
  lstm           LSTM re-implementation (12-month GRACE window + annual harmonics, static lat/lon/elev), early stopped on validation
  basin_month    same-month mean of TRAIN wells in the well's basin (state same-month mean where the basin-month has no training well)
Reference baselines kept from the old file (test only, no validation predictions exist): lstm_stored, xgboost_sim_stored, climatology_regional_stored.
Test wells and their observations are never used for fitting, early stopping, or seed selection.
"""

from __future__ import annotations

import glob
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

warnings.filterwarnings("ignore")
PROJECT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT / "src"))
from data.loader import GroundwaterDataset                      # noqa: E402

KEY = ["station_id", "month"]
N_SEEDS = 5
torch.set_num_threads(4)


def feature_frame(ds, w: pd.DataFrame) -> pd.DataFrame:
    gu, gt = ds.get_grace_tensor("cpu"); gu, gt = gu.numpy(), gt.numpy()
    d = w.copy()
    d["moy"] = d.month.str[5:].astype(int)
    d["tn"] = d.month.apply(lambda m: (pd.Timestamp(m + "-01") - pd.Timestamp("2013-01-01")).days) / ds.t_max
    g = []
    for k, c in enumerate([2, 3, 5, 6, 8, 9]):
        d[f"g{c}"] = np.interp(d.tn, gt, gu[:, k]); g.append(f"g{c}")
    d["greg"] = d[g].mean(1)
    d["gl90"] = np.interp(d.tn - 90 / ds.t_max, gt, gu.mean(1)); d["gl180"] = np.interp(d.tn - 180 / ds.t_max, gt, gu.mean(1))
    return d


TREE_FEATS = ["lat", "lon", "ground_elev_m", "moy", "g2", "g3", "g5", "g6", "g8", "g9", "greg", "gl90", "gl180"]


def trees(d: pd.DataFrame):
    from sklearn.ensemble import HistGradientBoostingRegressor as H
    tr = d[d.split == "train"]
    stations = tr.station_id.unique()
    out = {}
    for s in range(N_SEEDS):
        rng = np.random.default_rng(100 + s)
        keep = set(rng.choice(stations, size=int(0.9 * len(stations)), replace=False))
        sub = tr[tr.station_id.isin(keep)]
        m = H(max_iter=400, learning_rate=0.03, max_depth=6, l2_regularization=5.0, min_samples_leaf=60, random_state=s)
        m.fit(sub[TREE_FEATS], sub.dh_m)
        for split in ("val", "test"):
            x = d[d.split == split]
            out.setdefault(split, {})[s] = pd.Series(m.predict(x[TREE_FEATS]), index=x.index)
    return out


def basin_month(d: pd.DataFrame):
    tr = d[d.split == "train"]
    bm = tr.groupby(["basin", "month"]).dh_m.mean(); sm = tr.groupby("month").dh_m.mean()
    out = {}
    for split in ("val", "test"):
        x = d[d.split == split]
        v = [bm.get((b, m), np.nan) for b, m in zip(x.basin, x.month)]
        v = pd.Series(v, index=x.index).fillna(x.month.map(sm)).fillna(0.0)
        out[split] = v
    return out


class LSTMNet(nn.Module):
    def __init__(self, nin=8, nstat=3, h=32):
        super().__init__()
        self.rnn = nn.LSTM(nin, h, batch_first=True)
        self.head = nn.Sequential(nn.Linear(h + nstat, 32), nn.Tanh(), nn.Dropout(0.2), nn.Linear(32, 1))

    def forward(self, x, s):
        y, _ = self.rnn(x)
        return self.head(torch.cat([y[:, -1], s], -1)).squeeze(-1)


def lstm_members(ds, d: pd.DataFrame):
    gu, gt = ds.get_grace_tensor("cpu"); gu = gu.numpy(); gt = gt.numpy()
    tdays = gt * ds.t_max
    doy = np.stack([np.sin(2 * np.pi * tdays / 365.25), np.cos(2 * np.pi * tdays / 365.25)], 1)
    seq = np.concatenate([gu, doy], 1).astype(np.float32)                          # (85, 8)
    L = 12

    def make(x):
        mi = np.array([int(np.argmin(np.abs(tdays - (pd.Timestamp(m + "-01") - pd.Timestamp("2013-01-01")).days))) for m in x.month])
        idx = np.clip(mi[:, None] + np.arange(-L + 1, 1)[None, :], 0, len(tdays) - 1)
        S = np.stack([x.lat_n.values, x.lon_n.values, (x.ground_elev_m.values - 600.0) / 300.0], 1).astype(np.float32)
        return torch.tensor(seq[idx]), torch.tensor(S)

    tr, va, te = (d[d.split == s] for s in ("train", "val", "test"))
    Xtr, Str = make(tr); Xva, Sva = make(va); Xte, Ste = make(te)
    y = torch.tensor(((tr.dh_m.values - ds.norm["dh_mean"]) / ds.norm["dh_std"]).astype(np.float32))
    yv = va.dh_m.values
    out = {"val": {}, "test": {}}
    for s in range(N_SEEDS):
        torch.manual_seed(s); np.random.seed(s)
        net = LSTMNet(); opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=1e-3)
        best, state, bad = -1e9, None, 0
        for ep in range(80):
            net.train(); perm = torch.randperm(len(y))
            for i in range(0, len(y), 512):
                b = perm[i:i + 512]
                # coordinate jitter (same regulariser as the PINN): ~30 km
                Sb = Str[b].clone(); Sb[:, 0] += torch.randn(len(b)) * 30e3 / ds.lat_span_m; Sb[:, 1] += torch.randn(len(b)) * 30e3 / ds.lon_span_m
                loss = nn.functional.huber_loss(net(Xtr[b], Sb), y[b], delta=1.0)
                opt.zero_grad(); loss.backward(); opt.step()
            net.eval()
            with torch.no_grad():
                pv = net(Xva, Sva).numpy() * ds.norm["dh_std"] + ds.norm["dh_mean"]
            nse = 1 - ((yv - pv) ** 2).sum() / ((yv - yv.mean()) ** 2).sum()
            if nse > best:
                best, bad = nse, 0; state = {k: v.clone() for k, v in net.state_dict().items()}
            else:
                bad += 1
                if bad >= 12:
                    break
        net.load_state_dict(state); net.eval()
        with torch.no_grad():
            out["val"][s] = pd.Series(net(Xva, Sva).numpy() * ds.norm["dh_std"] + ds.norm["dh_mean"], index=va.index)
            out["test"][s] = pd.Series(net(Xte, Ste).numpy() * ds.norm["dh_std"] + ds.norm["dh_mean"], index=te.index)
        print(f"[members] lstm seed {s}: val pooled NSE {best:.4f}", flush=True)
    return out


def pinn_members(pattern: str, since: str):
    dirs = [d for d in sorted(glob.glob(str(PROJECT / "backend" / "runs" / f"*_{pattern}_s*"))) if Path(d).name >= since]
    assert len(dirs) == N_SEEDS, (pattern, len(dirs))
    res = {"val": {}, "test": {}}
    for s, d in enumerate(dirs):
        for split in ("val", "test"):
            res[split][s] = pd.read_csv(Path(d) / f"predictions_{split}.csv").set_index(KEY)["pred_dh_m"]
    return res, [Path(d).name for d in dirs]


def main():
    ds = GroundwaterDataset(device="cpu")
    w = pd.read_csv(PROJECT / "backend" / "data" / "processed" / "wells" / "wells_monthly.csv")
    w["lat_n"] = (w.lat - ds.lat_min) / (ds.lat_max - ds.lat_min); w["lon_n"] = (w.lon - ds.lon_min) / (ds.lon_max - ds.lon_min)
    d = feature_frame(ds, w)
    rows = {"val": [], "test": []}

    def emit(name, split, series_by_key: pd.Series, index_df):
        x = index_df[index_df.split == split]
        v = series_by_key.reindex(pd.MultiIndex.from_frame(x[KEY])).values if isinstance(series_by_key.index, pd.MultiIndex) else series_by_key.reindex(x.index).values
        rows[split].append(pd.DataFrame({"station_id": x.station_id.values, "month": x.month.values, "model": name, "value": v,
                                         "task": "simulation_ungauged" if split == "test" else "simulation_ungauged_val"}))

    def add_family(name, fam, seed_series_by_split, indexed_by_key):
        for split in ("val", "test"):
            seeds = seed_series_by_split[split]
            for s, ser in seeds.items():
                emit(f"{name}_s{s}", split, ser, d)
            ens = pd.concat(seeds.values(), axis=1).mean(axis=1)
            emit(f"{name}_ens", split, ens, d)

    for name, pat, since in (("pinn_pdeonly", "r6_abl_pdeonly", "20261201-0150"), ("pinn_pdegrace", "r6_final", "")):
        res, names = pinn_members(pat, since)
        print(f"[members] {name}: runs {names}")
        add_family(name, None, res, True)
    t = trees(d); add_family("trees", None, t, False)
    add_family("basin_month", None, {k: {0: v} for k, v in basin_month(d).items()}, False)
    l = lstm_members(ds, d); add_family("lstm", None, l, False)

    old = pd.read_csv(PROJECT / "backend" / "results" / "predictions_wells.csv")
    old = old[old.task == "simulation_ungauged"].copy()
    old["model"] = old["model"].map({"lstm": "lstm_stored", "xgboost_sim": "xgboost_sim_stored", "climatology_regional": "climatology_regional_stored"})
    old = old.dropna(subset=["model"])
    test_df = pd.concat(rows["test"] + [old[["station_id", "month", "model", "value", "task"]]], ignore_index=True)
    val_df = pd.concat(rows["val"], ignore_index=True)
    test_df.to_csv(PROJECT / "backend" / "results" / "predictions_wells_v2.csv", index=False)
    val_df.to_csv(PROJECT / "backend" / "results" / "predictions_wells_v2_val.csv", index=False)
    print("[members] wrote", len(test_df), "test rows,", len(val_df), "val rows; models:", sorted(test_df.model.unique()))


if __name__ == "__main__":
    main()
