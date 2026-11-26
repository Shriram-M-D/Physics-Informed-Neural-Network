"""Non-physics baselines for well head anomaly (PRD B7): persistence, climatology, XGBoost, LSTM.

Two tasks (see backend/IMPLEMENTATION_PLAN.md, Phase 5):
  F (forecast, gauged)   : predict a well's next CGWB round from its own history + forcing.
  S (simulation, ungauged): predict head anomaly from forcing + location only (no well history).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from torch import nn


# ---------------------------------------------------------------- reference forecasts
def add_lag(df: pd.DataFrame) -> pd.DataFrame:
    """Previous observed round of the same well: dh_lag1 and the gap in months."""
    df = df.sort_values(["station_id", "month"]).copy()
    k = df["month"].str[:4].astype(int) * 12 + df["month"].str[5:7].astype(int)
    g = df.groupby("station_id")
    df["dh_lag1"] = g["dh_m"].shift(1)
    df["gap_months"] = k - k.groupby(df["station_id"]).shift(1)
    return df


def persistence(df: pd.DataFrame) -> np.ndarray:
    return df["dh_lag1"].to_numpy()


def climatology(train: pd.DataFrame, target: pd.DataFrame, by_station: bool = True) -> np.ndarray:
    """Mean anomaly for the same calendar month in the training period (per well if possible)."""
    t = train.assign(cal=train["month"].str[5:7])
    q = target.assign(cal=target["month"].str[5:7])
    if by_station:
        ref = t.groupby(["station_id", "cal"])["dh_m"].mean()
        out = pd.Series(list(zip(q["station_id"], q["cal"]))).map(ref.to_dict())
    else:
        out = q["cal"].map(t.groupby("cal")["dh_m"].mean())
    return out.to_numpy(dtype=float)


# ---------------------------------------------------------------- XGBoost
def month_features(df: pd.DataFrame) -> pd.DataFrame:
    m = df["month"].str[5:7].astype(int)
    return pd.DataFrame({"month_sin": np.sin(2 * np.pi * m / 12), "month_cos": np.cos(2 * np.pi * m / 12)}, index=df.index)


def xgb_fit_predict(train: pd.DataFrame, tests: dict[str, pd.DataFrame], features: list[str], seed: int = 0):
    from xgboost import XGBRegressor

    model = XGBRegressor(n_estimators=600, max_depth=6, learning_rate=0.03, subsample=0.8,
                         colsample_bytree=0.8, random_state=seed, n_jobs=4)
    model.fit(train[features], train["dh_m"])
    return model, {k: model.predict(v[features]) for k, v in tests.items()}


# ---------------------------------------------------------------- LSTM (forcing-only, task S)
class LSTMRegressor(nn.Module):
    def __init__(self, n_dyn: int, n_static: int, hidden: int = 64):
        super().__init__()
        self.lstm = nn.LSTM(n_dyn, hidden, batch_first=True)
        self.head = nn.Sequential(nn.Linear(hidden + n_static, 64), nn.ReLU(), nn.Linear(64, 1))

    def forward(self, seq, static):
        _, (h, _) = self.lstm(seq)
        return self.head(torch.cat([h[-1], static], 1)).squeeze(1)


def lstm_fit_predict(seq_tr, st_tr, y_tr, seq_va, st_va, y_va, tests: dict, epochs: int = 60,
                     seed: int = 0, device: str = "cpu", patience: int = 8):
    torch.manual_seed(seed)
    np.random.seed(seed)
    # standardise with training statistics only
    mu_s, sd_s = seq_tr.reshape(-1, seq_tr.shape[-1]).mean(0), seq_tr.reshape(-1, seq_tr.shape[-1]).std(0) + 1e-6
    mu_t, sd_t = st_tr.mean(0), st_tr.std(0) + 1e-6
    mu_y, sd_y = y_tr.mean(), y_tr.std() + 1e-6

    def T(a):
        return torch.tensor(a, dtype=torch.float32, device=device)

    def prep(seq, st):
        return T((seq - mu_s) / sd_s), T((st - mu_t) / sd_t)

    model = LSTMRegressor(seq_tr.shape[-1], st_tr.shape[-1]).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    s_tr, x_tr = prep(seq_tr, st_tr)
    s_va, x_va = prep(seq_va, st_va)
    yt, yv = T((y_tr - mu_y) / sd_y), T((y_va - mu_y) / sd_y)
    best, best_state, bad = np.inf, None, 0
    n = len(yt)
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n, device=device)
        for b in range(0, n, 256):
            i = perm[b:b + 256]
            opt.zero_grad()
            loss = nn.functional.mse_loss(model(s_tr[i], x_tr[i]), yt[i])
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            v = nn.functional.mse_loss(model(s_va, x_va), yv).item()
        if v < best - 1e-5:
            best, bad = v, 0
            best_state = {k: t.detach().clone() for k, t in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    model.eval()
    preds = {}
    with torch.no_grad():
        for k, (seq, st) in tests.items():
            s, x = prep(seq, st)
            preds[k] = model(s, x).cpu().numpy() * sd_y + mu_y
    return model, preds, {"best_val_mse_std": best, "epochs_run": ep + 1}
