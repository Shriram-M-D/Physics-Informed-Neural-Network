import numpy as np
import pandas as pd

from aquifer_pinn.evaluation import ggdi as G


def _series(n=120, rho=0.8, seed=0):
    rng = np.random.default_rng(seed)
    months = pd.period_range("2005-01", periods=n, freq="M").strftime("%Y-%m")
    x = np.zeros(n)
    for t in range(1, n):
        x[t] = rho * x[t - 1] + rng.normal()
    season = 50 * np.sin(2 * np.pi * np.arange(n) / 12)
    return pd.DataFrame({"mascon_id": 1, "month": months, "gws_mm": season + 20 * x})


def test_ggdi_is_standardised_and_deseasonalised():
    g = G.ggdi(_series())
    assert abs(g.ggdi.mean()) < 1e-9 and abs(g.ggdi.std() - 1) < 1e-9
    assert g.groupby(g.month.str[5:7]).dev_mm.mean().abs().max() < 1e-9


def test_damped_persistence_recovers_ar1():
    g = G.ggdi(_series(n=2000, rho=0.8))
    rho, sd = G.fit_damped(G.lead_pairs(g, 1))
    assert abs(rho - 0.8) < 0.05
    ev = G.evaluate(G.lead_pairs(g, 1), rho, sd)
    assert ev["skill_vs_persistence"] > 0 and 0.85 < ev["coverage_90"] < 0.95


def test_lead_pairs_respect_gaps():
    g = G.ggdi(_series(n=24)).drop(index=[5])  # one missing month
    p = G.lead_pairs(g, 1)
    assert len(p) == 24 - 1 - 2
