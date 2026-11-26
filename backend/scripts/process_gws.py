"""ΔGWS = ΔTWS − ΔSM per GRACE mascon (needs processed GRACE + ERA5-Land)."""

import pandas as pd

from aquifer_pinn.data import gws

if __name__ == "__main__":
    p = gws.process()
    d = pd.read_csv(p)
    print(f"saved {p}: {len(d)} rows, {d.mascon_id.nunique()} mascons, "
          f"{d.sm_anom_mm.notna().mean():.0%} months with soil moisture")
    print(d.groupby("mascon_id")[["tws_mm", "sm_anom_mm", "gws_mm"]].std().round(1).rename(columns=lambda c: c + "_std").to_string())
