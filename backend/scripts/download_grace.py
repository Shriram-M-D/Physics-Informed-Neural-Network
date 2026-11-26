"""Download JPL GRACE/GRACE-FO RL06.3 CRI mascons (needs NASA Earthdata login in backend/.env),
then cut Karnataka and build the mascon tables."""

from aquifer_pinn.data import grace

if __name__ == "__main__":
    for p in grace.download():
        print(f"downloaded {p}")
    for k, p in grace.process().items():
        print(f"{k}: {p}")
