"""Download Copernicus DEM GLO-90 tiles for Karnataka (no account), build the 0.05° elevation
grid, and add ground elevation + hydraulic head to the processed well tables (if present)."""

from aquifer_pinn.data import dem

if __name__ == "__main__":
    for k, p in dem.process().items():
        print(f"{k}: {p}")
