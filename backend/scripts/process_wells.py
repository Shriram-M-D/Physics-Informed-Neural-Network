"""Clean, aggregate and split the manually downloaded India-WRIS well exports (data/raw/wells/)."""

from aquifer_pinn.data import wells

if __name__ == "__main__":
    for k, p in wells.process().items():
        print(f"{k}: {p}")
