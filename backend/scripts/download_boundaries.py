"""Download India state boundaries (geoBoundaries, no account) and save the Karnataka polygon."""

from aquifer_pinn.data.boundaries import save_state_boundary

if __name__ == "__main__":
    print(f"saved {save_state_boundary('Karnataka')}")
