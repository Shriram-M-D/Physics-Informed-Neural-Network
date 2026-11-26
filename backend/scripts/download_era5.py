"""Download ERA5-Land monthly means for Karnataka (needs CDSAPI_KEY in backend/.env), then process."""

import argparse

from aquifer_pinn.config import TIME_END, TIME_START
from aquifer_pinn.data import era5

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default=TIME_START)
    ap.add_argument("--end", default=TIME_END)
    a = ap.parse_args()
    era5.download(start=a.start, end=a.end)
    print(f"processed: {era5.process()}")
