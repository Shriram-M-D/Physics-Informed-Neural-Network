"""Check that the NASA Earthdata and Copernicus CDS credentials in backend/.env work.
Prints only pass/fail — never the credentials."""

from __future__ import annotations

import os

import aquifer_pinn.config  # noqa: F401  (loads backend/.env)


def check_earthdata() -> None:
    import earthaccess

    auth = earthaccess.login(strategy="environment")
    if not auth.authenticated:
        raise RuntimeError("login rejected")
    from aquifer_pinn.data.grace import SHORT_NAME

    hits = earthaccess.search_data(short_name=SHORT_NAME, count=1)
    print(f"Earthdata: OK (login accepted; {SHORT_NAME}: {len(hits)} granule found)")


def check_cds() -> None:
    import requests

    url = os.environ.get("CDSAPI_URL", "https://cds.climate.copernicus.eu/api").rstrip("/")
    r = requests.get(f"{url}/retrieve/v1/jobs?limit=1", headers={"PRIVATE-TOKEN": os.environ["CDSAPI_KEY"]}, timeout=60)
    if r.status_code == 200:
        print("CDS: OK (token accepted)")
    else:
        raise RuntimeError(f"HTTP {r.status_code}: {r.text[:200]}")


if __name__ == "__main__":
    for name, fn in [("Earthdata", check_earthdata), ("CDS", check_cds)]:
        try:
            fn()
        except Exception as e:  # report and continue
            print(f"{name}: FAILED - {type(e).__name__}: {e}")
