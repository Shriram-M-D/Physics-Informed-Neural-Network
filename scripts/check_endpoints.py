#!/usr/bin/env python3
"""Ping every endpoint of the dashboard API and report PASS/FAIL.

Usage:
    python scripts/check_endpoints.py                     # http://127.0.0.1:8010
    python scripts/check_endpoints.py --base-url http://127.0.0.1:9000

Exit code 0 when every endpoint answers, 1 otherwise.
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.error
import urllib.parse
import urllib.request

STATIC_PATHS = [
    "/",
    "/api/health",
    "/api/overview",
    "/api/stations",
    "/api/districts",
    "/api/hydrogeology",
    "/api/models",
    "/api/predictions",
    "/api/forecast",
    "/api/risk",
    "/api/insights",
    "/api/station_grid",
    "/api/geo/karnataka",
    "/api/geo/aquifer",
]


def fetch(base: str, path: str, timeout: float = 60.0):
    url = base + path
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        return resp.status, resp.read()


def main() -> int:
    ap = argparse.ArgumentParser(description="Check every dashboard API endpoint.")
    ap.add_argument("--base-url", default="http://127.0.0.1:8010")
    args = ap.parse_args()
    base = args.base_url.rstrip("/")

    results: list[tuple[str, object, int, bool, str]] = []

    def check(path: str) -> None:
        try:
            status, body = fetch(base, path)
            results.append((path, status, len(body), status == 200 and len(body) > 0, ""))
        except urllib.error.HTTPError as exc:
            results.append((path, exc.code, 0, False, "HTTP error"))
        except Exception as exc:  # connection refused, timeout, ...
            results.append((path, "-", 0, False, type(exc).__name__))

    for path in STATIC_PATHS:
        check(path)

    # Parameterised endpoints: take a real id/name from the list endpoints.
    try:
        _, body = fetch(base, "/api/stations")
        sid = json.loads(body)["stations"][0]["station_id"]
        check("/api/station/" + urllib.parse.quote(str(sid)))
    except Exception as exc:
        results.append(("/api/station/{id}", "-", 0, False, f"no station list ({type(exc).__name__})"))

    try:
        _, body = fetch(base, "/api/districts")
        name = json.loads(body)["districts"][0]["district"]
        q = urllib.parse.quote(str(name))
        check("/api/district/" + q)
        check(f"/api/rainfall/lag?group=district&name={q}")
    except Exception as exc:
        results.append(("/api/district/{name}", "-", 0, False, f"no district list ({type(exc).__name__})"))

    width = max(len(r[0]) for r in results)
    failed = 0
    for path, status, size, ok, note in results:
        mark = "PASS" if ok else "FAIL"
        print(f"  {mark}  {path:<{width}}  status={status}  bytes={size}  {note}".rstrip())
        if not ok:
            failed += 1

    print(f"\n  {len(results) - failed}/{len(results)} endpoints answered OK")
    if failed:
        print("  Some endpoints failed. Look at the server log for the cause.")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
