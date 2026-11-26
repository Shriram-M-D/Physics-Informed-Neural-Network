"""FastAPI app implementing docs/api/API_CONTRACT.md (read-only, serves precomputed results).

Run:  uvicorn aquifer_pinn.api.main:app --reload --port 8000     (from backend/)
Docs: http://localhost:8000/docs
"""

from __future__ import annotations

import os
import re

from fastapi import APIRouter, FastAPI, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException

from aquifer_pinn.api import store

MONTH = re.compile(r"^\d{4}-(0[1-9]|1[0-2])$")


class APIError(Exception):
    def __init__(self, status: int, code: str, message: str):
        self.status, self.code, self.message = status, code, message


def _err(status: int, code: str, message: str) -> JSONResponse:
    return JSONResponse(status_code=status, content={"error": {"code": code, "message": message}})


def _month(value: str | None, name: str) -> str | None:
    if value is not None and not MONTH.match(value):
        raise APIError(400, "bad_request", f"{name} must be YYYY-MM, got {value!r}")
    return value


app = FastAPI(title="AquiferPINN API", version=store.CONTRACT_VERSION)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in os.getenv("API_CORS_ORIGINS", "http://localhost:5173").split(",") if o.strip()],
    allow_methods=["GET"],
    allow_headers=["*"],
)


@app.exception_handler(APIError)
async def _api_error(_: Request, e: APIError):
    return _err(e.status, e.code, e.message)


@app.exception_handler(store.NotAvailable)
async def _not_available(_: Request, e: store.NotAvailable):
    return _err(404, "not_available", str(e))


@app.exception_handler(HTTPException)
async def _http_error(_: Request, e: HTTPException):
    return _err(e.status_code, "not_found" if e.status_code == 404 else "http_error", str(e.detail))


@app.exception_handler(RequestValidationError)
async def _validation(_: Request, e: RequestValidationError):
    return _err(422, "validation_error", "; ".join(f"{'.'.join(map(str, x['loc']))}: {x['msg']}" for x in e.errors()))


v1 = APIRouter(prefix="/api/v1")


@v1.get("/health")
def health():
    return {"status": "ok", "contract_version": store.CONTRACT_VERSION}


@v1.get("/meta")
def meta():
    return store.meta()


@v1.get("/benchmarks")
def benchmarks():
    return store.benchmarks()


@v1.get("/wells")
def wells():
    return store.wells_geojson()


@v1.get("/wells/{well_id}/timeseries")
def well_timeseries(well_id: str, models: str = "", start: str | None = None, end: str | None = None):
    try:
        return store.well_timeseries(
            well_id, [m for m in models.split(",") if m], _month(start, "start"), _month(end, "end")
        )
    except KeyError:
        raise APIError(404, "not_found", f"unknown well_id {well_id!r}")


@v1.get("/mascons")
def mascons(date: str = Query(..., description="YYYY-MM"), model: str | None = None):
    return store.mascons(_month(date, "date"))


# Endpoints whose data comes from trained models (Phases 6–7): defined now so the frontend gets
# the contract's error shape instead of a bare 404.
def _pending(what: str):
    raise APIError(404, "not_available", f"{what} not produced yet (needs trained models)")


@v1.get("/grid/{variable}")
def grid(variable: str, date: str = Query(...), model: str | None = None):
    if variable not in {v["id"] for v in store.VARIABLES}:
        raise APIError(400, "bad_request", f"unknown variable {variable!r}")
    _month(date, "date")
    return store.grid(variable, date, model)


@v1.get("/forecast")
def forecast(issue_date: str = Query(...), lead: int = Query(1, ge=1, le=3), variable: str = "gws_anomaly"):
    _month(issue_date, "issue_date")
    _pending("forecast")


@v1.get("/drought/alerts")
def drought_alerts(issue_date: str = Query(...)):
    _month(issue_date, "issue_date")
    _pending("drought alerts")


@v1.get("/metrics")
def metrics(split: str = "test"):
    return store.metrics(split)


@v1.get("/runs")
def runs():
    return store.runs()


@v1.get("/runs/{run_id}/losses")
def run_losses(run_id: str):
    try:
        return store.run_losses(run_id)
    except KeyError:
        raise APIError(404, "not_found", f"unknown run_id {run_id!r} or run has no losses")


app.include_router(v1)
