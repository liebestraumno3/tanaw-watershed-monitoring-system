from contextlib import asynccontextmanager
import json
import logging
import os
from pathlib import Path
import time
import traceback
from uuid import uuid4

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from sqlalchemy import inspect, text

from app.bootstrap import bootstrap_production_db
from app.core.config import settings
from app.db.session import SessionLocal, engine

from app.api.routers import (
    auth,
    watershed,
    alerts,
    events,
    dam_levels,
    flood_reports,
    scenes,
)
from app.api.routers import (
    dashboard,
    imagery,
    notifications,
    public,
    threat_matrix,
    hydrology,
    microclimate,
)

logger = logging.getLogger(__name__)


def _check_gee_credentials_present() -> bool:
    key_path = os.getenv("GEE_SERVICE_ACCOUNT_JSON_PATH", "").strip()
    if not key_path:
        return False
    try:
        return Path(key_path).is_file()
    except OSError:
        return False


def _check_rf_model_present() -> bool:
    candidates = (
        Path("/ml/data/models/angat_rf_temporal.joblib"),
        Path(__file__).resolve().parents[2] / "ml" / "data" / "models" / "angat_rf_temporal.joblib",
    )
    for candidate in candidates:
        try:
            if candidate.is_file():
                return True
        except OSError:
            continue
    return False


@asynccontextmanager
async def lifespan(_: FastAPI):
    db = SessionLocal()
    try:
        bind = db.bind if db.bind is not None else db.get_bind()
        if bind is not None and inspect(bind).has_table("watershed_boundary"):
            bootstrap_production_db(db)
        else:
            logger.info("Skipping startup bootstrap: watershed_boundary table is not migrated yet")
    finally:
        db.close()
    yield


app = FastAPI(
    title="TANAW API",
    version="0.1.1",
    description="Deforestation and flood monitoring for Angat Watershed "
    "(Sentinel-2 + Landsat). Role scoping per cheatsheet §2.2; "
    "DENR permission matrix remains provisional pending the DENR interview.",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=list(settings.cors_origins),
    allow_credentials=True,
    allow_methods=["GET", "POST", "PATCH", "PUT", "DELETE", "OPTIONS"],
    allow_headers=["Authorization", "Content-Type", "X-Request-ID"],
)


@app.middleware("http")
async def request_context_and_security_headers(request: Request, call_next):
    incoming_request_id = request.headers.get("X-Request-ID", "").strip()
    request_id = incoming_request_id or uuid4().hex
    request.state.request_id = request_id

    start = time.perf_counter()
    response = await call_next(request)
    duration_ms = round((time.perf_counter() - start) * 1000.0, 2)

    response.headers["X-Request-ID"] = request_id
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"

    log_payload = {
        "request_id": request_id,
        "method": request.method,
        "path": request.url.path,
        "status_code": response.status_code,
        "duration_ms": duration_ms,
    }
    if settings.log_format == "json":
        logger.info(json.dumps(log_payload, sort_keys=True))
    else:
        logger.info(
            "request_id=%s method=%s path=%s status_code=%d duration_ms=%.2f",
            request_id,
            request.method,
            request.url.path,
            response.status_code,
            duration_ms,
        )
    return response


app.include_router(auth.router, prefix="/auth", tags=["auth"])
app.include_router(watershed.router, prefix="/watershed", tags=["watershed"])
app.include_router(alerts.router, prefix="/alerts", tags=["alerts"])
app.include_router(events.router, prefix="/events", tags=["events"])
app.include_router(dam_levels.router, prefix="/dam-levels", tags=["dam-levels"])
app.include_router(flood_reports.router, prefix="/flood-reports", tags=["flood-reports"])
app.include_router(scenes.router, prefix="/scenes", tags=["scenes"])
app.include_router(dashboard.router, prefix="/dashboard", tags=["dashboard"])
app.include_router(imagery.router, prefix="/imagery", tags=["imagery"])
app.include_router(notifications.router, prefix="/notifications", tags=["notifications"])
app.include_router(public.router, prefix="/public", tags=["public"])
app.include_router(threat_matrix.router, prefix="/threat-matrix", tags=["threat-matrix"])
app.include_router(hydrology.router, prefix="/hydrology", tags=["hydrology"])
app.include_router(
    microclimate.router,
    prefix="/environmental-alerts",
    tags=["environmental-alerts"],
)


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    logger.error("Unhandled exception: %s", traceback.format_exc())
    return JSONResponse(
        status_code=500,
        content={"detail": "Internal server error"},
    )


@app.get("/health", tags=["system"])
def health():
    return {"status": "ok"}


@app.get("/ready", tags=["system"])
def ready():
    """Readiness probe verifying database connectivity plus non-blocking diagnostics."""
    try:
        with engine.connect() as connection:
            connection.execute(text("SELECT 1"))
    except Exception as exc:
        raise HTTPException(status_code=503, detail="Database is not ready") from exc
    return {
        "status": "ready",
        "database": "ok",
        "gee_credentials_present": _check_gee_credentials_present(),
        "rf_model_present": _check_rf_model_present(),
    }
