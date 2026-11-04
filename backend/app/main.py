import logging
import traceback

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from sqlalchemy import text

from app.core.config import settings
from app.db.session import engine

from app.api.routers import (
    auth,
    watershed,
    alerts,
    events,
    dam_levels,
    flood_reports,
    scenes,
)
from app.api.routers import dashboard, imagery, notifications, public

logger = logging.getLogger(__name__)


app = FastAPI(
    title="TANAW API",
    version="0.1.1",
    description="Deforestation and flood monitoring for Angat Watershed "
    "(Sentinel-2 + Landsat). Role scoping per cheatsheet §2.2; "
    "DENR permission matrix remains provisional pending the DENR interview.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=list(settings.cors_origins),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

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
    """Readiness probe that verifies the API can reach its database."""
    try:
        with engine.connect() as connection:
            connection.execute(text("SELECT 1"))
    except Exception as exc:
        raise HTTPException(status_code=503, detail="Database is not ready") from exc
    return {"status": "ready"}
