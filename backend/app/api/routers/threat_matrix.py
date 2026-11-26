"""FastAPI router for Predictive Illegal Logging Threat Matrix endpoints."""
from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, Body, Depends, Query
from sqlalchemy.orm import Session

from app.core.authorization import require_reviewer
from app.core.deps import get_current_user
from app.core.enums import ThreatTier
from app.db.session import get_db
from app.models.models import User
from app.schemas.threat_matrix import (
    CorridorFeatureCollection,
    ThreatHeatmapFeatureCollection,
    ThreatRecomputeOut,
    ThreatRecomputeRequest,
    ThreatSummaryOut,
)
from app.services.spatial_utils import resolve_municipality_scope
from app.services.threat_matrix import (
    get_threat_heatmap,
    get_threat_summary,
    list_access_corridors_geojson,
    recompute_threat_zones,
)

router = APIRouter()


@router.get("/heatmap", response_model=ThreatHeatmapFeatureCollection)
def get_heatmap(
    municipality: Optional[str] = Query(None),
    min_tier: Optional[ThreatTier] = Query(None),
    min_score: Optional[float] = Query(None, ge=0.0, le=1.0),
    cell_size_m: int = Query(500, ge=250, le=2000),
    lookback_days: int = Query(90, ge=30, le=365),
    limit: int = Query(400, ge=1, le=1000),
    recompute: bool = Query(False),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> ThreatHeatmapFeatureCollection:
    """Return predictive illegal-logging threat matrix cells as GeoJSON."""
    del recompute  # Live evaluation always reflects current corridors & events.
    scoped_mun = resolve_municipality_scope(current_user, municipality)
    effective_tier = (
        ThreatTier.MODERATE
        if (min_tier is None and min_score is None)
        else min_tier
    )
    return get_threat_heatmap(
        db,
        municipality=scoped_mun,
        min_tier=effective_tier,
        min_score=min_score,
        cell_size_m=cell_size_m,
        lookback_days=lookback_days,
        limit=limit,
    )


@router.get("/imminent", response_model=ThreatHeatmapFeatureCollection)
def get_imminent_zones(
    municipality: Optional[str] = Query(None),
    cell_size_m: int = Query(500, ge=250, le=2000),
    lookback_days: int = Query(90, ge=30, le=365),
    limit: int = Query(400, ge=1, le=1000),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> ThreatHeatmapFeatureCollection:
    """Return imminent-tier (threat_score >= 0.75) threat cells as GeoJSON."""
    scoped_mun = resolve_municipality_scope(current_user, municipality)
    return get_threat_heatmap(
        db,
        municipality=scoped_mun,
        min_tier=ThreatTier.IMMINENT,
        min_score=None,
        cell_size_m=cell_size_m,
        lookback_days=lookback_days,
        limit=limit,
    )


@router.get("/summary", response_model=ThreatSummaryOut)
def get_summary(
    municipality: Optional[str] = Query(None),
    cell_size_m: int = Query(500, ge=250, le=2000),
    lookback_days: int = Query(90, ge=30, le=365),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> ThreatSummaryOut:
    """Return aggregated threat tier counts, municipality stats, and top hotspots."""
    scoped_mun = resolve_municipality_scope(current_user, municipality)
    return get_threat_summary(
        db,
        municipality=scoped_mun,
        cell_size_m=cell_size_m,
        lookback_days=lookback_days,
    )


@router.post("/recompute", response_model=ThreatRecomputeOut)
def recompute_matrix(
    municipality: Optional[str] = Query(None),
    cell_size_m: int = Query(500, ge=250, le=2000),
    lookback_days: int = Query(90, ge=30, le=365),
    payload: Optional[ThreatRecomputeRequest] = Body(default=None),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> ThreatRecomputeOut:
    """Recompute and persist threat_zones snapshot (requires reviewer/admin role)."""
    require_reviewer(current_user)
    scoped_mun = resolve_municipality_scope(current_user, municipality)
    effective_cell_size = payload.cell_size_m if payload is not None else cell_size_m
    effective_lookback = payload.lookback_days if payload is not None else lookback_days
    return recompute_threat_zones(
        db,
        municipality=scoped_mun,
        cell_size_m=effective_cell_size,
        lookback_days=effective_lookback,
    )


@router.get("/corridors", response_model=CorridorFeatureCollection)
def get_corridors(
    municipality: Optional[str] = Query(None),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> CorridorFeatureCollection:
    """Return access corridors as a GeoJSON FeatureCollection for map overlay."""
    scoped_mun = resolve_municipality_scope(current_user, municipality)
    return list_access_corridors_geojson(db, municipality=scoped_mun)
