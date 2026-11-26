"""FastAPI router for Dynamic Hydrological Runoff Simulator endpoints."""
from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session, joinedload

from app.core.authorization import require_event_access, require_reviewer
from app.core.deps import get_current_user
from app.core.enums import RunoffRiskTier
from app.db.session import get_db
from app.models.models import DegradationEvent, User
from app.schemas.hydrology import (
    HydrologyEventDossierOut,
    HydrologyFeatureCollection,
    HydrologySimulationResultOut,
    HydrologySummaryOut,
    RunoffSimulateRequest,
)
from app.services.hydrology import (
    execute_interactive_simulation,
    get_event_hydrology_dossier,
    get_hydrology_summary,
    list_runoff_simulations,
)
from app.services.spatial_utils import resolve_municipality_scope

router = APIRouter()


@router.get("/simulations", response_model=HydrologyFeatureCollection)
def get_hydrology_simulations(
    municipality: Optional[str] = Query(None),
    scenario_name: Optional[str] = Query(None),
    risk_tier: Optional[str] = Query(None),
    event_id: Optional[int] = Query(None, ge=1),
    limit: int = Query(200, ge=1, le=1000),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> HydrologyFeatureCollection:
    """List persisted hydrological runoff simulations as a GeoJSON FeatureCollection."""
    scoped_mun = resolve_municipality_scope(current_user, municipality)

    tier_enum: RunoffRiskTier | None = None
    if risk_tier is not None and risk_tier.strip():
        try:
            tier_enum = RunoffRiskTier(risk_tier.strip().lower())
        except ValueError as exc:
            valid = ", ".join(t.value for t in RunoffRiskTier)
            raise HTTPException(
                status_code=422,
                detail=f"Invalid risk_tier '{risk_tier}'. Valid options: {valid}",
            ) from exc

    return list_runoff_simulations(
        db,
        municipality=scoped_mun,
        scenario_name=scenario_name.strip() if scenario_name else None,
        risk_tier=tier_enum,
        event_id=event_id,
        limit=limit,
    )


@router.get("/simulations/{event_id}", response_model=HydrologyEventDossierOut)
def get_hydrology_simulation_for_event(
    event_id: int,
    scenario_name: str = Query("habagat_heavy"),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> HydrologyEventDossierOut:
    """Return persisted or freshly computed hydrology dossier and all 3 monsoon presets."""
    event = (
        db.query(DegradationEvent)
        .options(joinedload(DegradationEvent.alerts))
        .filter(DegradationEvent.id == event_id)
        .first()
    )
    if event is None:
        raise HTTPException(status_code=404, detail="Event not found")
    require_event_access(current_user, event)

    return get_event_hydrology_dossier(db, event, scenario_name=scenario_name)


@router.post("/simulate", response_model=HydrologySimulationResultOut)
def simulate_hydrology_runoff(
    payload: RunoffSimulateRequest,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> HydrologySimulationResultOut:
    """Run an interactive or event-linked hydrological runoff simulation."""
    if payload.persist:
        require_reviewer(current_user)
        if payload.event_id is None:
            raise HTTPException(
                status_code=422,
                detail="event_id is required when persist=True",
            )

    event: DegradationEvent | None = None
    if payload.event_id is not None:
        event = (
            db.query(DegradationEvent)
            .options(joinedload(DegradationEvent.alerts))
            .filter(DegradationEvent.id == payload.event_id)
            .first()
        )
        if event is None:
            raise HTTPException(status_code=404, detail="Event not found")
        require_event_access(current_user, event)

    scoped_mun = resolve_municipality_scope(current_user, payload.municipality)

    if event is None and payload.hectares_lost is None and payload.geometry is None:
        raise HTTPException(
            status_code=422,
            detail="Provide event_id, hectares_lost, or geometry to simulate runoff",
        )

    if payload.geometry is not None:
        from shapely.geometry import shape

        try:
            shp = shape(payload.geometry)
        except Exception as exc:
            raise HTTPException(status_code=422, detail=f"Invalid GeoJSON geometry: {exc}") from exc
        if shp.is_empty or shp.geom_type not in {"Polygon", "MultiPolygon"}:
            raise HTTPException(
                status_code=422,
                detail="Geometry must be a non-empty GeoJSON Polygon or MultiPolygon",
            )

    return execute_interactive_simulation(
        db,
        payload,
        event=event,
        municipality_scope=scoped_mun,
    )


@router.get("/summary", response_model=HydrologySummaryOut)
def get_hydrology_summary_metrics(
    municipality: Optional[str] = Query(None),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> HydrologySummaryOut:
    """Return aggregate hydrological flash-flood metrics scoped by municipality."""
    scoped_mun = resolve_municipality_scope(current_user, municipality)
    return get_hydrology_summary(db, municipality=scoped_mun)
