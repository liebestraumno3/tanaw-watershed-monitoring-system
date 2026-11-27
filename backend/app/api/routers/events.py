import json
from pathlib import Path
from typing import Any, List, Optional

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import FileResponse
from geoalchemy2.shape import to_shape
from sqlalchemy.orm import Session, joinedload

from app.core.authorization import require_event_access, require_reviewer
from app.core.deps import get_current_user
from app.core.enums import DetectorLayer, EventStatus
from app.db.session import get_db
from app.models.models import Alert, DamLevel, DegradationEvent, FloodReport, User
from app.schemas.events import (
    DamCorrelationItem,
    EventDetail,
    EventListItem,
    EventStatusUpdate,
    FloodCorrelationItem,
)
from app.services import raster_storage

router = APIRouter()

VALID_TRANSITIONS = {
    EventStatus.NEW: {EventStatus.UNDER_REVIEW, EventStatus.DISMISSED, EventStatus.FALSE_POSITIVE},
    EventStatus.UNDER_REVIEW: {EventStatus.CONFIRMED, EventStatus.DISMISSED, EventStatus.FALSE_POSITIVE},
    EventStatus.CONFIRMED: set(),
    EventStatus.DISMISSED: set(),
    EventStatus.FALSE_POSITIVE: set(),
}


def _mun_value(value) -> Optional[str]:
    if value is None:
        return None
    return value.value if hasattr(value, "value") else str(value)


def _event_response(event: DegradationEvent) -> EventDetail:
    from shapely.geometry import mapping

    return EventDetail(
        id=event.id,
        scene_id=event.scene_id,
        geometry=mapping(to_shape(event.geometry)),
        hectares_lost=event.hectares_lost,
        ndvi_delta=event.ndvi_delta,
        detector_layer=event.detector_layer.value if hasattr(event.detector_layer, "value") else str(event.detector_layer),
        confidence_score=event.confidence_score,
        status=event.status.value if hasattr(event.status, "value") else str(event.status),
        reviewed=bool(event.reviewed),
        slope_deg=event.slope_deg,
        elevation_m=event.elevation_m,
        rainfall_7d_mm=event.rainfall_7d_mm,
        rainfall_30d_mm=event.rainfall_30d_mm,
        compound_hazard_score=event.compound_hazard_score,
        thermal_hotspot_detected=event.thermal_hotspot_detected,
        embedding_drift_score=event.embedding_drift_score,
        evidence_image_path=event.evidence_image_path,
        feature_snapshot=(
            event.feature_snapshot if isinstance(event.feature_snapshot, dict) else None
        ),
        alerts=event.alerts or [],
        dam_correlations=[],
        flood_correlations=[],
    )


def _event_list_item(event: DegradationEvent) -> EventListItem:
    from shapely.geometry import mapping

    return EventListItem(
        id=event.id,
        scene_id=event.scene_id,
        geometry=mapping(to_shape(event.geometry)),
        hectares_lost=event.hectares_lost,
        ndvi_delta=event.ndvi_delta,
        detector_layer=event.detector_layer.value if hasattr(event.detector_layer, "value") else str(event.detector_layer),
        confidence_score=event.confidence_score,
        status=event.status.value if hasattr(event.status, "value") else str(event.status),
        reviewed=bool(event.reviewed),
        compound_hazard_score=event.compound_hazard_score,
        thermal_hotspot_detected=event.thermal_hotspot_detected,
        evidence_image_path=event.evidence_image_path,
    )


def _parse_int_id_list(raw: Any) -> list[int]:
    """Parse a list/tuple or JSON-encoded array string into integer IDs."""
    if raw is None:
        return []
    items: Any = raw
    if isinstance(raw, str):
        text = raw.strip()
        if not text:
            return []
        try:
            items = json.loads(text)
        except (ValueError, TypeError):
            return []
    if not isinstance(items, (list, tuple)):
        return []
    return [item for item in items if isinstance(item, int) and not isinstance(item, bool)]


def _build_co_occurrence_rows(
    db: Session, event: DegradationEvent,
) -> tuple[List[DamCorrelationItem], List[FloodCorrelationItem]]:
    dam_rows: List[DamCorrelationItem] = []
    flood_rows: List[FloodCorrelationItem] = []

    alerts = event.alerts or []
    dam_ids: List[int] = []
    flood_ids: List[int] = []
    for a in alerts:
        dam_ids.extend(_parse_int_id_list(a.correlated_dam_ids))
        flood_ids.extend(_parse_int_id_list(a.correlated_flood_ids))

    unique_dam_ids = list(dict.fromkeys(dam_ids))
    unique_flood_ids = list(dict.fromkeys(flood_ids))

    if unique_dam_ids:
        dams = db.query(DamLevel).filter(DamLevel.id.in_(unique_dam_ids)).all()
        dam_by_id = {d.id: d for d in dams}
        for did in unique_dam_ids:
            d = dam_by_id.get(did)
            if d is None:
                continue
            dam_rows.append(DamCorrelationItem(
                label="co-occurrence",
                dam_reading_id=d.id,
                dam_name=d.dam_name,
                level_m=d.level_m,
                reading_date=d.reading_date,
                source_url=d.source_url,
            ))

    if unique_flood_ids:
        floods = db.query(FloodReport).filter(FloodReport.id.in_(unique_flood_ids)).all()
        flood_by_id = {f.id: f for f in floods}
        for fid in unique_flood_ids:
            f = flood_by_id.get(fid)
            if f is None:
                continue
            flood_rows.append(FloodCorrelationItem(
                label="co-occurrence",
                flood_report_id=f.id,
                municipality=_mun_value(f.municipality),
                barangay=f.barangay,
                report_date=f.report_date,
                flood_depth_ft=f.flood_depth_ft,
                source_url=f.source_url,
            ))

    return dam_rows, flood_rows


@router.get("", response_model=list[EventListItem])
def list_events(
    municipality: Optional[str] = Query(None),
    status: Optional[str] = Query(None),
    detector_layer: Optional[str] = Query(None),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    query = db.query(DegradationEvent).join(Alert, Alert.event_id == DegradationEvent.id, isouter=True)

    if current_user.municipality is not None:
        query = query.filter(Alert.municipality == current_user.municipality)
    elif municipality:
        query = query.filter(Alert.municipality == municipality)

    if status:
        try:
            query = query.filter(DegradationEvent.status == EventStatus(status))
        except ValueError:
            raise HTTPException(status_code=422, detail=f"Invalid status filter: {status}")

    if detector_layer:
        try:
            query = query.filter(DegradationEvent.detector_layer == DetectorLayer(detector_layer))
        except ValueError:
            valid = [e.value for e in DetectorLayer]
            raise HTTPException(
                status_code=422,
                detail=f"Invalid detector_layer: {detector_layer}. Allowed: {valid}",
            )

    return [_event_list_item(event) for event in query.distinct().all()]


@router.get("/{event_id}", response_model=EventDetail)
def get_event(
    event_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    event = (
        db.query(DegradationEvent)
        .options(joinedload(DegradationEvent.alerts))
        .filter(DegradationEvent.id == event_id)
        .first()
    )
    if event is None:
        raise HTTPException(status_code=404, detail="Event not found")
    require_event_access(current_user, event)

    dam_corr, flood_corr = _build_co_occurrence_rows(db, event)

    response = _event_response(event)
    response.dam_correlations = dam_corr
    response.flood_correlations = flood_corr
    return response


@router.get("/{event_id}/evidence")
def get_event_evidence_image(
    event_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """Serve the stored Before-vs-After evidence card PNG for an authorized event."""
    event = (
        db.query(DegradationEvent)
        .options(joinedload(DegradationEvent.alerts), joinedload(DegradationEvent.scene))
        .filter(DegradationEvent.id == event_id)
        .first()
    )
    if event is None:
        raise HTTPException(status_code=404, detail="Event not found")
    require_event_access(current_user, event)

    raw_path = (event.evidence_image_path or "").strip()
    if not raw_path:
        raise HTTPException(status_code=404, detail="Evidence image is not available")
    resolved_path = Path(raw_path).resolve()
    allowed_roots = [raster_storage.get_raster_storage_root().resolve()]
    if event.scene is not None and event.scene.raster_ref and "://" not in event.scene.raster_ref:
        allowed_roots.append(Path(event.scene.raster_ref).resolve().parent)
    if not any(root in resolved_path.parents for root in allowed_roots) or not resolved_path.is_file():
        raise HTTPException(status_code=404, detail="Evidence image is not available")

    return FileResponse(resolved_path, media_type="image/png", filename=resolved_path.name)


@router.patch("/{event_id}", response_model=EventDetail)
def update_event_status(
    event_id: int,
    payload: EventStatusUpdate,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    event = db.query(DegradationEvent).filter(DegradationEvent.id == event_id).first()
    if event is None:
        raise HTTPException(status_code=404, detail="Event not found")
    require_reviewer(current_user)
    event.alerts = db.query(Alert).filter(Alert.event_id == event.id).all()
    require_event_access(current_user, event)

    if payload.status is None and payload.reviewed is None:
        raise HTTPException(
            status_code=422,
            detail="Either 'status' or 'reviewed' (or both) must be provided",
        )

    if payload.status is not None:
        try:
            new_status = EventStatus(payload.status)
        except ValueError:
            raise HTTPException(status_code=422, detail=f"Invalid status: {payload.status}")

        allowed = VALID_TRANSITIONS.get(event.status, set())
        if new_status not in allowed:
            raise HTTPException(
                status_code=400,
                detail=f"Cannot transition from {event.status.value} to {new_status.value}",
            )
        event.status = new_status

    if payload.reviewed is not None:
        event.reviewed = bool(payload.reviewed)

    db.commit()
    db.refresh(event)

    dam_corr, flood_corr = _build_co_occurrence_rows(db, event)
    response = _event_response(event)
    response.dam_correlations = dam_corr
    response.flood_correlations = flood_corr
    return response
