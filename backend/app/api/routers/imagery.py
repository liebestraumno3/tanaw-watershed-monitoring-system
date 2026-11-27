import logging
import math
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import List, Optional

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session, joinedload

from app.core.authorization import require_event_access
from app.core.deps import get_current_user
from app.core.enums import Municipality, ProcessingStatus
from app.db.session import get_db
from app.models.models import (
    Alert,
    DamLevel,
    DegradationEvent,
    FloodReport,
    NdviScene,
    User,
)
from app.schemas.imagery import (
    BeforeAfterOut,
    TimelineDamPoint,
    TimelineFloodTick,
    TimelineNdviPoint,
    TimelineOut,
)
from app.services.ml_persistence import read_scene_metadata
from app.services.spatial_utils import resolve_municipality_scope

logger = logging.getLogger(__name__)

router = APIRouter()


def _parse_date(value: str, field: str) -> date:
    try:
        if isinstance(value, date) and not isinstance(value, datetime):
            return value
        return datetime.strptime(value, "%Y-%m-%d").date()
    except (ValueError, TypeError):
        raise HTTPException(
            status_code=422,
            detail=f"{field} must be an ISO 8601 date string (YYYY-MM-DD)",
        )


def _daily_slots(start: date, end: date) -> List[date]:
    if end < start:
        raise HTTPException(
            status_code=422,
            detail="'from' date must be earlier than or equal to 'to' date",
        )
    days: List[date] = []
    cur = start
    while cur <= end:
        days.append(cur)
        cur += timedelta(days=1)
    return days


def _is_local_raster_ref(raster_ref: Optional[str]) -> bool:
    if not raster_ref:
        return False
    return not str(raster_ref).startswith(("mock://", "http://", "https://", "gs://", "s3://"))


def _resolve_before_after_urls(
    db: Session,
    event: DegradationEvent,
    scene: Optional[NdviScene],
) -> tuple[str, str]:
    """Resolve real backend before/after imagery URLs for an event."""
    has_evidence = bool(event.evidence_image_path and str(event.evidence_image_path).strip())
    evidence_url = f"/events/{event.id}/evidence"
    fallback_scene_url = f"/scenes/{event.scene_id}/true-color"

    if (
        scene is not None
        and _is_local_raster_ref(scene.raster_ref)
        and Path(f"{scene.raster_ref}.true-color.tif").is_file()
    ):
        after_image_url = f"/scenes/{scene.id}/true-color"
    elif has_evidence:
        after_image_url = evidence_url
    else:
        after_image_url = fallback_scene_url

    before_image_url: Optional[str] = None
    if scene is not None:
        meta = read_scene_metadata(scene.raster_ref, scene.source)
        proc_meta = meta.get("processing_metadata")
        hist_raster_path = (
            proc_meta.get("historical_raster_path")
            if isinstance(proc_meta, dict)
            else None
        ) or meta.get("historical_raster_path")
        if hist_raster_path:
            hist_scene = (
                db.query(NdviScene)
                .filter(NdviScene.raster_ref == str(hist_raster_path))
                .order_by(NdviScene.id.desc())
                .first()
            )
            if hist_scene is not None:
                before_image_url = f"/scenes/{hist_scene.id}/true-color"

        if before_image_url is None and scene.capture_date is not None:
            prior_scene = (
                db.query(NdviScene)
                .filter(
                    NdviScene.id != scene.id,
                    NdviScene.processing_status == ProcessingStatus.COMPLETE,
                    NdviScene.capture_date < scene.capture_date,
                )
                .order_by(NdviScene.capture_date.desc(), NdviScene.id.desc())
                .first()
            )
            if prior_scene is not None:
                before_image_url = f"/scenes/{prior_scene.id}/true-color"

    if before_image_url is None:
        before_image_url = evidence_url if has_evidence else fallback_scene_url

    return before_image_url, after_image_url


def _resolve_scene_ndvi_mean(
    db: Session,
    scene: NdviScene,
    user_mun: Optional[Municipality],
) -> Optional[float]:
    """Resolve real mean NDVI for a scene from metadata, local NDVI raster, or events."""
    if user_mun is None:
        meta = read_scene_metadata(scene.raster_ref, scene.source)
        raw_mean = meta.get("scene_ndvi_mean")
        if raw_mean is not None and not isinstance(raw_mean, bool):
            try:
                parsed_mean = float(raw_mean)
            except (TypeError, ValueError):
                parsed_mean = None
            if parsed_mean is not None and math.isfinite(parsed_mean):
                return round(parsed_mean, 4)

    if _is_local_raster_ref(scene.raster_ref):
        ndvi_path = Path(f"{scene.raster_ref}.ndvi.tif")
        if ndvi_path.is_file():
            try:
                import numpy as np
                import rasterio

                with rasterio.open(ndvi_path) as src:
                    band = src.read(1).astype(np.float32)
                    mask = np.isfinite(band)
                    if src.nodata is not None and math.isfinite(float(src.nodata)):
                        mask &= band != np.float32(src.nodata)
                    valid = band[mask]
                    if valid.size > 0:
                        return round(float(np.mean(valid)), 4)
            except Exception as exc:
                logger.warning("Failed to read NDVI raster %s: %s", ndvi_path, exc)

    event_query = db.query(DegradationEvent).filter(DegradationEvent.scene_id == scene.id)
    if user_mun is not None:
        event_query = event_query.join(
            Alert, Alert.event_id == DegradationEvent.id
        ).filter(Alert.municipality == user_mun)

    ndvi_values: list[float] = []
    seen_event_ids: set[int] = set()
    for ev in event_query.all():
        if ev.id in seen_event_ids:
            continue
        seen_event_ids.add(ev.id)
        snapshot = ev.feature_snapshot
        if not isinstance(snapshot, dict):
            continue
        raw_ndvi = snapshot.get("ndvi")
        if raw_ndvi is None or isinstance(raw_ndvi, bool):
            continue
        try:
            parsed_ev_ndvi = float(raw_ndvi)
        except (TypeError, ValueError):
            continue
        if math.isfinite(parsed_ev_ndvi):
            ndvi_values.append(parsed_ev_ndvi)

    if ndvi_values:
        return round(sum(ndvi_values) / len(ndvi_values), 4)
    return None


@router.get("/before-after/{event_id}", response_model=BeforeAfterOut)
def get_before_after(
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

    scene = db.query(NdviScene).filter(NdviScene.id == event.scene_id).first()
    cloud_pct = float(scene.cloud_cover_pct) if scene else 0.0
    before_image_url, after_image_url = _resolve_before_after_urls(db, event, scene)

    return BeforeAfterOut(
        event_id=event.id,
        before_image_url=before_image_url,
        after_image_url=after_image_url,
        cloud_cover_pct=cloud_pct,
        ndvi_delta=float(event.ndvi_delta),
        hectares_affected=float(event.hectares_lost),
    )


@router.get("/timeline", response_model=TimelineOut)
def get_timeline(
    municipality: Optional[str] = Query(None),
    from_date: str = Query(..., alias="from"),
    to_date: str = Query(..., alias="to"),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    start = _parse_date(from_date, "from")
    end = _parse_date(to_date, "to")
    slots = _daily_slots(start, end)

    user_mun = resolve_municipality_scope(current_user, municipality)

    start_dt = datetime.combine(start, datetime.min.time())
    end_dt = datetime.combine(end, datetime.max.time())

    scene_rows = (
        db.query(NdviScene)
        .filter(NdviScene.capture_date >= start_dt, NdviScene.capture_date <= end_dt)
        .order_by(NdviScene.capture_date)
        .all()
    )
    scene_by_day: dict[date, NdviScene] = {}
    for s in scene_rows:
        d = s.capture_date.date() if hasattr(s.capture_date, "date") else s.capture_date
        scene_by_day[d] = s

    ndvi_series: List[TimelineNdviPoint] = []
    for d in slots:
        scene = scene_by_day.get(d)
        if scene is None:
            ndvi_series.append(TimelineNdviPoint(
                date=d,
                ndvi_mean=None,
                scene_id=None,
            ))
        else:
            ndvi_mean = _resolve_scene_ndvi_mean(db, scene, user_mun)
            ndvi_series.append(TimelineNdviPoint(
                date=d,
                ndvi_mean=ndvi_mean,
                scene_id=int(scene.id),
            ))

    dam_rows = (
        db.query(DamLevel)
        .filter(DamLevel.reading_date >= start_dt, DamLevel.reading_date <= end_dt)
        .order_by(DamLevel.dam_name, DamLevel.reading_date)
        .all()
    )
    dam_by_name_day: dict[tuple[str, date], DamLevel] = {}
    for r in dam_rows:
        d = r.reading_date.date() if hasattr(r.reading_date, "date") else r.reading_date
        dam_by_name_day[(r.dam_name, d)] = r

    dam_names = sorted({r.dam_name for r in dam_rows})
    if not dam_names:
        dam_names = ["Angat Dam", "Ipo Dam", "La Mesa Dam"]

    dam_series: List[TimelineDamPoint] = []
    for name in dam_names:
        for d in slots:
            reading = dam_by_name_day.get((name, d))
            if reading is None:
                dam_series.append(TimelineDamPoint(
                    date=d,
                    dam_name=name,
                    level_m=None,
                    source_url=None,
                ))
            else:
                dam_series.append(TimelineDamPoint(
                    date=d,
                    dam_name=name,
                    level_m=float(reading.level_m),
                    source_url=reading.source_url,
                ))

    flood_q = db.query(FloodReport).filter(
        FloodReport.report_date >= start_dt,
        FloodReport.report_date <= end_dt,
    )
    if user_mun is not None:
        flood_q = flood_q.filter(FloodReport.municipality == user_mun)
    flood_reports = flood_q.order_by(FloodReport.report_date).all()

    flood_ticks: List[TimelineFloodTick] = []
    for f in flood_reports:
        report_d = (
            f.report_date.date()
            if hasattr(f.report_date, "date")
            else f.report_date
        )
        mun_str = (
            f.municipality.value
            if hasattr(f.municipality, "value")
            else str(f.municipality)
        )
        flood_ticks.append(TimelineFloodTick(
            report_date=report_d,
            municipality=mun_str,
            barangay=f.barangay,
            flood_depth_ft=float(f.flood_depth_ft) if f.flood_depth_ft is not None else None,
            source_url=f.source_url,
        ))

    mun_str_out: Optional[str] = None
    if user_mun is not None:
        mun_str_out = user_mun.value if hasattr(user_mun, "value") else str(user_mun)
    elif municipality:
        mun_str_out = municipality

    return TimelineOut(
        municipality=mun_str_out,
        from_date=start,
        to_date=end,
        ndvi_series=ndvi_series,
        dam_series=dam_series,
        flood_ticks=flood_ticks,
    )
