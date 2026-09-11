from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy import func
from sqlalchemy.orm import Session
from typing import List, Optional
from datetime import date, datetime, timedelta

from app.db.session import get_db
from app.core.deps import get_current_user
from app.models.models import (
    DegradationEvent, NdviScene, DamLevel, FloodReport, Alert, User,
)
from app.core.enums import Municipality
from app.schemas.imagery import (
    BeforeAfterOut, TimelineOut, TimelineNdviPoint,
    TimelineDamPoint, TimelineFloodTick,
)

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


@router.get("/before-after/{event_id}", response_model=BeforeAfterOut)
def get_before_after(
    event_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    event = (
        db.query(DegradationEvent)
        .filter(DegradationEvent.id == event_id)
        .first()
    )
    if event is None:
        raise HTTPException(status_code=404, detail="Event not found")

    scene = db.query(NdviScene).filter(NdviScene.id == event.scene_id).first()
    cloud_pct = float(scene.cloud_cover_pct) if scene else 0.0
    scene_id = event.scene_id

    return BeforeAfterOut(
        event_id=event.id,
        before_image_url=f"/placeholder-imagery/event-{event_id}-before.png",
        after_image_url=f"/placeholder-imagery/event-{event_id}-after.png",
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

    user_mun = None
    if current_user.municipality is not None:
        user_mun = current_user.municipality
    elif municipality:
        try:
            user_mun = Municipality(municipality)
        except ValueError:
            user_mun = None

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
            baseline = 0.65 - (scene.cloud_cover_pct / 400.0)
            ndvi_series.append(TimelineNdviPoint(
                date=d,
                ndvi_mean=float(baseline),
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
