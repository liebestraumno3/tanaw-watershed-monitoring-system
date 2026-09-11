from fastapi import APIRouter, Depends, Query
from sqlalchemy import func
from sqlalchemy.orm import Session
from datetime import datetime
from typing import Optional, List

from app.db.session import get_db
from app.core.deps import get_current_user
from app.models.models import Alert, DegradationEvent, DamLevel, User
from app.core.enums import AlertStatus, Municipality, AlertSeverity, DetectorLayer
from app.schemas.dashboard import (
    DashboardSummaryOut, DashboardDamLevel, SeverityBreakdown, DashboardMapPin,
)

router = APIRouter()


def _mun_enum_from_user(user: User) -> Optional[Municipality]:
    if user.municipality is None:
        return None
    if isinstance(user.municipality, Municipality):
        return user.municipality
    try:
        return Municipality(user.municipality)
    except ValueError:
        return None


def _compute_overall_severity(
    normal: int, watch: int, elevated: int,
) -> str:
    if elevated > 0:
        return "elevated"
    if watch > 0:
        return "watch"
    return "normal"


@router.get("/summary", response_model=DashboardSummaryOut)
def get_dashboard_summary(
    municipality: Optional[str] = Query(None),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    alert_query = db.query(Alert).filter(Alert.status != AlertStatus.ACKNOWLEDGED)

    user_mun = _mun_enum_from_user(current_user)
    if user_mun is not None:
        alert_query = alert_query.filter(Alert.municipality == user_mun)
    elif municipality:
        try:
            alert_query = alert_query.filter(Alert.municipality == Municipality(municipality))
        except ValueError:
            pass

    active_alerts = alert_query.all()
    active_alerts_count = len(active_alerts)

    severity_breakdown = SeverityBreakdown(
        normal=sum(1 for a in active_alerts if a.severity == AlertSeverity.NORMAL),
        watch=sum(1 for a in active_alerts if a.severity == AlertSeverity.WATCH),
        elevated=sum(1 for a in active_alerts if a.severity == AlertSeverity.ELEVATED),
    )

    now = datetime.utcnow()
    month_start = now.replace(day=1, hour=0, minute=0, second=0, microsecond=0)

    hectares_query = (
        db.query(func.coalesce(func.sum(DegradationEvent.hectares_lost), 0.0))
        .join(Alert, Alert.event_id == DegradationEvent.id)
        .filter(Alert.generated_at >= month_start)
    )
    if user_mun is not None:
        hectares_query = hectares_query.filter(Alert.municipality == user_mun)
    elif municipality:
        try:
            hectares_query = hectares_query.filter(Alert.municipality == Municipality(municipality))
        except ValueError:
            pass
    hectares_lost_this_month = float(hectares_query.scalar() or 0.0)

    subq = (
        db.query(
            DamLevel.dam_name,
            func.max(DamLevel.reading_date).label("latest_date"),
        )
        .group_by(DamLevel.dam_name)
        .subquery()
    )
    latest_readings = (
        db.query(DamLevel)
        .join(
            subq,
            (DamLevel.dam_name == subq.c.dam_name)
            & (DamLevel.reading_date == subq.c.latest_date),
        )
        .all()
    )

    overall = _compute_overall_severity(
        severity_breakdown.normal,
        severity_breakdown.watch,
        severity_breakdown.elevated,
    )

    dam_levels: List[DashboardDamLevel] = [
        DashboardDamLevel(
            dam_name=r.dam_name,
            level_m=r.level_m,
            reading_date=r.reading_date,
        )
        for r in latest_readings
    ]

    return DashboardSummaryOut(
        active_alerts_count=active_alerts_count,
        severity_breakdown=severity_breakdown,
        hectares_lost_this_month=hectares_lost_this_month,
        dam_levels=dam_levels,
        overall_severity=overall,
    )


@router.get("/map", response_model=List[DashboardMapPin])
def get_dashboard_map(
    municipality: Optional[str] = Query(None),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    query = (
        db.query(DegradationEvent, Alert)
        .join(Alert, Alert.event_id == DegradationEvent.id, isouter=True)
    )

    user_mun = _mun_enum_from_user(current_user)
    if user_mun is not None:
        query = query.filter(Alert.municipality == user_mun)
    elif municipality:
        try:
            query = query.filter(Alert.municipality == Municipality(municipality))
        except ValueError:
            pass

    rows = query.all()
    pins: List[DashboardMapPin] = []
    for idx, (event, alert) in enumerate(rows):
        severity_str = "normal"
        mun_str = None
        if alert is not None:
            if alert.severity == AlertSeverity.ELEVATED:
                severity_str = "elevated"
            elif alert.severity == AlertSeverity.WATCH:
                severity_str = "watch"
            if alert.municipality is not None:
                mun_str = (
                    alert.municipality.value
                    if hasattr(alert.municipality, "value")
                    else str(alert.municipality)
                )
        lat = 14.87 + (idx * 0.003) % 0.15
        lon = 121.07 + (idx * 0.005) % 0.20
        pins.append(DashboardMapPin(
            id=idx + 1,
            event_id=event.id,
            latitude=float(lat),
            longitude=float(lon),
            severity=severity_str,
            hectares=float(event.hectares_lost),
            ndvi_delta=float(event.ndvi_delta),
            confidence_score=float(event.confidence_score),
            reviewed=bool(event.reviewed),
            municipality=mun_str,
        ))
    return pins
