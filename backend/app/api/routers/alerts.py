from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session
from sqlalchemy import func
from datetime import datetime, timezone

from app.core.authorization import require_alert_access, require_reviewer
from app.db.session import get_db
from app.core.deps import get_current_user
from app.models.models import Alert, DegradationEvent, DamLevel, User
from app.core.enums import AlertStatus
from app.schemas.alerts import AlertsSummaryOut, SeverityBreakdown
from app.schemas.notify import NotifyTestRequest, NotifyTestResponse
from app.services.notify import simulate_notification

router = APIRouter()


@router.get("/summary", response_model=AlertsSummaryOut)
def get_alerts_summary(
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    # Scope to the user's municipality unless they're province-wide (PDRRMO/DENR)
    alert_query = db.query(Alert).filter(Alert.status != AlertStatus.ACKNOWLEDGED)
    if current_user.municipality is not None:
        alert_query = alert_query.filter(Alert.municipality == current_user.municipality)
    active_alerts = alert_query.all()
    active_alerts_count = len(active_alerts)

    severity_breakdown = SeverityBreakdown(
        normal=sum(1 for a in active_alerts if a.severity.value == 'normal'),
        watch=sum(1 for a in active_alerts if a.severity.value == 'watch'),
        elevated=sum(1 for a in active_alerts if a.severity.value == 'elevated'),
    )

    now = datetime.now(timezone.utc).replace(tzinfo=None)
    month_start = now.replace(day=1, hour=0, minute=0, second=0, microsecond=0)
    hectares_lost_this_month = (
        db.query(func.coalesce(func.sum(DegradationEvent.hectares_lost), 0.0))
        .join(Alert, Alert.event_id == DegradationEvent.id)
        .filter(Alert.generated_at >= month_start)
        .filter(
            Alert.municipality == current_user.municipality
            if current_user.municipality is not None
            else True
        )
        .scalar()
    )

    # Most recent reading per dam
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

    return AlertsSummaryOut(
        active_alerts_count=active_alerts_count,
        severity_breakdown=severity_breakdown,
        hectares_lost_this_month=hectares_lost_this_month,
        dam_levels=latest_readings,
    )


@router.post("/{alert_id}/notify-test", response_model=NotifyTestResponse)
def notify_test(
    alert_id: int,
    payload: NotifyTestRequest,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    require_reviewer(current_user)
    alert = db.query(Alert).filter(Alert.id == alert_id).first()
    if alert is None:
        raise HTTPException(status_code=404, detail="Alert not found")
    require_alert_access(current_user, alert)

    try:
        result = simulate_notification(db, alert, payload.channel)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))

    return result
