from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session, joinedload
from typing import Literal

from app.core.authorization import require_event_access, require_reviewer
from app.db.session import get_db
from app.core.deps import get_current_user
from app.models.models import DegradationEvent, User
from app.schemas.notify import (
    NotificationLogIn, NotificationLogOut, NotifySimulateResponse,
    NotifyPreviewOut,
)
from app.services.notify import (
    simulate_event_notification, build_preview, ALLOWED_CHANNELS,
)

router = APIRouter()


@router.post("/simulate", response_model=NotifySimulateResponse)
def simulate_notification_endpoint(
    payload: NotificationLogIn,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    require_reviewer(current_user)
    event = (
        db.query(DegradationEvent)
        .options(joinedload(DegradationEvent.alerts))
        .filter(DegradationEvent.id == payload.event_id)
        .first()
    )
    if event is None:
        raise HTTPException(status_code=404, detail="Event not found")
    require_event_access(current_user, event)

    try:
        log = simulate_event_notification(db, payload.event_id, payload.channel)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))

    return NotifySimulateResponse(
        id=log.id,
        event_id=log.event_id,
        channel=log.channel,
        simulated=bool(log.simulated),
        sent_at=log.sent_at,
    )


@router.get("/preview/{event_id}", response_model=NotifyPreviewOut)
def notification_preview(
    event_id: int,
    channel: Literal["sms", "email", "in_app"] = Query(..., description="Notification channel to preview"),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    if channel not in ALLOWED_CHANNELS:
        raise HTTPException(
            status_code=422,
            detail=f"Invalid channel '{channel}'. Allowed: {sorted(ALLOWED_CHANNELS)}",
        )
    event = (
        db.query(DegradationEvent)
        .options(joinedload(DegradationEvent.alerts))
        .filter(DegradationEvent.id == event_id)
        .first()
    )
    if event is None:
        raise HTTPException(status_code=404, detail="Event not found")
    require_event_access(current_user, event)

    try:
        data = build_preview(db, event_id, channel)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    return NotifyPreviewOut(**data)
