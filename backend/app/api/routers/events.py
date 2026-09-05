from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session, joinedload
from typing import Optional

from app.db.session import get_db
from app.core.deps import get_current_user
from app.models.models import DegradationEvent, Alert, User
from app.core.enums import Municipality, EventStatus
from app.schemas.events import EventListItem, EventDetail, EventStatusUpdate

router = APIRouter()

VALID_TRANSITIONS = {
    EventStatus.NEW: {EventStatus.UNDER_REVIEW, EventStatus.DISMISSED, EventStatus.FALSE_POSITIVE},
    EventStatus.UNDER_REVIEW: {EventStatus.CONFIRMED, EventStatus.DISMISSED, EventStatus.FALSE_POSITIVE},
    EventStatus.CONFIRMED: set(),
    EventStatus.DISMISSED: set(),
    EventStatus.FALSE_POSITIVE: set(),
}


@router.get("", response_model=list[EventListItem])
def list_events(
    municipality: Optional[str] = Query(None),
    status: Optional[str] = Query(None),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    query = db.query(DegradationEvent).join(Alert, Alert.event_id == DegradationEvent.id, isouter=True)

    # scope to user's municipality unless province-wide
    if current_user.municipality is not None:
        query = query.filter(Alert.municipality == current_user.municipality)
    elif municipality:
        query = query.filter(Alert.municipality == municipality)

    if status:
        query = query.filter(DegradationEvent.status == status)

    return query.distinct().all()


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
    return event


@router.patch("/{event_id}", response_model=EventDetail)
def update_event_status(
    event_id: int,
    payload: EventStatusUpdate,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    # Only province-wide offices (PDRRMO/DENR) or an explicit admin role
    # may officially confirm/dismiss an event. Municipal DRRMO users can
    # view and flag for review, but not make the final call — matches
    # the real chain of authority this system is modeling.
    is_authorized = (
        current_user.municipality is None  # province-wide office
        or current_user.role == "admin"
    )
    if not is_authorized:
        raise HTTPException(
            status_code=403,
            detail="Only PDRRMO/DENR or an admin user can update event status.",
        )

    event = db.query(DegradationEvent).filter(DegradationEvent.id == event_id).first()
    if event is None:
        raise HTTPException(status_code=404, detail="Event not found")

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
    db.commit()
    db.refresh(event)
    return event
