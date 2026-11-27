from __future__ import annotations

from fastapi import HTTPException, status

from app.models.models import Alert, DegradationEvent, User


def require_reviewer(user: User) -> None:
    if user.role not in {"admin", "reviewer"}:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Reviewer permission is required",
        )


def can_access_event(user: User, event: DegradationEvent) -> bool:
    """Province-wide users can see all events; municipal users need a match."""
    if user.municipality is None:
        return True
    return any(alert.municipality == user.municipality for alert in (event.alerts or []))


def require_event_access(user: User, event: DegradationEvent) -> None:
    if not can_access_event(user, event):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Event not found")


def can_access_alert(user: User, alert: Alert) -> bool:
    """Province-wide users can see all alerts; municipal users need a municipality match."""
    if user.municipality is None:
        return True
    return alert.municipality == user.municipality


def require_alert_access(user: User, alert: Alert) -> None:
    if not can_access_alert(user, alert):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Alert not found")