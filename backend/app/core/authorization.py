from __future__ import annotations

from fastapi import HTTPException, status

from app.models.models import DegradationEvent, User


def require_reviewer(user: User) -> None:
    if user.role not in {"admin", "reviewer"}:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Reviewer permission is required",
        )


def can_access_event(user: User, event: DegradationEvent) -> bool:
    """Province-wide reviewers can see all events; municipal users need a match."""
    if user.role in {"admin", "reviewer"} and user.municipality is None:
        return True
    if user.municipality is None:
        return False
    return any(alert.municipality == user.municipality for alert in (event.alerts or []))


def require_event_access(user: User, event: DegradationEvent) -> None:
    if not can_access_event(user, event):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Event not found")