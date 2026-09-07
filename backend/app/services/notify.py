"""
Mock email notification. NEVER a live gateway — per Complete
Documentation §2.3, POST /alerts/{id}/notify-test always logs
'simulation only' and never actually sends anything.

SMS is intentionally NOT supported yet — the thesis paper scopes SMS
as a future upgrade (Chapter 5, Recommendations), since SMS gateway
integration has a real per-message cost the current budget doesn't
cover. Email-only for the current system. Do not add SMS support here
without an explicit scope-change decision.
"""
from datetime import datetime, timezone
from sqlalchemy.orm import Session

from app.models.models import Alert
from app.core.enums import AlertStatus

SUPPORTED_CHANNELS = ("email",)


def simulate_notification(db: Session, alert: Alert, channel: str) -> dict:
    if channel not in SUPPORTED_CHANNELS:
        raise ValueError(
            f"Channel '{channel}' is not supported yet. "
            f"Only {SUPPORTED_CHANNELS} is available in the current scope — "
            f"SMS is planned future work per the thesis paper (Ch. 5)."
        )

    alert.notified_at = datetime.now(timezone.utc)
    alert.status = AlertStatus.NOTIFIED
    db.commit()
    db.refresh(alert)

    return {
        "alert_id": alert.id,
        "channel": channel,
        "notified_at": alert.notified_at,
        "simulated": True,
        "message": f"[SIMULATION ONLY] {channel.upper()} notification would be sent for alert {alert.id}. No real message was sent.",
    }
