"""
Mock SMS/email notification. NEVER a live gateway — per Complete
Documentation §2.3, POST /alerts/{id}/notify-test always logs
'simulation only' and never actually sends anything. This is
intentional scope for the thesis project, not a stub to "finish
later" — do not wire this to Twilio/SendGrid/etc. without an explicit
decision to expand scope.
"""
from datetime import datetime, timezone
from sqlalchemy.orm import Session

from app.models.models import Alert
from app.core.enums import AlertStatus


def simulate_notification(db: Session, alert: Alert, channel: str) -> dict:
    if channel not in ("sms", "email"):
        raise ValueError(f"Unsupported channel: {channel}")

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
