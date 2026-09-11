"""
Mock SMS/email notification. NEVER a live gateway — per Complete
Documentation §2.3, POST /alerts/{id}/notify-test always logs
'simulation only' and never actually sends anything. This is
intentional scope for the thesis project, not a stub to "finish
later" — do not wire this to Twilio/SendGrid/etc. without an explicit
decision to expand scope.

Notifications cheatsheet §3 Screen 5 + Screen 7 route through Event
(POST /notifications/simulate and GET /notifications/preview/{event_id})
and always persist a NotificationLog row with simulated=True.
"""
from datetime import datetime, timezone
from sqlalchemy.orm import Session

from app.models.models import Alert, DegradationEvent, NotificationLog
from app.core.enums import AlertStatus

ALLOWED_CHANNELS = {"sms", "email", "in_app"}


def _validate_channel(channel: str) -> None:
    if channel not in ALLOWED_CHANNELS:
        raise ValueError(
            f"Unsupported channel: {channel}. "
            f"Allowed: {', '.join(sorted(ALLOWED_CHANNELS))}"
        )


def _format_event_summary(event: DegradationEvent) -> str:
    severity_label = (
        "elevated"
        if event.ndvi_delta is not None and event.ndvi_delta <= -0.2
        else ("watch" if event.ndvi_delta is not None and event.ndvi_delta <= -0.1 else "normal")
    )
    return (
        f"EVENT #{event.id} | SEVERITY {severity_label.upper()} | "
        f"NDVI Δ {event.ndvi_delta:+.3f} | "
        f"{event.hectares_lost:.2f}ha affected | "
        f"detector={event.detector_layer.value if hasattr(event.detector_layer, 'value') else event.detector_layer} | "
        f"confidence={event.confidence_score:.2f}"
    )


def _render_body(channel: str, event: DegradationEvent, municipality_hint: str | None) -> tuple[str | None, str]:
    summary = _format_event_summary(event)
    mun_tag = f" [{municipality_hint}]" if municipality_hint else ""
    if channel == "sms":
        return (
            None,
            f"[TANAW{mun_tag}] ALERT: {summary}. "
            "Review in dashboard. [SIMULATION ONLY - no real SMS dispatched]",
        )
    if channel == "email":
        subject = f"[TANAW{mun_tag}] Degradation Event #{event.id} — action required"
        body = (
            "Hello,\n\n"
            f"The TANAW watershed monitoring system raised a degradation event:\n\n"
            f"  {summary}\n\n"
            "Please log in to the dashboard to review the event geometry, correlated dam levels,\n"
            "and any co-occurring flood reports before marking as reviewed.\n\n"
            "— TANAW automated notification (SIMULATION ONLY. This email was NOT sent.)\n"
        )
        return subject, body
    # in_app
    return (
        None,
        f"New alert{mun_tag}: event #{event.id} "
        f"({event.hectares_lost:.1f}ha, NDVI Δ {event.ndvi_delta:+.3f}). "
        "Tap to review co-occurrence data."
    )


def _recipient_preview(channel: str, alert: Alert | None) -> str:
    if channel == "sms":
        return "+63 ***-**** (PDRRMO hotline, SIM ONLY)"
    if channel == "email":
        return "denr-angat-watershed@example.gov.ph (SIM ONLY)"
    if alert and alert.municipality:
        mun = alert.municipality.value if hasattr(alert.municipality, "value") else alert.municipality
        return f"{mun}_drrmo_in_app_recipient (SIM ONLY)"
    return "pdrrmo_in_app_recipient (SIM ONLY)"


def simulate_notification(db: Session, alert: Alert, channel: str) -> dict:
    _validate_channel(channel)

    alert.notified_at = datetime.now(timezone.utc)
    alert.status = AlertStatus.NOTIFIED
    db.commit()
    db.refresh(alert)

    event = db.query(DegradationEvent).filter(DegradationEvent.id == alert.event_id).first()
    if event is not None:
        mun_val = alert.municipality.value if hasattr(alert.municipality, "value") else alert.municipality
        subject, body = _render_body(channel, event, mun_val)
        log = NotificationLog(
            event_id=event.id,
            channel=channel,
            content=(f"{subject}\n\n" if subject else "") + body,
            simulated=True,
        )
        db.add(log)
        db.commit()

    return {
        "alert_id": alert.id,
        "channel": channel,
        "notified_at": alert.notified_at,
        "simulated": True,
        "message": f"[SIMULATION ONLY] {channel.upper()} notification would be sent for alert {alert.id}. No real message was sent.",
    }


def build_preview(db: Session, event_id: int, channel: str) -> dict:
    _validate_channel(channel)

    event = db.query(DegradationEvent).filter(DegradationEvent.id == event_id).first()
    if event is None:
        raise KeyError(f"Event {event_id} not found")

    alert = (
        db.query(Alert)
        .filter(Alert.event_id == event.id)
        .order_by(Alert.generated_at.desc())
        .first()
    )
    mun_val = None
    if alert and alert.municipality:
        mun_val = alert.municipality.value if hasattr(alert.municipality, "value") else alert.municipality

    subject, body = _render_body(channel, event, mun_val)
    return {
        "channel": channel,
        "event_id": event.id,
        "subject": subject,
        "body": body,
        "recipient_preview": _recipient_preview(channel, alert),
        "simulated": True,
    }


def simulate_event_notification(db: Session, event_id: int, channel: str) -> NotificationLog:
    _validate_channel(channel)

    event = db.query(DegradationEvent).filter(DegradationEvent.id == event_id).first()
    if event is None:
        raise KeyError(f"Event {event_id} not found")

    alert = (
        db.query(Alert)
        .filter(Alert.event_id == event.id)
        .order_by(Alert.generated_at.desc())
        .first()
    )
    mun_val = None
    if alert and alert.municipality:
        mun_val = alert.municipality.value if hasattr(alert.municipality, "value") else alert.municipality

    subject, body = _render_body(channel, event, mun_val)
    content = (f"Subject: {subject}\n\n" if subject else "") + body

    log = NotificationLog(
        event_id=event.id,
        channel=channel,
        content=content,
        simulated=True,
    )
    db.add(log)

    if alert is not None:
        alert.notified_at = datetime.now(timezone.utc)
        if alert.status == AlertStatus.PENDING:
            alert.status = AlertStatus.NOTIFIED

    db.commit()
    db.refresh(log)
    return log
