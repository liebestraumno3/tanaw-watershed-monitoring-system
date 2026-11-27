"""Outbound webhook notification dispatcher for scheduled degradation alerts."""
from __future__ import annotations

import logging
import math
import os
import time
from typing import Any, Callable, Sequence
from urllib.parse import urlparse

import httpx
from geoalchemy2.shape import to_shape
from sqlalchemy.orm import Session

from app.core.enums import DetectorLayer
from app.models.models import Alert, DegradationEvent, NdviScene, NotificationLog
from app.services.correlation import COMPOUND_HAZARD_CO_OCCURRENCE_NOTE
from app.services.ml_persistence import read_scene_metadata, resolve_event_municipality

logger = logging.getLogger(__name__)

SCHEDULED_ALERT_TRIGGER_SOURCES = frozenset({"scheduled_yoy", "cold_start_backfill"})
DEFAULT_WEBHOOK_TIMEOUT_SECONDS = 15.0
DEFAULT_WEBHOOK_MAX_ATTEMPTS = 3
DEFAULT_WEBHOOK_BACKOFF_BASE_SECONDS = 1.0
_DISCORD_EMBED_MAX_FIELDS = 25
_DISCORD_FIELD_MAX_CHARS = 1024
_DISCORD_CONTENT_MAX_CHARS = 2000
_SLACK_SECTION_MAX_CHARS = 3000


def get_alert_webhook_url() -> str:
    """Read ALERT_WEBHOOK_URL dynamically from the environment."""
    return os.getenv("ALERT_WEBHOOK_URL", "").strip()


def detect_webhook_format(webhook_url: str) -> str:
    """Detect payload format ('discord', 'slack', or 'generic') from webhook URL."""
    parsed = urlparse(webhook_url.strip())
    host = (parsed.hostname or "").lower()
    path = (parsed.path or "").lower()
    if (
        host in {"discord.com", "discordapp.com"}
        or host.endswith(".discord.com")
        or host.endswith(".discordapp.com")
    ) and path.startswith("/api/webhooks"):
        return "discord"
    if host == "hooks.slack.com" or host.endswith(".hooks.slack.com"):
        return "slack"
    return "generic"


def _resolve_event_municipality(
    db: Session,
    event: DegradationEvent,
    alert: Alert | None,
) -> str:
    if alert is not None and alert.municipality is not None:
        return (
            alert.municipality.value
            if hasattr(alert.municipality, "value")
            else str(alert.municipality)
        )
    geom_val = event.geometry
    if isinstance(geom_val, str):
        event_wkt = geom_val
    elif geom_val is not None:
        event_wkt = to_shape(geom_val).wkt
    else:
        event_wkt = ""
    resolved = resolve_event_municipality(db, event_wkt)
    return resolved.value if hasattr(resolved, "value") else str(resolved)


def _extract_rf_confidence(event: DegradationEvent) -> float:
    snapshot = event.feature_snapshot if isinstance(event.feature_snapshot, dict) else None
    raw_prob = snapshot.get("rf_probability") if snapshot is not None else None
    if raw_prob is not None and not isinstance(raw_prob, bool):
        try:
            prob_val = float(raw_prob)
            if math.isfinite(prob_val):
                return prob_val
        except (TypeError, ValueError):
            pass
    return float(event.confidence_score)


def _extract_likely_driver(event: DegradationEvent) -> str | None:
    snapshot = event.feature_snapshot if isinstance(event.feature_snapshot, dict) else None
    raw_driver = snapshot.get("likely_driver") if snapshot is not None else None
    if isinstance(raw_driver, str):
        cleaned = raw_driver.strip()
        return cleaned or None
    return None


def _format_coverage_pct(usable_coverage_pct: Any) -> str:
    if usable_coverage_pct is None or isinstance(usable_coverage_pct, bool):
        return "unavailable"
    try:
        val = float(usable_coverage_pct)
    except (TypeError, ValueError):
        return "unavailable"
    if not math.isfinite(val):
        return "unavailable"
    return f"{val:.2f}%"


def _extract_scene_context(
    scene: NdviScene,
    scene_meta: dict[str, Any],
) -> dict[str, Any]:
    capture_date = getattr(scene, "capture_date", None)
    capture_date_iso = (
        capture_date.isoformat()
        if hasattr(capture_date, "isoformat")
        else str(capture_date or "")
    )
    raw_usable = scene_meta.get("usable_coverage_pct")
    usable_pct: float | None = None
    if raw_usable is not None and not isinstance(raw_usable, bool):
        try:
            parsed = float(raw_usable)
            if math.isfinite(parsed):
                usable_pct = parsed
        except (TypeError, ValueError):
            usable_pct = None
    warnings = [
        str(w).strip()
        for w in (scene_meta.get("quality_warnings") or [])
        if str(w).strip()
    ]
    return {
        "scene_id": int(scene.id),
        "capture_date": capture_date_iso,
        "source": str(getattr(scene, "source", "") or ""),
        "imagery_mode": scene_meta.get("imagery_mode"),
        "usable_coverage_pct": usable_pct,
        "low_usable_coverage": bool(scene_meta.get("low_usable_coverage", False)),
        "fallback_used": bool(scene_meta.get("fallback_used", False)),
        "quality_warnings": warnings,
    }


def _format_caveat_lines(ctx: dict[str, Any]) -> list[str]:
    warnings = ctx["quality_warnings"]
    lines = [
        (
            f"usable_coverage_pct: {_format_coverage_pct(ctx['usable_coverage_pct'])} "
            f"(low_usable_coverage={ctx['low_usable_coverage']})"
        ),
        f"fallback_used: {ctx['fallback_used']}",
        f"quality_warnings: {'; '.join(warnings) if warnings else 'none'}",
    ]
    return lines


def _coerce_optional_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    return parsed if math.isfinite(parsed) else None


def _format_optional_metric(value: Any, fmt: str, suffix: str = "") -> str:
    parsed = _coerce_optional_float(value)
    if parsed is None:
        return "unavailable"
    return f"{parsed:{fmt}}{suffix}"


def _format_event_line(ev: dict[str, Any]) -> str:
    fire_val = ev.get("thermal_hotspot_detected")
    fire_str = "unavailable" if fire_val is None else str(bool(fire_val))
    evidence_str = ev.get("evidence_image_path") or "none"
    return (
        f"Event #{ev['event_id']} | municipality: {ev['municipality']} | "
        f"area: {ev['hectares_lost']:.2f} ha (hectares_lost={ev['hectares_lost']:.4f}) | "
        f"rf_confidence: {ev['rf_confidence']:.4f} | ndvi_delta: {ev['ndvi_delta']:+.3f} | "
        f"compound_hazard_score (co-occurrence): {_format_optional_metric(ev.get('compound_hazard_score'), '.4f')} | "
        f"slope_deg: {_format_optional_metric(ev.get('slope_deg'), '.2f', ' deg')} | "
        f"rainfall_7d_mm: {_format_optional_metric(ev.get('rainfall_7d_mm'), '.2f', ' mm')} | "
        f"thermal_hotspot_detected: {fire_str} | "
        f"embedding_drift_score: {_format_optional_metric(ev.get('embedding_drift_score'), '.4f')} | "
        f"likely_driver: {ev.get('likely_driver') or 'unavailable'} | "
        f"evidence_image_path: {evidence_str}"
    )


def _chunk_lines(lines: Sequence[str], max_chars: int) -> list[str]:
    chunks: list[str] = []
    current: list[str] = []
    current_len = 0
    for line in lines:
        add_len = len(line) + (1 if current else 0)
        if current and current_len + add_len > max_chars:
            chunks.append("\n".join(current))
            current = [line[:max_chars]]
            current_len = len(current[0])
        else:
            current.append(line[:max_chars])
            current_len += add_len
    if current:
        chunks.append("\n".join(current))
    return chunks


def build_generic_webhook_payload(
    *,
    scene: NdviScene,
    trigger_source: str,
    events: Sequence[dict[str, Any]],
    scene_meta: dict[str, Any],
) -> dict[str, Any]:
    """Build structured JSON payload for generic webhook receivers."""
    ctx = _extract_scene_context(scene, scene_meta)
    return {
        "schema_version": "tanaw.alert_webhook.v1",
        "trigger_source": trigger_source,
        "scene_id": ctx["scene_id"],
        "capture_date": ctx["capture_date"],
        "source": ctx["source"],
        "imagery_mode": ctx["imagery_mode"],
        "usable_coverage_pct": ctx["usable_coverage_pct"],
        "low_usable_coverage": ctx["low_usable_coverage"],
        "fallback_used": ctx["fallback_used"],
        "quality_warnings": list(ctx["quality_warnings"]),
        "co_occurrence_note": COMPOUND_HAZARD_CO_OCCURRENCE_NOTE,
        "event_count": len(events),
        "events": [dict(ev) for ev in events],
    }


def build_discord_webhook_payload(
    *,
    scene: NdviScene,
    trigger_source: str,
    events: Sequence[dict[str, Any]],
    scene_meta: dict[str, Any],
) -> dict[str, Any]:
    """Build a Discord webhook payload with embed fields and telemetry caveats."""
    ctx = _extract_scene_context(scene, scene_meta)
    caveat_lines = _format_caveat_lines(ctx)
    has_caveat = ctx["fallback_used"] or ctx["low_usable_coverage"] or bool(ctx["quality_warnings"])

    headline = (
        f"[TANAW] {len(events)} scheduled BOTH-layer alert(s) | "
        f"scene #{ctx['scene_id']} ({ctx['capture_date'] or 'unknown date'}) | "
        f"usable_coverage_pct={_format_coverage_pct(ctx['usable_coverage_pct'])} | "
        f"fallback_used={ctx['fallback_used']}"
    )[:_DISCORD_CONTENT_MAX_CHARS]

    fields: list[dict[str, Any]] = []
    max_individual_fields = _DISCORD_EMBED_MAX_FIELDS - 2
    for ev in events[:max_individual_fields]:
        fire_val = ev.get("thermal_hotspot_detected")
        fire_str = "unavailable" if fire_val is None else str(bool(fire_val))
        fields.append(
            {
                "name": f"Event #{ev['event_id']} ({ev['municipality']})",
                "value": (
                    f"municipality: {ev['municipality']}\n"
                    f"area (hectares_lost): {ev['hectares_lost']:.2f} ha\n"
                    f"rf_confidence: {ev['rf_confidence']:.4f}\n"
                    f"ndvi_delta: {ev['ndvi_delta']:+.3f}\n"
                    f"compound_hazard_score (co-occurrence): {_format_optional_metric(ev.get('compound_hazard_score'), '.4f')}\n"
                    f"slope_deg: {_format_optional_metric(ev.get('slope_deg'), '.2f', ' deg')}\n"
                    f"rainfall_7d_mm: {_format_optional_metric(ev.get('rainfall_7d_mm'), '.2f', ' mm')}\n"
                    f"thermal_hotspot_detected: {fire_str}\n"
                    f"embedding_drift_score: {_format_optional_metric(ev.get('embedding_drift_score'), '.4f')}\n"
                    f"likely_driver: {ev.get('likely_driver') or 'unavailable'}\n"
                    f"evidence_image_path: {ev.get('evidence_image_path') or 'none'}"
                )[:_DISCORD_FIELD_MAX_CHARS],
                "inline": False,
            }
        )
    if len(events) > max_individual_fields:
        overflow_lines = [_format_event_line(ev) for ev in events[max_individual_fields:]]
        fields.append(
            {
                "name": f"Additional Events ({len(events) - max_individual_fields})",
                "value": "\n".join(overflow_lines)[:_DISCORD_FIELD_MAX_CHARS],
                "inline": False,
            }
        )

    fields.append(
        {
            "name": "Scene Telemetry & Caveats",
            "value": "\n".join(caveat_lines)[:_DISCORD_FIELD_MAX_CHARS],
            "inline": False,
        }
    )

    embed = {
        "title": f"TANAW Watershed Alert ({len(events)} Confirmed High-Confidence Event(s))",
        "description": (
            f"trigger_source={trigger_source} | source={ctx['source']} | "
            f"imagery_mode={ctx['imagery_mode'] or 'unknown'}\n"
            + "\n".join(caveat_lines)
        )[:4096],
        "color": 0xEA580C if has_caveat else 0xDC2626,
        "fields": fields,
    }
    return {
        "content": headline,
        "embeds": [embed],
    }


def build_slack_webhook_payload(
    *,
    scene: NdviScene,
    trigger_source: str,
    events: Sequence[dict[str, Any]],
    scene_meta: dict[str, Any],
) -> dict[str, Any]:
    """Build a Slack Incoming Webhook payload with Block Kit sections and caveats."""
    ctx = _extract_scene_context(scene, scene_meta)
    caveat_lines = _format_caveat_lines(ctx)
    event_lines = [_format_event_line(ev) for ev in events]

    text_summary = (
        f"[TANAW] {len(events)} scheduled BOTH-layer alert(s) for scene #{ctx['scene_id']} "
        f"({ctx['capture_date'] or 'unknown date'}) — "
        f"{'; '.join(event_lines)} | {'; '.join(caveat_lines)}"
    )

    blocks: list[dict[str, Any]] = [
        {
            "type": "header",
            "text": {
                "type": "plain_text",
                "text": f"TANAW Alert: {len(events)} High-Confidence Event(s)",
            },
        },
        {
            "type": "section",
            "text": {
                "type": "mrkdwn",
                "text": (
                    f"*Scene #{ctx['scene_id']}* (`{ctx['capture_date'] or 'unknown'}`) | "
                    f"trigger: `{trigger_source}` | source: `{ctx['source']}`"
                )[:_SLACK_SECTION_MAX_CHARS],
            },
        },
    ]

    for chunk in _chunk_lines(event_lines, _SLACK_SECTION_MAX_CHARS):
        blocks.append(
            {
                "type": "section",
                "text": {
                    "type": "mrkdwn",
                    "text": chunk,
                },
            }
        )

    blocks.append(
        {
            "type": "section",
            "text": {
                "type": "mrkdwn",
                "text": ("*Telemetry & Caveats*\n" + "\n".join(caveat_lines))[:_SLACK_SECTION_MAX_CHARS],
            },
        }
    )

    return {
        "text": text_summary,
        "blocks": blocks,
    }


_PAYLOAD_BUILDERS: dict[str, Callable[..., dict[str, Any]]] = {
    "discord": build_discord_webhook_payload,
    "slack": build_slack_webhook_payload,
    "generic": build_generic_webhook_payload,
}


def build_webhook_payload(
    webhook_format: str,
    *,
    scene: NdviScene,
    trigger_source: str,
    events: Sequence[dict[str, Any]],
    scene_meta: dict[str, Any],
) -> dict[str, Any]:
    """Dispatch payload construction for the detected webhook format."""
    builder = _PAYLOAD_BUILDERS.get(webhook_format, build_generic_webhook_payload)
    return builder(
        scene=scene,
        trigger_source=trigger_source,
        events=events,
        scene_meta=scene_meta,
    )


def _is_retryable_status(status_code: int) -> bool:
    return status_code == 429 or status_code >= 500


def _post_webhook_with_retry(
    url: str,
    *,
    payload: dict[str, Any],
    timeout_seconds: float,
    max_attempts: int = DEFAULT_WEBHOOK_MAX_ATTEMPTS,
    backoff_base_seconds: float = DEFAULT_WEBHOOK_BACKOFF_BASE_SECONDS,
    sleep_fn: Callable[[float], None] | None = None,
) -> Any:
    attempts_limit = max(1, int(max_attempts))
    base_delay = max(0.0, float(backoff_base_seconds))
    effective_sleep = sleep_fn if sleep_fn is not None else time.sleep

    for attempt in range(attempts_limit):
        try:
            response = httpx.post(
                url,
                json=payload,
                timeout=float(timeout_seconds),
            )
            status_code = getattr(response, "status_code", 200)
            try:
                response.raise_for_status()
            except httpx.HTTPStatusError:
                if _is_retryable_status(int(status_code)) and attempt + 1 < attempts_limit:
                    delay = base_delay * (2**attempt)
                    if delay > 0:
                        effective_sleep(delay)
                    continue
                raise
            return response
        except httpx.RequestError:
            if attempt + 1 < attempts_limit:
                delay = base_delay * (2**attempt)
                if delay > 0:
                    effective_sleep(delay)
                continue
            raise

    raise RuntimeError("Webhook dispatch failed after exhausting retry attempts")


def _persist_webhook_notification_logs(
    db: Session,
    *,
    webhook_format: str,
    trigger_source: str,
    event_records: Sequence[dict[str, Any]],
    dispatched: bool,
    error: str | None = None,
) -> None:
    if not event_records:
        return
    status_label = "delivered" if dispatched else f"failed ({error or 'unknown error'})"
    channel = f"webhook:{webhook_format}"
    try:
        for ev in event_records:
            content = (
                f"[{channel}] trigger={trigger_source} status={status_label} | "
                f"{_format_event_line(ev)}"
            )
            db.add(
                NotificationLog(
                    event_id=int(ev["event_id"]),
                    channel=channel,
                    content=content,
                    simulated=False,
                )
            )
        db.commit()
    except Exception as exc:
        try:
            db.rollback()
        except Exception:
            pass
        logger.warning("Failed to persist webhook NotificationLog audit row(s): %s", exc)


def dispatch_scheduled_degradation_alerts(
    db: Session,
    *,
    scene: NdviScene,
    trigger_source: str,
    webhook_url: str | None = None,
    timeout_seconds: float = DEFAULT_WEBHOOK_TIMEOUT_SECONDS,
    max_attempts: int = DEFAULT_WEBHOOK_MAX_ATTEMPTS,
    backoff_base_seconds: float = DEFAULT_WEBHOOK_BACKOFF_BASE_SECONDS,
    sleep_fn: Callable[[float], None] | None = None,
) -> dict[str, Any]:
    """Dispatch outbound webhook alerts for qualifying BOTH events on scheduled worker runs."""
    normalized_trigger = (trigger_source or "").strip().lower()
    if normalized_trigger not in SCHEDULED_ALERT_TRIGGER_SOURCES:
        return {
            "dispatched": False,
            "reason": "non_scheduled_trigger",
            "trigger_source": normalized_trigger,
            "event_count": 0,
        }

    event_records: list[dict[str, Any]] = []
    webhook_format: str | None = None

    try:
        events = (
            db.query(DegradationEvent)
            .filter(
                DegradationEvent.scene_id == scene.id,
                DegradationEvent.detector_layer == DetectorLayer.BOTH,
            )
            .order_by(DegradationEvent.id.asc())
            .all()
        )
        if not events:
            return {
                "dispatched": False,
                "reason": "no_qualifying_events",
                "trigger_source": normalized_trigger,
                "event_count": 0,
            }

        effective_url = (
            webhook_url.strip()
            if webhook_url is not None
            else get_alert_webhook_url()
        )
        if not effective_url:
            return {
                "dispatched": False,
                "reason": "webhook_not_configured",
                "trigger_source": normalized_trigger,
                "event_count": len(events),
            }

        event_ids = [ev.id for ev in events]
        alert_rows = (
            db.query(Alert)
            .filter(Alert.event_id.in_(event_ids))
            .order_by(Alert.id.asc())
            .all()
        )
        alerts_by_event_id: dict[int, Alert] = {}
        for alert in alert_rows:
            alerts_by_event_id.setdefault(alert.event_id, alert)

        for ev in events:
            municipality = _resolve_event_municipality(
                db, ev, alerts_by_event_id.get(ev.id)
            )
            rf_confidence = _extract_rf_confidence(ev)
            event_records.append(
                {
                    "event_id": int(ev.id),
                    "scene_id": int(ev.scene_id),
                    "municipality": municipality,
                    "hectares_lost": float(ev.hectares_lost),
                    "ndvi_delta": float(ev.ndvi_delta),
                    "detector_layer": (
                        ev.detector_layer.value
                        if hasattr(ev.detector_layer, "value")
                        else str(ev.detector_layer)
                    ),
                    "rf_confidence": rf_confidence,
                    "confidence_score": float(ev.confidence_score),
                    "slope_deg": _coerce_optional_float(getattr(ev, "slope_deg", None)),
                    "rainfall_7d_mm": _coerce_optional_float(getattr(ev, "rainfall_7d_mm", None)),
                    "compound_hazard_score": _coerce_optional_float(
                        getattr(ev, "compound_hazard_score", None)
                    ),
                    "thermal_hotspot_detected": (
                        bool(ev.thermal_hotspot_detected)
                        if getattr(ev, "thermal_hotspot_detected", None) is not None
                        else None
                    ),
                    "embedding_drift_score": _coerce_optional_float(
                        getattr(ev, "embedding_drift_score", None)
                    ),
                    "likely_driver": _extract_likely_driver(ev),
                    "evidence_image_path": (
                        str(ev.evidence_image_path)
                        if getattr(ev, "evidence_image_path", None)
                        else None
                    ),
                }
            )

        scene_meta = read_scene_metadata(
            getattr(scene, "raster_ref", None),
            getattr(scene, "source", None),
        )
        webhook_format = detect_webhook_format(effective_url)
        payload = build_webhook_payload(
            webhook_format,
            scene=scene,
            trigger_source=normalized_trigger,
            events=event_records,
            scene_meta=scene_meta,
        )

        _post_webhook_with_retry(
            effective_url,
            payload=payload,
            timeout_seconds=float(timeout_seconds),
            max_attempts=max_attempts,
            backoff_base_seconds=backoff_base_seconds,
            sleep_fn=sleep_fn,
        )
        _persist_webhook_notification_logs(
            db,
            webhook_format=webhook_format,
            trigger_source=normalized_trigger,
            event_records=event_records,
            dispatched=True,
        )
        return {
            "dispatched": True,
            "format": webhook_format,
            "trigger_source": normalized_trigger,
            "scene_id": int(scene.id),
            "event_count": len(event_records),
        }
    except Exception as exc:
        logger.warning(
            "Outbound webhook dispatch failed for scene %s (trigger=%s): %s",
            getattr(scene, "id", None),
            normalized_trigger,
            exc,
        )
        if webhook_format is not None and event_records:
            _persist_webhook_notification_logs(
                db,
                webhook_format=webhook_format,
                trigger_source=normalized_trigger,
                event_records=event_records,
                dispatched=False,
                error=str(exc),
            )
        return {
            "dispatched": False,
            "reason": "dispatch_error",
            "error": str(exc),
            "trigger_source": normalized_trigger,
        }
