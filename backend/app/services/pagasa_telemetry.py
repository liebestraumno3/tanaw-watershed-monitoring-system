"""PAGASA dam telemetry scraper, plausibility validator, and poller service."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from html.parser import HTMLParser
import logging
import math
import os
import re
from typing import Any, Callable, Iterable

import httpx
from sqlalchemy.orm import Session

from app.core.config import parse_int_env
from app.models.models import DamLevel

logger = logging.getLogger(__name__)

PAGASA_DAM_URL = "https://pagasa.dost.gov.ph/flood#dam-information"
DEFAULT_PAGASA_TIMEOUT_SECONDS = 15.0
DEFAULT_PAGASA_POLL_INTERVAL_MINUTES = 360

DAM_PLAUSIBILITY_BOUNDS: dict[str, tuple[float, float]] = {
    "Angat": (140.0, 230.0),
    "Ipo": (85.0, 115.0),
    "Bustos": (10.0, 25.0),
}

_CANONICAL_DAM_NAMES: dict[str, str] = {
    "angat": "Angat",
    "ipo": "Ipo",
    "bustos": "Bustos",
}

_DAM_TOKEN_RE = re.compile(r"\b(angat|ipo|bustos)\b", re.IGNORECASE)
_LEVEL_VALUE_RE = re.compile(
    r"^\s*([+-]?\d+(?:\.\d+)?)\s*(?:m|masl|meters?)?\s*$",
    re.IGNORECASE,
)
_TIME_ONLY_RE = re.compile(
    r"\b(\d{1,2}):(\d{2})(?::(\d{2}))?\s*(am|pm)?\b",
    re.IGNORECASE,
)
_AS_OF_RE = re.compile(
    r"(?:as\s+of|observation\s*(?:time|date)|updated(?:\s+at)?)\s*[:\-]?\s*([^\n|<]{4,80})",
    re.IGNORECASE,
)

# Module-level circuit-breaker state for worker polling.
_last_pagasa_attempt_at: datetime | None = None


def reset_pagasa_poller_state() -> None:
    """Reset the module-level poller attempt timestamp (intended for unit tests)."""
    global _last_pagasa_attempt_at
    _last_pagasa_attempt_at = None


def _utcnow_naive(now: datetime | None = None) -> datetime:
    if now is None:
        return datetime.now(timezone.utc).replace(tzinfo=None)
    if now.tzinfo is not None:
        return now.astimezone(timezone.utc).replace(tzinfo=None)
    return now


def is_pagasa_poller_enabled() -> bool:
    """Return True when ENABLE_PAGASA_POLLER is active (defaults to True only in production)."""
    raw = os.getenv("ENABLE_PAGASA_POLLER")
    if raw is not None and raw.strip() != "":
        return raw.strip().lower() in {"1", "true", "yes", "on"}
    env = os.getenv("ENVIRONMENT", "development").strip().lower()
    return env == "production"


def get_pagasa_poll_interval_minutes() -> int:
    """Return PAGASA_POLL_INTERVAL_MINUTES dynamically (default 360), clamped >= 1."""
    return parse_int_env(
        "PAGASA_POLL_INTERVAL_MINUTES",
        DEFAULT_PAGASA_POLL_INTERVAL_MINUTES,
        minimum=1,
    )


def _is_plausible_dam_level(dam_name: str, level_m: float) -> bool:
    bounds = DAM_PLAUSIBILITY_BOUNDS.get(dam_name)
    if bounds is None or not math.isfinite(level_m):
        return False
    low, high = bounds
    return low <= level_m <= high


class _PagasaTableParser(HTMLParser):
    """Stdlib HTML table extractor capturing captions, headers, rows, and surrounding text."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.tables: list[dict[str, Any]] = []
        self._outside_chunks: list[str] = []
        self._in_ignored = 0
        self._current_table: dict[str, Any] | None = None
        self._in_caption = False
        self._caption_chunks: list[str] = []
        self._current_row: list[dict[str, Any]] | None = None
        self._in_cell = False
        self._cell_is_header = False
        self._cell_chunks: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        if t in {"script", "style"}:
            self._in_ignored += 1
            return
        if self._in_ignored > 0:
            return
        if t == "table":
            context_text = " ".join(self._outside_chunks[-12:]).strip()
            self._current_table = {
                "caption": "",
                "context": context_text,
                "rows": [],
            }
        elif t == "caption" and self._current_table is not None:
            self._in_caption = True
            self._caption_chunks = []
        elif t == "tr" and self._current_table is not None:
            self._current_row = []
        elif t in {"td", "th"} and self._current_row is not None:
            self._in_cell = True
            self._cell_is_header = t == "th"
            self._cell_chunks = []
        elif t == "br":
            if self._in_cell:
                self._cell_chunks.append(" ")
            elif self._in_caption:
                self._caption_chunks.append(" ")

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t in {"script", "style"}:
            if self._in_ignored > 0:
                self._in_ignored -= 1
            return
        if self._in_ignored > 0:
            return
        if t == "caption" and self._in_caption and self._current_table is not None:
            self._current_table["caption"] = re.sub(
                r"\s+", " ", "".join(self._caption_chunks)
            ).strip()
            self._in_caption = False
        elif t in {"td", "th"} and self._in_cell and self._current_row is not None:
            text = re.sub(r"\s+", " ", "".join(self._cell_chunks)).strip()
            self._current_row.append({"text": text, "is_header": self._cell_is_header})
            self._in_cell = False
        elif t == "tr" and self._current_row is not None and self._current_table is not None:
            if any(cell["text"] for cell in self._current_row):
                self._current_table["rows"].append(self._current_row)
            self._current_row = None
        elif t == "table" and self._current_table is not None:
            self.tables.append(self._current_table)
            self._current_table = None

    def handle_data(self, data: str) -> None:
        if self._in_ignored > 0:
            return
        cleaned = re.sub(r"\s+", " ", data).strip()
        if not cleaned:
            return
        if self._in_cell:
            self._cell_chunks.append(cleaned + " ")
        elif self._in_caption:
            self._caption_chunks.append(cleaned + " ")
        elif self._current_table is None:
            self._outside_chunks.append(cleaned)


def _normalize_dam_name(text: str) -> str | None:
    match = _DAM_TOKEN_RE.search(text or "")
    if not match:
        return None
    return _CANONICAL_DAM_NAMES.get(match.group(1).lower())


def _parse_level_value(text: str) -> float | None:
    if not text:
        return None
    cleaned = text.replace(",", "").strip()
    match = _LEVEL_VALUE_RE.match(cleaned)
    if not match:
        return None
    try:
        val = float(match.group(1))
    except ValueError:
        return None
    return val if math.isfinite(val) else None


def _clean_timestamp_text(raw: str) -> str:
    cleaned = re.sub(r"\s+", " ", raw or "").strip()
    cleaned = re.sub(r"\b(?:PHT|PST|UTC|GMT)\b", "", cleaned, flags=re.IGNORECASE).strip()
    cleaned = re.sub(r"\s+,", ",", cleaned)
    return cleaned.strip(" ,;-")


def _parse_timestamp_text(
    raw: str,
    *,
    fallback_date: datetime | None = None,
) -> datetime | None:
    cleaned = _clean_timestamp_text(raw)
    if not cleaned:
        return None

    iso_candidate = cleaned.replace("Z", "+00:00")
    try:
        parsed_iso = datetime.fromisoformat(iso_candidate)
        return _utcnow_naive(parsed_iso)
    except ValueError:
        pass

    datetime_formats = (
        "%Y-%m-%d %H:%M:%S",
        "%Y-%m-%d %H:%M",
        "%Y/%m/%d %H:%M:%S",
        "%Y/%m/%d %H:%M",
        "%m/%d/%Y %I:%M %p",
        "%m/%d/%Y %H:%M",
        "%d/%m/%Y %I:%M %p",
        "%d/%m/%Y %H:%M",
        "%b %d, %Y %I:%M %p",
        "%B %d, %Y %I:%M %p",
        "%b %d %Y %I:%M %p",
        "%B %d %Y %I:%M %p",
        "%b %d, %Y %H:%M",
        "%B %d, %Y %H:%M",
        "%d %b %Y %I:%M %p",
        "%d %B %Y %I:%M %p",
        "%d %b %Y %H:%M",
        "%d %B %Y %H:%M",
        "%I:%M %p %b %d, %Y",
        "%I:%M %p %B %d, %Y",
        "%I:%M %p, %b %d, %Y",
        "%I:%M %p, %B %d, %Y",
        "%I:%M %p %d %b %Y",
        "%I:%M %p %d %B %Y",
        "%H:%M %d %b %Y",
        "%H:%M %d %B %Y",
    )
    for fmt in datetime_formats:
        try:
            return datetime.strptime(cleaned, fmt)
        except ValueError:
            continue

    date_only_formats = (
        "%Y-%m-%d",
        "%Y/%m/%d",
        "%m/%d/%Y",
        "%d/%m/%Y",
        "%b %d, %Y",
        "%B %d, %Y",
        "%d %b %Y",
        "%d %B %Y",
    )
    for fmt in date_only_formats:
        try:
            return datetime.strptime(cleaned, fmt)
        except ValueError:
            continue

    # Time-only fallback (e.g., "08:00 AM" or "8:00 AM") combined with fallback_date.
    time_match = _TIME_ONLY_RE.fullmatch(cleaned)
    if time_match and fallback_date is not None:
        hour = int(time_match.group(1))
        minute = int(time_match.group(2))
        second = int(time_match.group(3) or 0)
        ampm = (time_match.group(4) or "").lower()
        if ampm == "pm" and hour < 12:
            hour += 12
        elif ampm == "am" and hour == 12:
            hour = 0
        if 0 <= hour <= 23 and 0 <= minute <= 59 and 0 <= second <= 59:
            return datetime(
                fallback_date.year,
                fallback_date.month,
                fallback_date.day,
                hour,
                minute,
                second,
            )

    return None


def _extract_embedded_timestamp(
    text: str,
    *,
    fallback_date: datetime | None = None,
) -> datetime | None:
    if not text:
        return None
    as_of_match = _AS_OF_RE.search(text)
    if as_of_match:
        parsed = _parse_timestamp_text(as_of_match.group(1), fallback_date=fallback_date)
        if parsed is not None:
            return parsed

    patterns = (
        r"\d{4}-\d{2}-\d{2}[T\s]\d{2}:\d{2}(?::\d{2})?(?:Z|[+-]\d{2}:\d{2})?",
        r"\d{1,2}/\d{1,2}/\d{4}\s+\d{1,2}:\d{2}(?:\s*[AP]M)?",
        r"\d{1,2}\s+[A-Za-z]{3,9}\s+\d{4}\s+\d{1,2}:\d{2}(?:\s*[AP]M)?",
        r"[A-Za-z]{3,9}\s+\d{1,2},\s*\d{4}\s+\d{1,2}:\d{2}(?:\s*[AP]M)?",
        r"\d{1,2}:\d{2}\s*[AP]M(?:,)?\s+[A-Za-z]{3,9}\s+\d{1,2},\s*\d{4}",
        r"\d{1,2}:\d{2}\s*[AP]M(?:,)?\s+\d{1,2}\s+[A-Za-z]{3,9}\s+\d{4}",
        r"\d{4}-\d{2}-\d{2}",
    )
    for pattern in patterns:
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            parsed = _parse_timestamp_text(match.group(0), fallback_date=fallback_date)
            if parsed is not None:
                return parsed
    return None


def _identify_columns(header_row: list[dict[str, Any]]) -> dict[str, int | None]:
    headers = [cell["text"].strip().lower() for cell in header_row]
    dam_col: int | None = None
    level_col: int | None = None
    datetime_col: int | None = None
    date_col: int | None = None
    time_col: int | None = None

    for idx, h in enumerate(headers):
        if dam_col is None and any(k in h for k in ("dam", "reservoir", "station")):
            dam_col = idx
            continue
        if level_col is None and (
            "rwl" in h
            or "water level" in h
            or "current level" in h
            or (
                ("level" in h or "elevation" in h)
                and not any(
                    excl in h
                    for excl in (
                        "nhwl",
                        "normal",
                        "rule",
                        "spill",
                        "critical",
                        "alert",
                        "min",
                        "max",
                        "dev",
                        "diff",
                        "change",
                    )
                )
            )
        ):
            level_col = idx
            continue
        if ("date" in h and "time" in h) or "obs" in h or "as of" in h or "updated" in h:
            if datetime_col is None:
                datetime_col = idx
        elif "date" in h and date_col is None:
            date_col = idx
        elif "time" in h and time_col is None:
            time_col = idx

    return {
        "dam_col": dam_col,
        "level_col": level_col,
        "datetime_col": datetime_col,
        "date_col": date_col,
        "time_col": time_col,
    }


def parse_pagasa_dam_html(
    html: str,
    *,
    reference_time: datetime | None = None,
    source_url: str = PAGASA_DAM_URL,
) -> list[dict[str, Any]]:
    """Parse Angat, Ipo, and Bustos water levels from PAGASA dam-information HTML.

    Enforces plausibility bounds per dam so malformed HTML values are dropped.
    """
    if not html or not html.strip():
        return []

    ref_dt = _utcnow_naive(reference_time)
    parser = _PagasaTableParser()
    parser.feed(html)
    parser.close()

    page_fallback_dt = _extract_embedded_timestamp(
        " ".join(parser._outside_chunks),
        fallback_date=ref_dt,
    )

    readings: list[dict[str, Any]] = []
    seen_dams: set[str] = set()

    for table in parser.tables:
        rows = table["rows"]
        if not rows:
            continue

        table_fallback_dt = (
            _extract_embedded_timestamp(table.get("caption", ""), fallback_date=ref_dt)
            or _extract_embedded_timestamp(table.get("context", ""), fallback_date=ref_dt)
            or page_fallback_dt
            or ref_dt
        )

        col_map: dict[str, int | None] = {
            "dam_col": None,
            "level_col": None,
            "datetime_col": None,
            "date_col": None,
            "time_col": None,
        }
        data_rows = rows
        if any(cell["is_header"] for cell in rows[0]):
            col_map = _identify_columns(rows[0])
            data_rows = rows[1:]

        for row in data_rows:
            cell_texts = [cell["text"] for cell in row]
            if not cell_texts:
                continue

            dam_col = col_map["dam_col"]
            dam_name: str | None = None
            dam_idx: int | None = None
            if dam_col is not None and dam_col < len(cell_texts):
                dam_name = _normalize_dam_name(cell_texts[dam_col])
                dam_idx = dam_col
            if dam_name is None:
                for idx, text in enumerate(cell_texts):
                    candidate_dam = _normalize_dam_name(text)
                    if candidate_dam is not None:
                        dam_name = candidate_dam
                        dam_idx = idx
                        break
            if dam_name is None or dam_name in seen_dams:
                continue

            # Extract water level (meters)
            level_m: float | None = None
            level_col = col_map["level_col"]
            if level_col is not None and level_col < len(cell_texts):
                level_m = _parse_level_value(cell_texts[level_col])
            else:
                for idx, text in enumerate(cell_texts):
                    if idx == dam_idx:
                        continue
                    parsed_val = _parse_level_value(text)
                    if parsed_val is not None:
                        level_m = parsed_val
                        break

            if level_m is None or not _is_plausible_dam_level(dam_name, level_m):
                logger.warning(
                    "Discarding implausible or missing PAGASA dam reading for %s: %r",
                    dam_name,
                    level_m,
                )
                continue

            # Extract observation timestamp
            reading_dt: datetime | None = None
            dt_col = col_map["datetime_col"]
            date_col = col_map["date_col"]
            time_col = col_map["time_col"]
            if dt_col is not None and dt_col < len(cell_texts):
                reading_dt = _parse_timestamp_text(
                    cell_texts[dt_col], fallback_date=table_fallback_dt
                )
            elif date_col is not None or time_col is not None:
                parts: list[str] = []
                if date_col is not None and date_col < len(cell_texts) and cell_texts[date_col]:
                    parts.append(cell_texts[date_col])
                if time_col is not None and time_col < len(cell_texts) and cell_texts[time_col]:
                    parts.append(cell_texts[time_col])
                if parts:
                    reading_dt = _parse_timestamp_text(
                        " ".join(parts), fallback_date=table_fallback_dt
                    )

            if reading_dt is None:
                for idx, text in enumerate(cell_texts):
                    if idx == dam_idx or idx == level_col:
                        continue
                    candidate_dt = _parse_timestamp_text(
                        text, fallback_date=table_fallback_dt
                    ) or _extract_embedded_timestamp(text, fallback_date=table_fallback_dt)
                    if candidate_dt is not None:
                        reading_dt = candidate_dt
                        break

            if reading_dt is None:
                reading_dt = table_fallback_dt or datetime.now(timezone.utc).replace(
                    tzinfo=None, second=0, microsecond=0
                )

            seen_dams.add(dam_name)
            readings.append(
                {
                    "dam_name": dam_name,
                    "reading_date": _utcnow_naive(reading_dt),
                    "level_m": round(float(level_m), 4),
                    "source_url": source_url,
                }
            )

    return readings


def fetch_pagasa_dam_readings(
    *,
    url: str = PAGASA_DAM_URL,
    timeout_seconds: float = DEFAULT_PAGASA_TIMEOUT_SECONDS,
    http_get: Callable[..., Any] | None = None,
    reference_time: datetime | None = None,
) -> list[dict[str, Any]]:
    """Fetch PAGASA dam-information HTML and parse validated dam level readings."""
    getter = http_get or httpx.get
    response = getter(url, timeout=float(timeout_seconds))
    if hasattr(response, "raise_for_status"):
        response.raise_for_status()
    html = getattr(response, "text", None)
    if html is None:
        raw_content = getattr(response, "content", b"")
        html = raw_content.decode("utf-8", errors="replace") if isinstance(raw_content, bytes) else str(raw_content)
    return parse_pagasa_dam_html(html, reference_time=reference_time, source_url=url)


def sync_pagasa_dam_levels(
    db: Session,
    *,
    readings: Iterable[dict[str, Any]] | None = None,
    url: str = PAGASA_DAM_URL,
    timeout_seconds: float = DEFAULT_PAGASA_TIMEOUT_SECONDS,
    http_get: Callable[..., Any] | None = None,
    reference_time: datetime | None = None,
) -> dict[str, Any]:
    """Persist new PAGASA dam readings deduplicated by (dam_name, reading_date)."""
    try:
        parsed_readings = (
            list(readings)
            if readings is not None
            else fetch_pagasa_dam_readings(
                url=url,
                timeout_seconds=timeout_seconds,
                http_get=http_get,
                reference_time=reference_time,
            )
        )
    except Exception as exc:
        logger.warning("Failed to fetch/parse PAGASA dam readings: %s", exc)
        return {
            "status": "error",
            "inserted": 0,
            "skipped": 0,
            "dams": [],
            "error": str(exc),
        }

    if not parsed_readings:
        return {
            "status": "no_readings",
            "inserted": 0,
            "skipped": 0,
            "dams": [],
            "error": None,
        }

    inserted = 0
    skipped = 0
    dams_seen: list[str] = []
    batch_keys: set[tuple[str, datetime]] = set()

    try:
        for item in parsed_readings:
            dam_name = _normalize_dam_name(str(item.get("dam_name", ""))) or str(
                item.get("dam_name", "")
            ).strip()
            raw_level = item.get("level_m")
            raw_date = item.get("reading_date")
            source_url = str(item.get("source_url") or url).strip() or url

            if raw_level is None or raw_date is None or not dam_name:
                skipped += 1
                continue
            try:
                level_m = float(raw_level)
            except (TypeError, ValueError):
                skipped += 1
                continue
            if not _is_plausible_dam_level(dam_name, level_m):
                logger.warning(
                    "Skipping implausible dam level during sync for %s: %r",
                    dam_name,
                    level_m,
                )
                skipped += 1
                continue

            if isinstance(raw_date, str):
                parsed_dt = _parse_timestamp_text(raw_date)
                if parsed_dt is None:
                    skipped += 1
                    continue
                reading_date = _utcnow_naive(parsed_dt)
            elif isinstance(raw_date, datetime):
                reading_date = _utcnow_naive(raw_date)
            else:
                skipped += 1
                continue

            if dam_name not in dams_seen:
                dams_seen.append(dam_name)

            dedup_key = (dam_name, reading_date)
            if dedup_key in batch_keys:
                skipped += 1
                continue

            existing = (
                db.query(DamLevel)
                .filter(
                    DamLevel.dam_name == dam_name,
                    DamLevel.reading_date == reading_date,
                )
                .first()
            )
            if existing is not None:
                batch_keys.add(dedup_key)
                skipped += 1
                continue

            db.add(
                DamLevel(
                    dam_name=dam_name,
                    reading_date=reading_date,
                    level_m=round(level_m, 4),
                    source_url=source_url,
                )
            )
            batch_keys.add(dedup_key)
            inserted += 1

        if inserted > 0:
            db.commit()

        return {
            "status": "ok",
            "inserted": inserted,
            "skipped": skipped,
            "dams": dams_seen,
            "error": None,
        }
    except Exception as exc:
        db.rollback()
        logger.warning("Database error while syncing PAGASA dam levels: %s", exc)
        return {
            "status": "error",
            "inserted": 0,
            "skipped": 0,
            "dams": [],
            "error": str(exc),
        }


def sync_pagasa_dam_levels_if_due(
    db: Session,
    *,
    now: datetime | None = None,
    url: str = PAGASA_DAM_URL,
    timeout_seconds: float = DEFAULT_PAGASA_TIMEOUT_SECONDS,
    http_get: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Run PAGASA dam level sync if enabled and polling interval has elapsed.

    Records the attempt timestamp before fetching so network/parse failures act as
    a circuit breaker until the next interval and never fail worker cycles.
    """
    global _last_pagasa_attempt_at

    if not is_pagasa_poller_enabled():
        return {
            "status": "disabled",
            "inserted": 0,
            "skipped": 0,
            "dams": [],
            "error": None,
        }

    current_now = _utcnow_naive(now)
    interval_minutes = get_pagasa_poll_interval_minutes()
    if (
        _last_pagasa_attempt_at is not None
        and (current_now - _last_pagasa_attempt_at) < timedelta(minutes=interval_minutes)
    ):
        return {
            "status": "skipped_interval",
            "inserted": 0,
            "skipped": 0,
            "dams": [],
            "error": None,
        }

    # Record attempt timestamp up-front so transient outages circuit-break until next interval.
    _last_pagasa_attempt_at = current_now
    try:
        return sync_pagasa_dam_levels(
            db,
            url=url,
            timeout_seconds=timeout_seconds,
            http_get=http_get,
            reference_time=current_now,
        )
    except Exception as exc:
        logger.warning("PAGASA dam level sync failed unexpectedly: %s", exc)
        return {
            "status": "error",
            "inserted": 0,
            "skipped": 0,
            "dams": [],
            "error": str(exc),
        }
