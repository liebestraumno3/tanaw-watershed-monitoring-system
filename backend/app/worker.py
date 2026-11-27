"""Durable background worker for TANAW satellite scene ingestion and maintenance."""
from __future__ import annotations

import inspect
import logging
import signal
import sys
import threading
import time
from datetime import date
from pathlib import Path
from typing import Any

if __name__ == "__main__" and __package__ in (None, ""):
    _backend_dir = str(Path(__file__).resolve().parents[1])
    if _backend_dir not in sys.path:
        sys.path.insert(0, _backend_dir)

from sqlalchemy import inspect as sa_inspect
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app.bootstrap import bootstrap_production_db
from app.core.config import parse_int_env
from app.db.session import SessionLocal
from app.models.models import ProcessingJob
from app.services.pagasa_telemetry import sync_pagasa_dam_levels_if_due
from app.services.raster_storage import cleanup_old_rasters
from app.services.scene_jobs import (
    SessionLocal as SceneJobsSessionLocal,
    claim_next_pending_job,
    enqueue_scheduled_yoy_scan,
    ensure_cold_start_backfill,
    recover_stale_jobs,
    run_real_scene_job,
)

logger = logging.getLogger(__name__)

DEFAULT_WORKER_POLL_SECONDS = 15
REQUIRED_SCHEMA_TABLES = (
    "watershed_boundary",
    "municipality_boundaries",
    "ndvi_scenes",
    "processing_jobs",
)
REQUIRED_JOB_COLUMNS = frozenset(
    {"retry_count", "max_retries", "started_at", "trigger_source"}
)


def get_worker_poll_seconds() -> int:
    """Read WORKER_POLL_SECONDS dynamically (default 15), clamped >= 1."""
    return parse_int_env("WORKER_POLL_SECONDS", DEFAULT_WORKER_POLL_SECONDS, minimum=1)


def _should_pass_session_to_runner(session: Session, caller_provided_db: bool) -> bool:
    if caller_provided_db:
        return True
    worker_bind = SessionLocal.kw.get("bind")
    jobs_bind = SceneJobsSessionLocal.kw.get("bind")
    session_bind = session.get_bind()
    return (
        session_bind is not None
        and jobs_bind is not None
        and (worker_bind is not jobs_bind or session_bind is not jobs_bind)
    )


def _execute_claimed_job(job_id: str, session: Session, caller_provided_db: bool) -> None:
    try:
        params = inspect.signature(run_real_scene_job).parameters
    except (TypeError, ValueError):
        params = {}
    if "db" in params and _should_pass_session_to_runner(session, caller_provided_db):
        run_real_scene_job(job_id, db=session)
    else:
        run_real_scene_job(job_id)


def run_worker_cycle(
    *,
    db: Session | None = None,
    today: date | None = None,
) -> dict[str, Any]:
    """Run one deterministic worker pass: watchdog -> backfill -> YoY -> claim/run -> cleanup."""
    owns_session = db is None
    session = db if db is not None else SessionLocal()
    try:
        watchdog = recover_stale_jobs(session)
        backfill_job = ensure_cold_start_backfill(session, today=today)
        scheduled_job = enqueue_scheduled_yoy_scan(session, today=today)
        claimed_job = claim_next_pending_job(session)

        executed_job_status: str | None = None
        if claimed_job is not None:
            claimed_id = claimed_job.id
            _execute_claimed_job(claimed_id, session, not owns_session)
            session.expire_all()
            refreshed = (
                session.query(ProcessingJob)
                .filter(ProcessingJob.id == claimed_id)
                .first()
            )
            if refreshed is not None:
                executed_job_status = (
                    refreshed.status.value
                    if hasattr(refreshed.status, "value")
                    else str(refreshed.status)
                )

        cleanup = cleanup_old_rasters(session)
        try:
            pagasa_sync = sync_pagasa_dam_levels_if_due(session)
        except Exception as exc:
            logger.warning("PAGASA dam level polling failed in worker cycle: %s", exc)
            pagasa_sync = {
                "status": "error",
                "inserted": 0,
                "skipped": 0,
                "dams": [],
                "error": str(exc),
            }
        return {
            "watchdog": watchdog,
            "backfill_job_id": backfill_job.id if backfill_job is not None else None,
            "scheduled_job_id": scheduled_job.id if scheduled_job is not None else None,
            "claimed_job_id": claimed_job.id if claimed_job is not None else None,
            "executed_job_status": executed_job_status,
            "cleanup": cleanup,
            "pagasa_sync": pagasa_sync,
        }
    finally:
        if owns_session:
            session.close()


def _is_schema_ready() -> bool:
    try:
        with SessionLocal() as db:
            bind = db.get_bind()
            if bind is None:
                return False
            inspector = sa_inspect(bind)
            if not all(inspector.has_table(table) for table in REQUIRED_SCHEMA_TABLES):
                return False
            job_columns = {
                col["name"] for col in inspector.get_columns("processing_jobs")
            }
            return REQUIRED_JOB_COLUMNS.issubset(job_columns)
    except SQLAlchemyError as exc:
        logger.info("Database not ready for worker startup yet: %s", exc)
        return False


def _wait_for_schema(
    stop_event: threading.Event,
    *,
    timeout_seconds: float = 120.0,
    poll_interval: float = 2.0,
) -> bool:
    deadline = time.monotonic() + max(0.0, float(timeout_seconds))
    while not stop_event.is_set():
        if _is_schema_ready():
            return True
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return False
        logger.info("Waiting for migrated database schema before starting worker loop")
        stop_event.wait(min(max(0.05, float(poll_interval)), remaining))
    return False


def main(
    *,
    max_cycles: int | None = None,
    stop_event: threading.Event | None = None,
    schema_timeout_seconds: float = 120.0,
    schema_poll_interval: float = 2.0,
) -> int:
    """Entry point for ``python -m app.worker``."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    shutdown_event = stop_event if stop_event is not None else threading.Event()

    def _handle_shutdown(signum: int, _frame: object) -> None:
        logger.info("Worker received signal %s; stopping gracefully", signum)
        shutdown_event.set()

    previous_handlers: list[tuple[int, Any]] = []
    if threading.current_thread() is threading.main_thread():
        for sig_name in ("SIGINT", "SIGTERM"):
            sig = getattr(signal, sig_name, None)
            if sig is not None:
                previous_handlers.append((sig, signal.getsignal(sig)))
                signal.signal(sig, _handle_shutdown)

    try:
        if not _wait_for_schema(
            shutdown_event,
            timeout_seconds=schema_timeout_seconds,
            poll_interval=schema_poll_interval,
        ):
            if shutdown_event.is_set():
                logger.info("Worker shutdown requested while waiting for schema")
                return 0
            raise RuntimeError("Database schema was not migrated before worker startup timeout")

        with SessionLocal() as db:
            try:
                bootstrap_params = inspect.signature(bootstrap_production_db).parameters
            except (TypeError, ValueError):
                bootstrap_params = {}
            if "db" in bootstrap_params:
                bootstrap_production_db(db)
            else:
                bootstrap_production_db()
            startup_recovery = recover_stale_jobs(db)
            logger.info(
                "Worker startup complete: stale_found=%s retried=%s failed=%s",
                startup_recovery["stale_found"],
                startup_recovery["retried"],
                startup_recovery["failed"],
            )

        cycles_completed = 0
        while not shutdown_event.is_set():
            if max_cycles is not None and cycles_completed >= max_cycles:
                break
            try:
                summary = run_worker_cycle()
                logger.info(
                    "Worker cycle complete: claimed=%s status=%s backfill=%s scheduled=%s",
                    summary["claimed_job_id"],
                    summary["executed_job_status"],
                    summary["backfill_job_id"],
                    summary["scheduled_job_id"],
                )
            except Exception:
                logger.exception("Unhandled error in worker cycle")
            cycles_completed += 1
            if max_cycles is not None and cycles_completed >= max_cycles:
                break
            shutdown_event.wait(get_worker_poll_seconds())

        logger.info("Worker exited cleanly after %d cycle(s)", cycles_completed)
        return 0
    finally:
        for sig, prev in previous_handlers:
            signal.signal(sig, prev)


if __name__ == "__main__":
    sys.exit(main())
