"""Persistent raster storage path resolution and retention cleanup helpers."""
from __future__ import annotations

import json
import logging
import os
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Sequence

from sqlalchemy.orm import Session

from app.core.config import parse_int_env
from app.core.enums import ProcessingStatus
from app.models.models import DegradationEvent, NdviScene, ProcessingJob

logger = logging.getLogger(__name__)

DEFAULT_RASTER_RETENTION_DAYS = 90
PROTECTED_STATIC_FILES = frozenset({"angat_jrc_max_extent.tif", "angat_copernicus_dem.tif"})
EVIDENCE_IMAGE_SUFFIX = ".evidence.png"
DERIVED_RASTER_SUFFIXES: tuple[str, ...] = (
    ".ndvi.tif",
    ".true-color.tif",
    ".change-map.tif",
    ".jrc-water.tif",
)
SCENE_SIDECAR_SUFFIXES: tuple[str, ...] = (
    ".ndvi.tif",
    ".true-color.tif",
    ".change-map.tif",
    ".metadata.json",
    ".jrc-water.tif",
    ".compound-signals.json",
)
TEMP_FILE_SUFFIXES = frozenset({".tmp", ".part"})


def get_raster_storage_root() -> Path:
    """Resolve and ensure the directory used for persistent raster storage."""
    configured = os.getenv("RASTER_STORAGE_ROOT", "").strip()
    if configured:
        root = Path(configured)
    elif Path("/ml").is_dir():
        root = Path("/ml/data/raw")
    else:
        root = Path(__file__).resolve().parents[3] / "ml" / "data" / "raw"
    root.mkdir(parents=True, exist_ok=True)
    return root


def get_raster_retention_days() -> int:
    """Read RASTER_RETENTION_DAYS dynamically (default 90), clamped >= 0."""
    return parse_int_env("RASTER_RETENTION_DAYS", DEFAULT_RASTER_RETENTION_DAYS, minimum=0)


def _normalize_path(path: Path) -> Path:
    try:
        return path.resolve()
    except OSError:
        return path.absolute()


def _is_uri_ref(ref: str) -> bool:
    return "://" in ref


def _is_derived_tif(filename: str) -> bool:
    lowered = filename.lower()
    return any(lowered.endswith(suffix) for suffix in DERIVED_RASTER_SUFFIXES)


def _is_raw_tif(path: Path) -> bool:
    lowered = path.name.lower()
    return lowered.endswith(".tif") and not _is_derived_tif(lowered)


def _is_evidence_png(filename: str) -> bool:
    return filename.lower().endswith(EVIDENCE_IMAGE_SUFFIX)


def _protect_raster_and_sidecars(
    raw_ref: str | None,
    root: Path,
    protected_paths: set[Path],
) -> None:
    if not raw_ref:
        return
    ref_str = str(raw_ref).strip()
    if not ref_str or _is_uri_ref(ref_str):
        return
    candidates = [Path(ref_str)]
    if not Path(ref_str).is_absolute():
        candidates.append(root / ref_str)
    for candidate in candidates:
        protected_paths.add(_normalize_path(candidate))
        for suffix in SCENE_SIDECAR_SUFFIXES:
            protected_paths.add(_normalize_path(Path(f"{candidate}{suffix}")))


def _read_metadata_json(raster_ref: str, root: Path) -> dict[str, Any] | None:
    ref_str = str(raster_ref).strip()
    if not ref_str or _is_uri_ref(ref_str):
        return None
    candidates = [Path(f"{ref_str}.metadata.json")]
    if not Path(ref_str).is_absolute():
        candidates.append(root / f"{ref_str}.metadata.json")
    for meta_path in candidates:
        if not meta_path.is_file():
            continue
        try:
            loaded = json.loads(meta_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                return loaded
        except (OSError, json.JSONDecodeError, ValueError) as exc:
            logger.warning("Failed to read scene metadata %s during cleanup: %s", meta_path, exc)
    return None


def _matches_window_pattern(filename: str, window_patterns: set[tuple[str, str]]) -> bool:
    if _is_derived_tif(filename):
        return False
    for date_start, date_end in window_patterns:
        pattern = rf"^angat_.+_{re.escape(date_start)}_{re.escape(date_end)}\.tif$"
        if re.match(pattern, filename):
            return True
    return False


def _matches_any_window_prefix(filename: str, window_patterns: set[tuple[str, str]]) -> bool:
    for date_start, date_end in window_patterns:
        pattern = rf"^angat_.+_{re.escape(date_start)}_{re.escape(date_end)}\.tif.*$"
        if re.match(pattern, filename):
            return True
    return False


def _collect_protected_references(
    db: Session | None,
    root: Path,
    keep_recent_baselines: int,
) -> tuple[set[Path], set[tuple[str, str]]]:
    protected_paths: set[Path] = set()
    protected_windows: set[tuple[str, str]] = set()

    if db is None:
        return protected_paths, protected_windows

    scenes = (
        db.query(NdviScene)
        .order_by(NdviScene.capture_date.desc(), NdviScene.id.desc())
        .all()
    )
    for scene in scenes:
        _protect_raster_and_sidecars(scene.raster_ref, root, protected_paths)
        if scene.raster_ref and not _is_uri_ref(str(scene.raster_ref)) and root.is_dir():
            prefix = f"{Path(str(scene.raster_ref)).name}."
            for candidate_png in root.iterdir():
                if (
                    candidate_png.is_file()
                    and candidate_png.name.startswith(prefix)
                    and _is_evidence_png(candidate_png.name)
                ):
                    protected_paths.add(_normalize_path(candidate_png))

    for (evidence_ref,) in (
        db.query(DegradationEvent.evidence_image_path)
        .filter(DegradationEvent.evidence_image_path.isnot(None))
        .all()
    ):
        ev_str = str(evidence_ref).strip()
        if not ev_str or _is_uri_ref(ev_str):
            continue
        ev_path = Path(ev_str)
        protected_paths.add(_normalize_path(ev_path if ev_path.is_absolute() else root / ev_path))

    keep_n = max(0, int(keep_recent_baselines))
    if keep_n > 0:
        for scene in scenes[:keep_n]:
            if not scene.raster_ref:
                continue
            meta = _read_metadata_json(scene.raster_ref, root)
            if meta is None:
                continue
            hist_path = meta.get("historical_raster_path")
            if isinstance(hist_path, str) and hist_path.strip():
                _protect_raster_and_sidecars(hist_path, root, protected_paths)

    active_jobs = (
        db.query(ProcessingJob)
        .filter(
            ProcessingJob.status.in_(
                [ProcessingStatus.PENDING, ProcessingStatus.PROCESSING]
            )
        )
        .all()
    )
    for job in active_jobs:
        if job.date_start and job.date_end:
            protected_windows.add((str(job.date_start), str(job.date_end)))
        if job.historical_date_start and job.historical_date_end:
            protected_windows.add(
                (str(job.historical_date_start), str(job.historical_date_end))
            )

    if keep_n > 0:
        recent_complete_jobs = (
            db.query(ProcessingJob)
            .filter(
                ProcessingJob.status == ProcessingStatus.COMPLETE,
                ProcessingJob.historical_date_start.isnot(None),
                ProcessingJob.historical_date_end.isnot(None),
            )
            .order_by(
                ProcessingJob.updated_at.desc(),
                ProcessingJob.created_at.desc(),
                ProcessingJob.id.desc(),
            )
            .limit(keep_n)
            .all()
        )
        for job in recent_complete_jobs:
            if job.historical_date_start and job.historical_date_end:
                protected_windows.add(
                    (str(job.historical_date_start), str(job.historical_date_end))
                )

    return protected_paths, protected_windows


def _is_older_than_cutoff(path: Path, cutoff: datetime) -> bool:
    try:
        stat_result = path.stat()
    except FileNotFoundError:
        return False
    except OSError as exc:
        logger.warning("Failed to stat file %s during retention cleanup: %s", path, exc)
        return False
    mtime = datetime.fromtimestamp(stat_result.st_mtime, tz=timezone.utc)
    return mtime < cutoff


def _unlink_file(path: Path, deleted_paths: list[str], deleted_set: set[Path]) -> None:
    norm = _normalize_path(path)
    if norm in deleted_set:
        return
    try:
        path.unlink()
        deleted_paths.append(str(path))
        deleted_set.add(norm)
    except FileNotFoundError:
        return
    except OSError as exc:
        logger.warning("Failed to delete expired file %s: %s", path, exc)


def cleanup_old_rasters(
    db: Session | None,
    *,
    storage_root: str | Path | None = None,
    retention_days: int | None = None,
    keep_recent_baselines: int = 2,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Delete expired unreferenced rasters, orphaned sidecars, and stale temp files."""
    eff_retention_days = (
        get_raster_retention_days()
        if retention_days is None
        else max(0, int(retention_days))
    )
    if eff_retention_days <= 0:
        return {
            "scanned": 0,
            "deleted": 0,
            "deleted_paths": [],
            "kept": 0,
            "retention_days": eff_retention_days,
        }

    root = Path(storage_root) if storage_root is not None else get_raster_storage_root()
    if not root.is_dir():
        return {
            "scanned": 0,
            "deleted": 0,
            "deleted_paths": [],
            "kept": 0,
            "retention_days": eff_retention_days,
        }

    if now is None:
        eff_now = datetime.now(timezone.utc)
    elif now.tzinfo is None:
        eff_now = now.replace(tzinfo=timezone.utc)
    else:
        eff_now = now.astimezone(timezone.utc)
    cutoff = eff_now - timedelta(days=eff_retention_days)

    protected_paths, protected_windows = _collect_protected_references(
        db, root, keep_recent_baselines
    )
    entries = sorted((p for p in root.iterdir() if p.is_file()), key=lambda p: p.name)

    for entry in entries:
        if entry.name in PROTECTED_STATIC_FILES:
            _protect_raster_and_sidecars(str(entry), root, protected_paths)
        elif _is_raw_tif(entry) and _matches_window_pattern(entry.name, protected_windows):
            _protect_raster_and_sidecars(str(entry), root, protected_paths)

    deleted_paths: list[str] = []
    deleted_set: set[Path] = set()

    for entry in entries:
        norm_entry = _normalize_path(entry)
        if norm_entry in protected_paths or entry.name in PROTECTED_STATIC_FILES:
            continue

        if _is_raw_tif(entry):
            if not _is_older_than_cutoff(entry, cutoff):
                continue
            _unlink_file(entry, deleted_paths, deleted_set)
            for suffix in SCENE_SIDECAR_SUFFIXES:
                sidecar = Path(f"{entry}{suffix}")
                if sidecar.is_file() and _normalize_path(sidecar) not in protected_paths:
                    _unlink_file(sidecar, deleted_paths, deleted_set)
            prefix = f"{entry.name}."
            for sibling in entries:
                if (
                    sibling.name.startswith(prefix)
                    and _is_evidence_png(sibling.name)
                    and _normalize_path(sibling) not in protected_paths
                ):
                    _unlink_file(sibling, deleted_paths, deleted_set)
        elif _is_evidence_png(entry.name) or entry.suffix.lower() in TEMP_FILE_SUFFIXES:
            if not _is_older_than_cutoff(entry, cutoff):
                continue
            _unlink_file(entry, deleted_paths, deleted_set)

    scanned = len(entries)
    deleted = len(deleted_paths)
    return {
        "scanned": scanned,
        "deleted": deleted,
        "deleted_paths": deleted_paths,
        "kept": max(0, scanned - deleted),
        "retention_days": eff_retention_days,
    }


def cleanup_stale_job_artifacts(
    db: Session,
    *,
    storage_root: str | Path | None = None,
    stale_jobs: Sequence[ProcessingJob] = (),
    active_jobs: Sequence[ProcessingJob] = (),
) -> list[str]:
    """Delete orphaned temporary files and unreferenced partial artifacts for stale jobs."""
    root = Path(storage_root) if storage_root is not None else get_raster_storage_root()
    if not root.is_dir():
        return []

    protected_paths, _ = _collect_protected_references(db, root, keep_recent_baselines=2)

    active_windows: set[tuple[str, str]] = set()
    for job in active_jobs:
        if job.date_start and job.date_end:
            active_windows.add((str(job.date_start), str(job.date_end)))
        if job.historical_date_start and job.historical_date_end:
            active_windows.add(
                (str(job.historical_date_start), str(job.historical_date_end))
            )

    pending_windows: set[tuple[str, str]] = set()
    for job in (
        db.query(ProcessingJob)
        .filter(ProcessingJob.status == ProcessingStatus.PENDING)
        .all()
    ):
        if job.date_start and job.date_end:
            pending_windows.add((str(job.date_start), str(job.date_end)))
        if job.historical_date_start and job.historical_date_end:
            pending_windows.add(
                (str(job.historical_date_start), str(job.historical_date_end))
            )

    stale_unpersisted_windows: set[tuple[str, str]] = {
        (str(job.date_start), str(job.date_end))
        for job in stale_jobs
        if job.scene_id is None and job.date_start and job.date_end
    }

    entries = sorted((p for p in root.iterdir() if p.is_file()), key=lambda p: p.name)
    for entry in entries:
        if entry.name in PROTECTED_STATIC_FILES:
            _protect_raster_and_sidecars(str(entry), root, protected_paths)
        elif _matches_any_window_prefix(entry.name, active_windows):
            protected_paths.add(_normalize_path(entry))
        elif _is_raw_tif(entry) and _matches_window_pattern(entry.name, pending_windows):
            _protect_raster_and_sidecars(str(entry), root, protected_paths)

    deleted_paths: list[str] = []
    deleted_set: set[Path] = set()
    can_prune_unattributed_temps = bool(stale_jobs) or not active_jobs

    for entry in entries:
        norm_entry = _normalize_path(entry)
        if norm_entry in protected_paths or entry.name in PROTECTED_STATIC_FILES:
            continue

        is_temp = entry.suffix.lower() in TEMP_FILE_SUFFIXES
        is_stale_unpersisted = bool(stale_unpersisted_windows) and _matches_any_window_prefix(
            entry.name, stale_unpersisted_windows
        )

        if is_stale_unpersisted or (is_temp and can_prune_unattributed_temps):
            _unlink_file(entry, deleted_paths, deleted_set)

    return deleted_paths
