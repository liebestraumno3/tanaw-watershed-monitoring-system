"""Idempotent production database bootstrap for reference boundaries and initial admin."""
from __future__ import annotations

import logging
import os
import sys
from pathlib import Path
from typing import Any

if __name__ == "__main__" and __package__ in (None, ""):
    _backend_dir = str(Path(__file__).resolve().parents[1])
    if _backend_dir not in sys.path:
        sys.path.insert(0, _backend_dir)

from sqlalchemy.orm import Session

from app.core.enums import Office
from app.core.security import hash_password
from app.db.session import SessionLocal
from app.models.models import User
from app.services.ml_persistence import bootstrap_reference_boundaries

logger = logging.getLogger(__name__)

DEFAULT_BOOTSTRAP_ADMIN_NAME = "TANAW Administrator"
DEFAULT_BOOTSTRAP_ADMIN_OFFICE = Office.PDRRMO


def _resolve_admin_office(raw_office: str | Office | None) -> Office:
    if raw_office is None:
        env_office = os.getenv("BOOTSTRAP_ADMIN_OFFICE", "").strip().lower()
        if not env_office:
            return DEFAULT_BOOTSTRAP_ADMIN_OFFICE
        return Office(env_office)
    if isinstance(raw_office, Office):
        return raw_office
    normalized = raw_office.strip().lower()
    if not normalized:
        return DEFAULT_BOOTSTRAP_ADMIN_OFFICE
    return Office(normalized)


def _resolve_admin_name(raw_name: str | None) -> str:
    candidate = raw_name if raw_name is not None else os.getenv("BOOTSTRAP_ADMIN_NAME", "")
    normalized = candidate.strip()
    return normalized or DEFAULT_BOOTSTRAP_ADMIN_NAME


def bootstrap_production_db(
    db: Session | None = None,
    *,
    admin_email: str | None = None,
    admin_password: str | None = None,
    admin_name: str | None = None,
    admin_office: str | Office | None = None,
) -> dict[str, Any]:
    """Idempotently initialize reference polygons and an optional initial admin account.

    This production bootstrap never inserts synthetic scenes, events, alerts,
    dam readings, or flood reports.
    """
    owns_session = db is None
    session = db if db is not None else SessionLocal()

    try:
        watershed, municipalities = bootstrap_reference_boundaries(session)

        resolved_email = (
            admin_email if admin_email is not None else os.getenv("BOOTSTRAP_ADMIN_EMAIL", "")
        ).strip()
        resolved_password = (
            admin_password
            if admin_password is not None
            else os.getenv("BOOTSTRAP_ADMIN_PASSWORD", "")
        )

        admin_action = "skipped_missing_credentials"
        admin_user_id: int | None = None

        existing_admin = session.query(User).filter(User.role == "admin").first()
        if existing_admin is not None:
            admin_action = "skipped_existing_admin"
            admin_user_id = existing_admin.id
        elif resolved_email and resolved_password and resolved_password.strip():
            resolved_name = _resolve_admin_name(admin_name)
            resolved_office = _resolve_admin_office(admin_office)
            hashed = hash_password(resolved_password)

            existing_user = session.query(User).filter(User.email == resolved_email).first()
            if existing_user is not None:
                existing_user.name = resolved_name
                existing_user.office = resolved_office
                existing_user.municipality = None
                existing_user.role = "admin"
                existing_user.hashed_password = hashed
                session.commit()
                session.refresh(existing_user)
                admin_action = "promoted"
                admin_user_id = existing_user.id
                logger.info(
                    "Promoted existing account to bootstrap admin (user_id=%s, office=%s)",
                    existing_user.id,
                    resolved_office.value,
                )
            else:
                new_admin = User(
                    name=resolved_name,
                    office=resolved_office,
                    municipality=None,
                    email=resolved_email,
                    role="admin",
                    hashed_password=hashed,
                )
                session.add(new_admin)
                session.commit()
                session.refresh(new_admin)
                admin_action = "created"
                admin_user_id = new_admin.id
                logger.info(
                    "Created bootstrap admin account (user_id=%s, office=%s)",
                    new_admin.id,
                    resolved_office.value,
                )
        else:
            logger.info(
                "Skipped bootstrap admin creation: BOOTSTRAP_ADMIN_EMAIL/PASSWORD not configured"
            )

        return {
            "watershed_boundary_id": watershed.id,
            "municipality_boundaries_count": len(municipalities),
            "municipalities": [
                m.municipality.value if hasattr(m.municipality, "value") else str(m.municipality)
                for m in municipalities
            ],
            "admin_action": admin_action,
            "admin_created": admin_action == "created",
            "admin_promoted": admin_action == "promoted",
            "admin_user_id": admin_user_id,
        }
    except Exception:
        session.rollback()
        raise
    finally:
        if owns_session:
            session.close()


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    summary = bootstrap_production_db()
    logger.info(
        "Bootstrap complete: watershed_boundary_id=%s municipalities=%d admin_action=%s",
        summary["watershed_boundary_id"],
        summary["municipality_boundaries_count"],
        summary["admin_action"],
    )


if __name__ == "__main__":
    main()
