"""Create an idempotent local demo user for dashboard testing.

Run from backend/ with DEMO_PASSWORD supplied in the environment:
    $env:DEMO_PASSWORD = "choose-a-local-password"
    python seed_demo_user.py
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

# Support execution as ``python seed_demo_user.py`` from backend/.
sys.path.insert(0, str(Path(__file__).resolve().parent))

from app.core.enums import Office
from app.core.security import hash_password
from app.db.session import SessionLocal
from app.models.models import User

DEMO_EMAIL = os.getenv("DEMO_EMAIL", "demo@tanaw.example.com")
DEMO_NAME = os.getenv("DEMO_NAME", "TANAW Local Demo")


def _ensure_local_users_table(db) -> None:
    """Bootstrap only the login table for an empty SQLite dev database."""
    if db.bind.dialect.name != "sqlite":
        return
    db.connection().exec_driver_sql(
        """
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY,
            name VARCHAR NOT NULL,
            office VARCHAR NOT NULL,
            municipality VARCHAR,
            email VARCHAR NOT NULL UNIQUE,
            phone VARCHAR,
            role VARCHAR NOT NULL DEFAULT 'viewer',
            hashed_password VARCHAR NOT NULL
        )
        """
    )
    db.commit()


def seed_demo_user() -> str:
    password = os.getenv("DEMO_PASSWORD")
    if not password:
        raise RuntimeError("Set DEMO_PASSWORD before running the seed script")
    db = SessionLocal()
    try:
        _ensure_local_users_table(db)
        user = db.query(User).filter(User.email == DEMO_EMAIL).first()
        if user is None:
            user = User(
                name=DEMO_NAME,
                office=Office.PDRRMO,
                municipality=None,
                email=DEMO_EMAIL,
                role="admin",
                hashed_password=hash_password(password),
            )
            db.add(user)
        else:
            user.name = DEMO_NAME
            user.office = Office.PDRRMO
            user.role = "admin"
            user.hashed_password = hash_password(password)
        db.commit()
        return DEMO_EMAIL
    finally:
        db.close()


if __name__ == "__main__":
    print(f"Seeded local demo user: {seed_demo_user()}")
