import os
import shutil
import sys
import tempfile
from pathlib import Path

# Ensure backend and ml directories are on sys.path
backend_dir = Path(__file__).resolve().parents[1]
repo_root = backend_dir.parent
ml_dir = repo_root / "ml"

if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))
if str(backend_dir) not in sys.path:
    sys.path.insert(0, str(backend_dir))
if str(ml_dir) not in sys.path:
    sys.path.insert(0, str(ml_dir))

import pytest
from sqlalchemy import create_engine, event
from sqlalchemy.orm import sessionmaker

# Setup test database file paths
test_dir = Path(tempfile.gettempdir()) / f"tanaw_pytest_{os.getpid()}"
test_dir.mkdir(parents=True, exist_ok=True)
template_db_path = test_dir / "tanaw_test_template.db"
test_db_path = test_dir / "tanaw_test.db"
test_db_url = f"sqlite:///{test_db_path.as_posix()}"

# Ensure DATABASE_URL points to test database before app modules load
os.environ["DATABASE_URL"] = test_db_url

from app.db.base import Base
from app.db import session as db_session
from app.db.session import setup_sqlite_spatial
import seed_demo_data


@pytest.fixture(scope="session", autouse=True)
def setup_test_template_db():
    """Initializes and seeds the pristine test template SQLite database once per test session."""
    if template_db_path.exists():
        try:
            template_db_path.unlink()
        except Exception:
            pass

    tpl_engine = create_engine(
        f"sqlite:///{template_db_path.as_posix()}",
        connect_args={"check_same_thread": False},
    )
    event.listen(tpl_engine, "connect", setup_sqlite_spatial)
    Base.metadata.create_all(bind=tpl_engine)

    TplSession = sessionmaker(autocommit=False, autoflush=False, bind=tpl_engine)
    db = TplSession()
    try:
        seed_demo_data.seed_watershed_boundary(db)
        seed_demo_data.seed_municipality_boundaries(db)
        seed_demo_data.seed_access_corridors(db)
        seed_demo_data.seed_dam_levels(db)
        seed_demo_data.seed_flood_reports(db)
        seed_demo_data.seed_users(db)
        seed_demo_data.seed_demo_events_and_alerts(db)
    finally:
        db.close()
        tpl_engine.dispose()

    # Initial copy to test database
    if test_db_path.exists():
        try:
            test_db_path.unlink()
        except Exception:
            pass
    shutil.copyfile(template_db_path, test_db_path)

    # Rebind app engine to test_db_url
    db_session.engine.dispose()
    db_session.DATABASE_URL = test_db_url
    db_session.engine = create_engine(
        test_db_url,
        connect_args={"check_same_thread": False},
    )
    event.listen(db_session.engine, "connect", setup_sqlite_spatial)
    db_session.SessionLocal.configure(bind=db_session.engine)

    yield

    # Clean up at end of session
    db_session.engine.dispose()
    for ext in ("", "-wal", "-shm", "-journal"):
        for base in (test_db_path, template_db_path):
            p = base.with_name(base.name + ext)
            if p.exists():
                try:
                    p.unlink()
                except Exception:
                    pass


@pytest.fixture(autouse=True)
def reset_database():
    """Resets the active test database from the template before each test to eliminate state bleed."""
    db_session.engine.dispose()
    for ext in ("-wal", "-shm", "-journal"):
        extra = test_db_path.with_name(test_db_path.name + ext)
        if extra.exists():
            try:
                extra.unlink()
            except Exception:
                pass
    shutil.copyfile(template_db_path, test_db_path)
    yield
    db_session.engine.dispose()
