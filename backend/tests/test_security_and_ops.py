"""Tests for authentication rate limiting, user management, security headers, and ops artifacts."""
from __future__ import annotations

import importlib
import json
import logging
from datetime import datetime
from pathlib import Path
import threading
import time
from uuid import uuid4

from fastapi.testclient import TestClient
from geoalchemy2.shape import from_shape
import pytest
from shapely.geometry import box

from app.core import config as config_module
from app.core.enums import DetectorLayer, EventStatus, ProcessingStatus
from app.core.rate_limit import SlidingWindowRateLimiter, login_rate_limiter
from app.db.session import SessionLocal
from app.main import app
from app.models.models import DegradationEvent, NdviScene, User
from app.services import raster_storage

client = TestClient(app)
REPO_ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(autouse=True)
def _reset_rate_limiter():
    login_rate_limiter.reset()
    yield
    login_rate_limiter.reset()


def _login_headers(email: str, password: str = "Tanaw@2026!") -> dict[str, str]:
    resp = client.post("/auth/login", json={"email": email, "password": password})
    assert resp.status_code == 200, f"Login failed for {email}: {resp.text}"
    return {"Authorization": f"Bearer {resp.json()['access_token']}"}


# ---------------------------------------------------------------------------
# 1. SlidingWindowRateLimiter & Config
# ---------------------------------------------------------------------------


def test_sliding_window_rate_limiter_enforces_window_clear_reset_and_disable(monkeypatch: pytest.MonkeyPatch):
    now = [100.0]
    monkeypatch.setattr(time, "monotonic", lambda: now[0])

    limiter = SlidingWindowRateLimiter(max_attempts=3, window_seconds=60)
    key_a = ("10.0.0.1", "user@tanaw.gov.ph")
    key_b = ("10.0.0.2", "user@tanaw.gov.ph")

    assert limiter.check_and_record(key_a) == (True, 0)
    now[0] += 10.0
    assert limiter.check_and_record(key_a) == (True, 0)
    now[0] += 10.0
    assert limiter.check_and_record(key_a) == (True, 0)

    allowed, retry_after = limiter.check_and_record(key_a)
    assert allowed is False
    assert retry_after == 40

    # Independent key is unaffected
    assert limiter.check_and_record(key_b) == (True, 0)

    # Advance past the first timestamp (at t=100) + 60s
    now[0] = 160.1
    assert limiter.check_and_record(key_a) == (True, 0)

    # clear() resets one key only
    limiter.clear(key_a)
    assert limiter.check_and_record(key_a) == (True, 0)

    # reset() clears all buckets
    limiter.reset()
    for _ in range(3):
        assert limiter.check_and_record(key_b)[0] is True

    # max_attempts == 0 disables limiting
    disabled = SlidingWindowRateLimiter(max_attempts=0, window_seconds=60)
    for _ in range(25):
        assert disabled.check_and_record("k") == (True, 0)


def test_sliding_window_rate_limiter_thread_safety():
    limiter = SlidingWindowRateLimiter(max_attempts=5, window_seconds=300)
    results: list[bool] = []
    lock = threading.Lock()

    def _worker() -> None:
        allowed, _ = limiter.check_and_record(("127.0.0.1", "concurrent@tanaw.gov.ph"))
        with lock:
            results.append(allowed)

    threads = [threading.Thread(target=_worker) for _ in range(12)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert results.count(True) == 5
    assert results.count(False) == 7


def test_login_rate_limiter_reads_env_dynamically(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("AUTH_RATE_LIMIT_MAX_ATTEMPTS", "2")
    monkeypatch.setenv("AUTH_RATE_LIMIT_WINDOW_SECONDS", "120")

    assert login_rate_limiter.check_and_record(("1.2.3.4", "a@b.c")) == (True, 0)
    assert login_rate_limiter.check_and_record(("1.2.3.4", "a@b.c")) == (True, 0)
    allowed, retry_after = login_rate_limiter.check_and_record(("1.2.3.4", "a@b.c"))
    assert allowed is False
    assert 1 <= retry_after <= 120


def test_settings_new_fields_and_production_defaults(monkeypatch: pytest.MonkeyPatch):
    dev_settings = config_module.Settings(environment="development")
    assert dev_settings.auth_rate_limit_max_attempts == 10
    assert dev_settings.auth_rate_limit_window_seconds == 300
    assert dev_settings.enable_pagasa_poller is False
    assert dev_settings.pagasa_poll_interval_minutes == 360
    assert dev_settings.log_format == "text"

    try:
        monkeypatch.setenv("ENVIRONMENT", "production")
        monkeypatch.setenv("DATABASE_URL", "postgresql+psycopg2://u:p@db:5432/tanaw")
        monkeypatch.setenv("JWT_SECRET", "x" * 32)
        monkeypatch.setenv("CORS_ORIGINS", "https://tanaw.gov.ph")
        monkeypatch.setenv("ENABLE_MOCK_ML", "false")
        monkeypatch.delenv("ENABLE_PAGASA_POLLER", raising=False)
        monkeypatch.delenv("LOG_FORMAT", raising=False)
        monkeypatch.delenv("PAGASA_POLL_INTERVAL_MINUTES", raising=False)

        reloaded = importlib.reload(config_module)
        assert reloaded.settings.environment == "production"
        assert reloaded.settings.enable_pagasa_poller is True
        assert reloaded.settings.pagasa_poll_interval_minutes == 360
        assert reloaded.settings.log_format == "json"

        with pytest.raises(RuntimeError):
            reloaded.Settings(
                environment="production",
                database_url="sqlite:///./bad.db",
                jwt_secret="x" * 32,
                cors_origins=("https://tanaw.gov.ph",),
                enable_mock_ml=False,
            ).validate()
    finally:
        monkeypatch.undo()
        importlib.reload(config_module)


# ---------------------------------------------------------------------------
# 2. Auth Rate Limiting, /auth/me, /auth/change-password, /auth/users
# ---------------------------------------------------------------------------


def test_login_rate_limiting_returns_429_and_clears_on_success(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("AUTH_RATE_LIMIT_MAX_ATTEMPTS", "3")
    monkeypatch.setenv("AUTH_RATE_LIMIT_WINDOW_SECONDS", "60")

    # Repeated valid logins must never trigger 429 because success clears the bucket
    for _ in range(5):
        ok_resp = client.post(
            "/auth/login",
            json={"email": "pdrrmo@tanaw.gov.ph", "password": "Tanaw@2026!"},
        )
        assert ok_resp.status_code == 200

    # 3 failed attempts consume the bucket for this (ip, email)
    for _ in range(3):
        fail_resp = client.post(
            "/auth/login",
            json={"email": "PDRRMO@tanaw.gov.ph", "password": "WrongPassword!"},
        )
        assert fail_resp.status_code == 401

    blocked = client.post(
        "/auth/login",
        json={"email": "pdrrmo@tanaw.gov.ph", "password": "Tanaw@2026!"},
    )
    assert blocked.status_code == 429
    assert int(blocked.headers["Retry-After"]) >= 1

    # Different email still succeeds
    other = client.post(
        "/auth/login",
        json={"email": "denr@tanaw.gov.ph", "password": "Tanaw@2026!"},
    )
    assert other.status_code == 200


def test_auth_me_and_change_password():
    assert client.get("/auth/me").status_code == 401
    headers = _login_headers("pdrrmo@tanaw.gov.ph")

    me_resp = client.get("/auth/me", headers=headers)
    assert me_resp.status_code == 200
    me = me_resp.json()
    assert set(me.keys()) == {"id", "name", "email", "office", "municipality", "role", "phone"}
    assert "hashed_password" not in me
    assert me["email"] == "pdrrmo@tanaw.gov.ph"
    assert me["office"] == "pdrrmo"
    assert me["municipality"] is None
    assert me["role"] == "admin"

    # Wrong current password -> 400
    bad_curr = client.post(
        "/auth/change-password",
        headers=headers,
        json={"current_password": "WrongPassword!", "new_password": "NewValidPassword@2026"},
    )
    assert bad_curr.status_code == 400

    # Short new password -> 422
    short_new = client.post(
        "/auth/change-password",
        headers=headers,
        json={"current_password": "Tanaw@2026!", "new_password": "short"},
    )
    assert short_new.status_code == 422

    # Valid change -> 200 and new password works
    ok_change = client.post(
        "/auth/change-password",
        headers=headers,
        json={"current_password": "Tanaw@2026!", "new_password": "UpdatedTanaw@2026!"},
    )
    assert ok_change.status_code == 200
    assert ok_change.json() == {"status": "password_updated"}

    assert (
        client.post(
            "/auth/login",
            json={"email": "pdrrmo@tanaw.gov.ph", "password": "Tanaw@2026!"},
        ).status_code
        == 401
    )
    assert (
        client.post(
            "/auth/login",
            json={"email": "pdrrmo@tanaw.gov.ph", "password": "UpdatedTanaw@2026!"},
        ).status_code
        == 200
    )


def test_province_admin_user_management_crud_and_rbac():
    pdrrmo_headers = _login_headers("pdrrmo@tanaw.gov.ph")
    municipal_admin_headers = _login_headers("drrmo.norzagaray@tanaw.gov.ph")

    # Unauthenticated -> 401
    assert client.get("/auth/users").status_code == 401

    # Municipal admin (municipality != None) -> 403
    assert client.get("/auth/users", headers=municipal_admin_headers).status_code == 403
    assert (
        client.post(
            "/auth/users",
            headers=municipal_admin_headers,
            json={
                "name": "Blocked User",
                "email": "blocked@tanaw.gov.ph",
                "password": "StrongPassword@2026",
                "office": "drrmo",
                "municipality": "norzagaray",
                "role": "viewer",
            },
        ).status_code
        == 403
    )

    # Province-wide admin lists users without hashed_password
    list_resp = client.get("/auth/users", headers=pdrrmo_headers)
    assert list_resp.status_code == 200
    users = list_resp.json()
    assert len(users) >= 1
    assert all("hashed_password" not in u for u in users)

    # Create reviewer user
    unique_email = f"reviewer.{uuid4().hex[:6]}@tanaw.gov.ph"
    create_resp = client.post(
        "/auth/users",
        headers=pdrrmo_headers,
        json={
            "name": "Provincial Reviewer",
            "email": unique_email,
            "password": "ReviewerPass@2026!",
            "office": "denr",
            "municipality": None,
            "role": "reviewer",
            "phone": "+63-917-555-0101",
        },
    )
    assert create_resp.status_code == 201
    created = create_resp.json()
    assert "hashed_password" not in created
    assert created["email"] == unique_email
    assert created["role"] == "reviewer"
    assert created["office"] == "denr"
    assert created["municipality"] is None

    # Duplicate email -> 409
    dup_resp = client.post(
        "/auth/users",
        headers=pdrrmo_headers,
        json={
            "name": "Duplicate",
            "email": unique_email.upper(),
            "password": "ReviewerPass@2026!",
            "office": "denr",
            "role": "viewer",
        },
    )
    assert dup_resp.status_code == 409

    # Invalid role / short password / invalid office -> 422
    assert (
        client.post(
            "/auth/users",
            headers=pdrrmo_headers,
            json={
                "name": "Bad Role",
                "email": "badrole@tanaw.gov.ph",
                "password": "StrongPassword@2026",
                "office": "pdrrmo",
                "role": "superadmin",
            },
        ).status_code
        == 422
    )
    assert (
        client.post(
            "/auth/users",
            headers=pdrrmo_headers,
            json={
                "name": "Short Pass",
                "email": "shortpass@tanaw.gov.ph",
                "password": "short",
                "office": "pdrrmo",
                "role": "viewer",
            },
        ).status_code
        == 422
    )

    # Province-wide non-admin (reviewer) -> 403 on user management
    reviewer_headers = _login_headers(unique_email, "ReviewerPass@2026!")
    assert client.get("/auth/users", headers=reviewer_headers).status_code == 403
    assert (
        client.patch(
            f"/auth/users/{created['id']}",
            headers=reviewer_headers,
            json={"role": "admin"},
        ).status_code
        == 403
    )

    # PATCH updates user fields and supports clearing municipality
    patch_resp = client.patch(
        f"/auth/users/{created['id']}",
        headers=pdrrmo_headers,
        json={
            "office": "drrmo",
            "municipality": "drt",
            "role": "viewer",
            "phone": "+63-917-000-9999",
        },
    )
    assert patch_resp.status_code == 200
    patched = patch_resp.json()
    assert patched["office"] == "drrmo"
    assert patched["municipality"] == "drt"
    assert patched["role"] == "viewer"
    assert patched["phone"] == "+63-917-000-9999"

    clear_mun = client.patch(
        f"/auth/users/{created['id']}",
        headers=pdrrmo_headers,
        json={"municipality": None},
    )
    assert clear_mun.status_code == 200
    assert clear_mun.json()["municipality"] is None

    assert (
        client.patch(
            "/auth/users/999999",
            headers=pdrrmo_headers,
            json={"role": "viewer"},
        ).status_code
        == 404
    )


# ---------------------------------------------------------------------------
# 3. Middleware, Security Headers, CORS, /ready, and /scenes/export-feedback
# ---------------------------------------------------------------------------


def test_security_headers_request_id_and_structured_logging(
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
):
    with caplog.at_level(logging.INFO, logger="app.main"):
        resp_gen = client.get("/health")
    assert resp_gen.status_code == 200
    generated_id = resp_gen.headers["X-Request-ID"]
    assert len(generated_id) == 32
    assert resp_gen.headers["X-Content-Type-Options"] == "nosniff"
    assert resp_gen.headers["X-Frame-Options"] == "DENY"
    assert resp_gen.headers["Referrer-Policy"] == "strict-origin-when-cross-origin"
    assert any(
        generated_id in rec.message and "/health" in rec.message and "200" in rec.message
        for rec in caplog.records
    )

    # Incoming X-Request-ID is propagated and JSON log format emits valid JSON
    monkeypatch.setattr(
        "app.main.settings",
        config_module.Settings(
            environment="production",
            database_url="postgresql+psycopg2://u:p@db:5432/tanaw",
            jwt_secret="x" * 32,
            cors_origins=("http://localhost:4200",),
            log_format="json",
        ),
    )
    caplog.clear()
    with caplog.at_level(logging.INFO, logger="app.main"):
        resp_prop = client.get("/health", headers={"X-Request-ID": "trace-abc-123"})
    assert resp_prop.headers["X-Request-ID"] == "trace-abc-123"
    json_records = [rec.message for rec in caplog.records if "trace-abc-123" in rec.message]
    assert len(json_records) == 1
    parsed = json.loads(json_records[0])
    assert parsed["request_id"] == "trace-abc-123"
    assert parsed["method"] == "GET"
    assert parsed["path"] == "/health"
    assert parsed["status_code"] == 200
    assert isinstance(parsed["duration_ms"], (int, float))


def test_cors_tightened_methods_and_headers():
    preflight = client.options(
        "/auth/login",
        headers={
            "Origin": "http://localhost:4200",
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "Authorization, Content-Type, X-Request-ID",
        },
    )
    assert preflight.status_code == 200
    allowed_methods = {
        m.strip() for m in preflight.headers["Access-Control-Allow-Methods"].split(",")
    }
    assert allowed_methods == {"GET", "POST", "PATCH", "PUT", "DELETE", "OPTIONS"}
    allowed_headers = {
        h.strip().lower() for h in preflight.headers["Access-Control-Allow-Headers"].split(",")
    }
    # Starlette CORSMiddleware automatically includes CORS-safelisted headers
    assert {"authorization", "content-type", "x-request-id"}.issubset(allowed_headers)
    assert "x-disallowed-header" not in allowed_headers

    rejected_preflight = client.options(
        "/auth/login",
        headers={
            "Origin": "http://localhost:4200",
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "X-Disallowed-Header",
        },
    )
    assert rejected_preflight.status_code == 400


def test_ready_diagnostics_and_db_failure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    gee_key = tmp_path / "gee-key.json"
    gee_key.write_text("{}", encoding="utf-8")
    monkeypatch.setenv("GEE_SERVICE_ACCOUNT_JSON_PATH", str(gee_key))

    ok_resp = client.get("/ready")
    assert ok_resp.status_code == 200
    payload = ok_resp.json()
    assert payload["status"] == "ready"
    assert payload["database"] == "ok"
    assert payload["gee_credentials_present"] is True
    assert isinstance(payload["rf_model_present"], bool)

    monkeypatch.delenv("GEE_SERVICE_ACCOUNT_JSON_PATH", raising=False)
    missing_gee_resp = client.get("/ready")
    assert missing_gee_resp.status_code == 200
    assert missing_gee_resp.json()["gee_credentials_present"] is False

    class _BrokenEngine:
        def connect(self):
            raise RuntimeError("database offline")

    monkeypatch.setattr("app.main.engine", _BrokenEngine())
    fail_resp = client.get("/ready")
    assert fail_resp.status_code == 503


def test_scenes_export_feedback_rbac_and_execution(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    from feature_contract import TEMPORAL_V2_FEATURE_COLUMNS

    monkeypatch.setattr(raster_storage, "get_raster_storage_root", lambda: tmp_path)

    assert client.post("/scenes/export-feedback").status_code == 401
    municipal_headers = _login_headers("drrmo.norzagaray@tanaw.gov.ph")
    assert client.post("/scenes/export-feedback", headers=municipal_headers).status_code == 403

    pdrrmo_headers = _login_headers("pdrrmo@tanaw.gov.ph")
    db = SessionLocal()
    created_scene_id: int | None = None
    try:
        scene = NdviScene(
            capture_date=datetime(2026, 3, 1, 10, 0, 0),
            source="sentinel-2",
            cloud_cover_pct=2.0,
            geometry=from_shape(box(121.05, 14.90, 121.15, 14.98), srid=4326),
            raster_ref=str(tmp_path / "feedback_scene.tif"),
            processing_status=ProcessingStatus.COMPLETE,
        )
        db.add(scene)
        db.flush()
        created_scene_id = scene.id

        snapshot = {col: 0.25 for col in TEMPORAL_V2_FEATURE_COLUMNS}
        snapshot["imagery_mode"] = "sentinel2_median_composite"
        snapshot["fallback_used"] = False
        snapshot["rf_probability"] = 0.91

        db.add(
            DegradationEvent(
                scene_id=scene.id,
                geometry=from_shape(box(121.10, 14.93, 121.11, 14.94), srid=4326),
                hectares_lost=1.5,
                ndvi_delta=-0.30,
                detector_layer=DetectorLayer.BOTH,
                confidence_score=0.91,
                status=EventStatus.CONFIRMED,
                reviewed=True,
                feature_snapshot=snapshot,
            )
        )
        db.commit()

        resp = client.post("/scenes/export-feedback", headers=pdrrmo_headers)
        assert resp.status_code == 200
        summary = resp.json()
        expected_csv = tmp_path / "feedback" / "verified_feedback.csv"
        assert summary["output_path"] == str(expected_csv)
        assert summary["exported_rows"] >= 1
        assert summary["confirmed_rows"] >= 1
        assert expected_csv.is_file()
    finally:
        if created_scene_id is not None:
            db.query(DegradationEvent).filter(DegradationEvent.scene_id == created_scene_id).delete()
            db.query(NdviScene).filter(NdviScene.id == created_scene_id).delete()
            db.commit()
        db.close()


# ---------------------------------------------------------------------------
# 4. Production Packaging & Ops Files
# ---------------------------------------------------------------------------


def test_ops_files_present_and_well_formed():
    import yaml

    dockerignore = (REPO_ROOT / ".dockerignore").read_text(encoding="utf-8")
    for pattern in (
        "backend/debug_*.py",
        "backend/.env",
        "backend/gee-key.json",
        "*.sqlite*",
        "*.db",
        ".git",
        "frontend/node_modules",
        "__pycache__",
        ".pytest_cache",
        "tanaw_accuracy_validation.md",
    ):
        assert pattern in dockerignore

    compose = yaml.safe_load((REPO_ROOT / "docker-compose.prod.yml").read_text(encoding="utf-8"))
    backend_hc = compose["services"]["backend"]["healthcheck"]
    hc_cmd = " ".join(backend_hc["test"])
    assert "urllib.request" in hc_cmd
    assert "http://127.0.0.1:8000/ready" in hc_cmd

    assert compose["services"]["worker"]["depends_on"]["backend"]["condition"] == "service_healthy"
    assert compose["services"]["frontend"]["depends_on"]["backend"]["condition"] == "service_healthy"

    worker_env = compose["services"]["worker"]["environment"]
    assert "ENABLE_PAGASA_POLLER" in worker_env
    assert "PAGASA_POLL_INTERVAL_MINUTES" in worker_env

    backup_script = (REPO_ROOT / "scripts" / "backup_postgres.sh").read_text(encoding="utf-8")
    assert "pg_dump" in backup_script
    assert "set -euo pipefail" in backup_script

    caddyfile = (REPO_ROOT / "deploy" / "Caddyfile.example").read_text(encoding="utf-8")
    assert "reverse_proxy" in caddyfile
    assert "/ready" in caddyfile
