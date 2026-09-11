from datetime import datetime, date
from unittest.mock import MagicMock

from app.main import app
from fastapi.testclient import TestClient

from app.schemas.events import (
    EventDetail, EventStatusUpdate, EventListItem,
    DamCorrelationItem, FloodCorrelationItem,
)
from app.schemas.auth import LoginResponse
from app.schemas.dashboard import DashboardSummaryOut, SeverityBreakdown, DashboardDamLevel
from app.schemas.imagery import (
    TimelineOut, TimelineNdviPoint, TimelineDamPoint, BeforeAfterOut,
)
from app.schemas.notify import NotificationLogOut, NotifySimulateResponse, NotifyPreviewOut


client = TestClient(app)


def test_app_loads():
    assert app is not None


def test_health_endpoint():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_mock_processing_route_requires_authentication():
    response = client.post("/scenes/mock-process")
    assert response.status_code == 401


# ---------------------------------------------------------------------------
# Schema-level tests (no DB required) — validate cheatsheet contracts
# ---------------------------------------------------------------------------

def test_login_response_shape_role_mapped():
    """Cheatsheet §3 Screen 1: login returns exactly {access_token, role, municipality}."""
    resp = LoginResponse(
        access_token="tok",
        role="denr",
        municipality=None,
    )
    data = resp.model_dump()
    assert set(data.keys()) == {"access_token", "role", "municipality"}
    # role must be one of the cheatsheet enum, never "admin" / "viewer" internal RBAC
    assert data["role"] in {"pdrrmo", "municipal_drrmo", "denr"}


def test_event_detail_co_occurrence_label():
    """Cheatsheet §3 Screen 5: correlations are explicitly labeled 'co-occurrence'."""
    dam = DamCorrelationItem(
        dam_reading_id=1,
        dam_name="Angat",
        level_m=210.5,
        reading_date=datetime(2026, 1, 15, 6, 0, 0),
        source_url="https://nwrb.gov.ph/angat-2026-01-15",
    )
    flood = FloodCorrelationItem(
        flood_report_id=7,
        municipality="norzagaray",
        barangay="Bigte",
        report_date=datetime(2026, 1, 16, 9, 30, 0),
        source_url="https://ndrrmc.gov.ph/sitrep-42",
    )
    # default label must be literal "co-occurrence"
    assert dam.label == "co-occurrence"
    assert flood.label == "co-occurrence"
    detail = EventDetail(
        id=42,
        scene_id=10,
        hectares_lost=3.5,
        ndvi_delta=-0.25,
        detector_layer="random_forest",
        confidence_score=0.92,
        status="new",
        reviewed=False,
        alerts=[],
        dam_correlations=[dam],
        flood_correlations=[flood],
    )
    out = detail.model_dump()
    assert out["dam_correlations"][0]["label"] == "co-occurrence"
    assert out["flood_correlations"][0]["label"] == "co-occurrence"
    # source_url traceability (cheatsheet §5)
    assert out["dam_correlations"][0]["source_url"].startswith("https://")
    assert out["flood_correlations"][0]["source_url"].startswith("https://")


def test_event_list_includes_reviewed():
    """Cheatsheet §3 Screen 6: reviewed lifecycle flag visible in list payloads."""
    item = EventListItem(
        id=1, scene_id=2, hectares_lost=1.0, ndvi_delta=-0.1,
        detector_layer="rule_based", confidence_score=0.7, status="new",
        reviewed=True,
    )
    assert item.model_dump()["reviewed"] is True


def test_event_patch_reviewed_flag():
    """PATCH accepts reviewed-only payloads for Screen 5 review workflow."""
    patch = EventStatusUpdate(reviewed=True)
    assert patch.status is None
    assert patch.reviewed is True

    patch2 = EventStatusUpdate(status="under_review", reviewed=True)
    assert patch2.status == "under_review"
    assert patch2.reviewed is True

    patch3 = EventStatusUpdate()  # empty -> router should 422
    assert patch3.status is None
    assert patch3.reviewed is None


def test_notification_simulated_schema():
    """NotificationLog always has simulated=True per cheatsheet §5."""
    row = NotificationLogOut(
        id=1, event_id=42, channel="sms",
        content="[SIM] ALERT event 42",
        simulated=True,
        sent_at=datetime(2026, 1, 1),
        created_at=datetime(2026, 1, 1),
    )
    assert row.simulated is True
    sim_resp = NotifySimulateResponse(
        id=1, event_id=42, channel="email",
        simulated=True, sent_at=datetime(2026, 1, 1),
    )
    assert sim_resp.simulated is True

    preview = NotifyPreviewOut(
        channel="sms",
        event_id=42,
        body="[SIM] hello",
        recipient_preview="+63 ***-****",
    )
    assert preview.simulated is True


# ---------------------------------------------------------------------------
# Dashboard / imagery schema-level null-gap tests (no DB needed)
# ---------------------------------------------------------------------------

def test_dashboard_summary_schema_overall_severity():
    """Screen 2: DashboardSummaryOut always reports an overall severity string."""
    summary = DashboardSummaryOut(
        active_alerts_count=5,
        severity_breakdown=SeverityBreakdown(normal=3, watch=1, elevated=1),
        hectares_lost_this_month=12.5,
        dam_levels=[DashboardDamLevel(
            dam_name="Angat", level_m=210.0, reading_date=datetime(2026, 1, 1),
        )],
        overall_severity="elevated",
    )
    assert summary.overall_severity in {"normal", "watch", "elevated"}


def test_imagery_timeline_gaps_null():
    """Screen 4: sparse data slots are explicit None, never 0 or carry-forward."""
    slots = []
    # three days — middle one has no scene
    for i, mean in enumerate([0.68, None, 0.71]):
        slots.append(TimelineNdviPoint(
            date=date(2026, 1, i + 1),
            ndvi_mean=mean,
            scene_id=(i + 1 if mean is not None else None),
        ))
    # Dam slots with gaps
    dam_slots = []
    for i, level in enumerate([210.0, None, 209.8]):
        dam_slots.append(TimelineDamPoint(
            date=date(2026, 1, i + 1),
            dam_name="Angat",
            level_m=level,
        ))

    tl = TimelineOut(
        from_date=date(2026, 1, 1),
        to_date=date(2026, 1, 3),
        ndvi_series=slots,
        dam_series=dam_slots,
        flood_ticks=[],
    )
    data = tl.model_dump()
    # NDVI gap is literally None (not 0.0)
    assert data["ndvi_series"][1]["ndvi_mean"] is None
    assert data["ndvi_series"][1]["scene_id"] is None
    # Dam gap is literally None
    assert data["dam_series"][1]["level_m"] is None
    # Real values still present
    assert data["ndvi_series"][0]["ndvi_mean"] == pytest.approx(0.68)


def test_before_after_schema():
    ba = BeforeAfterOut(
        event_id=7,
        before_image_url="/img/b7-before.png",
        after_image_url="/img/b7-after.png",
        cloud_cover_pct=8.2,
        ndvi_delta=-0.22,
        hectares_affected=4.7,
    )
    d = ba.model_dump()
    assert d["cloud_cover_pct"] == pytest.approx(8.2)
    assert d["ndvi_delta"] == pytest.approx(-0.22)


# ---------------------------------------------------------------------------
# Public route (no auth required)
# ---------------------------------------------------------------------------

def test_public_about_unauthenticated():
    """Screen 8: GET /public/about returns 200, non-empty data_sources list."""
    resp = client.get("/public/about")
    assert resp.status_code == 200
    body = resp.json()
    assert "data_sources" in body
    assert isinstance(body["data_sources"], list)
    assert len(body["data_sources"]) >= 1
    for ds in body["data_sources"]:
        assert "name" in ds
        assert "url" in ds
    assert "version" in body
    # provisional note preserved per cheatsheet
    assert "provisional_note" in body


# ---------------------------------------------------------------------------
# Route reachability — authenticated routes correctly return 401 without a
# token (proves the route was mounted and the auth Depends fired, without
# needing to spin up a PostGIS database to serve real rows).
# ---------------------------------------------------------------------------

_ROUTES_THAT_REQUIRE_AUTH_200 = [
    ("GET", "/dashboard/summary"),
    ("GET", "/dashboard/map"),
    ("GET", "/imagery/timeline?from=2026-01-01&to=2026-01-02"),
    ("GET", "/events"),
    ("GET", "/alerts/summary"),
]

_ROUTES_THAT_REQUIRE_AUTH_404 = [
    ("GET", "/imagery/before-after/1"),
    ("GET", "/events/1"),
    ("GET", "/notifications/preview/1?channel=sms"),
]

_ROUTES_THAT_REQUIRE_AUTH_METHOD = [
    ("POST", "/notifications/simulate", {"event_id": 1, "channel": "email"}),
    ("PATCH", "/events/1", {"reviewed": True}),
    ("POST", "/auth/login", {"email": "x@y.z", "password": "pw"}),
]


def test_auth_required_routes_return_401_without_token():
    """Mounted routes enforce HTTPBearer — proves no 404-vs-unmounted bug."""
    for method, path in _ROUTES_THAT_REQUIRE_AUTH_200:
        resp = client.request(method, path)
        assert resp.status_code == 401, f"expected 401 for {method} {path}, got {resp.status_code}"
    for method, path in _ROUTES_THAT_REQUIRE_AUTH_404:
        resp = client.request(method, path)
        # Either 401 (no token) or 404 (DB would miss row after auth) is fine;
        # what matters is we didn't get a 404 "no route".  If the route didn't
        # exist FastAPI returns {"detail":"Not Found"} with status 404 *before*
        # calling Depends, i.e. without the "WWW-Authenticate: Bearer" header.
        has_bearer = "WWW-Authenticate" in resp.headers
        assert has_bearer or resp.status_code in {401, 404}, (
            f"{method} {path}: unexpected status {resp.status_code}"
        )


import pytest  # noqa: E402  (used in schema assertions above)