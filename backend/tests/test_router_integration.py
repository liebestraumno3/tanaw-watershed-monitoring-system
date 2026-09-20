import pytest
from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)


# ---------------------------------------------------------------------------
# Fixtures for Authenticated Tokens
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def pdrrmo_token():
    res = client.post("/auth/login", json={
        "email": "pdrrmo@tanaw.gov.ph",
        "password": "Tanaw@2026!",
    })
    assert res.status_code == 200, f"Login failed: {res.text}"
    return res.json()["access_token"]


@pytest.fixture(scope="module")
def norzagaray_token():
    res = client.post("/auth/login", json={
        "email": "drrmo.norzagaray@tanaw.gov.ph",
        "password": "Tanaw@2026!",
    })
    assert res.status_code == 200, f"Login failed: {res.text}"
    return res.json()["access_token"]


@pytest.fixture(scope="module")
def denr_token():
    res = client.post("/auth/login", json={
        "email": "denr@tanaw.gov.ph",
        "password": "Tanaw@2026!",
    })
    assert res.status_code == 200, f"Login failed: {res.text}"
    return res.json()["access_token"]


# ---------------------------------------------------------------------------
# 1. Authentication & Security Contract Tests
# ---------------------------------------------------------------------------

def test_auth_login_success_pdrrmo(pdrrmo_token):
    assert pdrrmo_token is not None
    assert len(pdrrmo_token) > 20


def test_auth_login_role_mapping():
    # PDRRMO -> pdrrmo
    r1 = client.post("/auth/login", json={"email": "pdrrmo@tanaw.gov.ph", "password": "Tanaw@2026!"})
    assert r1.status_code == 200
    assert r1.json()["role"] == "pdrrmo"
    assert r1.json()["municipality"] is None

    # MDRRMO -> municipal_drrmo scoped
    r2 = client.post("/auth/login", json={"email": "drrmo.norzagaray@tanaw.gov.ph", "password": "Tanaw@2026!"})
    assert r2.status_code == 200
    assert r2.json()["role"] == "municipal_drrmo"
    assert r2.json()["municipality"] == "norzagaray"

    # DENR -> denr
    r3 = client.post("/auth/login", json={"email": "denr@tanaw.gov.ph", "password": "Tanaw@2026!"})
    assert r3.status_code == 200
    assert r3.json()["role"] == "denr"


def test_auth_login_invalid_password():
    res = client.post("/auth/login", json={"email": "pdrrmo@tanaw.gov.ph", "password": "WrongPassword123!"})
    assert res.status_code == 401
    assert "detail" in res.json()


def test_unauthenticated_request_rejected():
    res = client.get("/watershed/boundary")
    assert res.status_code == 401


# ---------------------------------------------------------------------------
# 2. Watershed Boundary Schema & Contract Tests
# ---------------------------------------------------------------------------

def test_watershed_boundary_contract(pdrrmo_token):
    res = client.get("/watershed/boundary", headers={"Authorization": f"Bearer {pdrrmo_token}"})
    assert res.status_code == 200
    data = res.json()
    
    # Contract validation
    assert "id" in data
    assert "geometry" in data
    assert "proclamation_ref" in data
    assert "municipality" in data

    # GeoJSON geometry validation
    geom = data["geometry"]
    assert geom["type"] in ("Polygon", "MultiPolygon")
    coords = geom["coordinates"]
    assert len(coords) > 0
    # Check that coordinates are longitude, latitude pairs in Bulacan bounds
    first_pt = coords[0][0]
    lon, lat = first_pt[0], first_pt[1]
    assert 120.0 < lon < 122.0, f"Longitude {lon} out of range"
    assert 14.0 < lat < 16.0, f"Latitude {lat} out of range"

    # Municipalities array
    assert isinstance(data["municipality"], list)
    assert "norzagaray" in data["municipality"]


# ---------------------------------------------------------------------------
# 3. Events Contract, Schema, & Role-Scoping Tests
# ---------------------------------------------------------------------------

def test_events_list_contract_pdrrmo(pdrrmo_token):
    res = client.get("/events", headers={"Authorization": f"Bearer {pdrrmo_token}"})
    assert res.status_code == 200
    events = res.json()
    assert isinstance(events, list)
    assert len(events) > 0

    ev = events[0]
    assert "id" in ev
    assert "hectares_lost" in ev
    assert "ndvi_delta" in ev
    assert "detector_layer" in ev
    assert "confidence_score" in ev
    assert "status" in ev
    assert "geometry" in ev
    if ev["geometry"]:
        assert ev["geometry"]["type"] in ("Polygon", "MultiPolygon")


def test_events_filter_detector_layer(pdrrmo_token):
    res = client.get("/events?detector_layer=both", headers={"Authorization": f"Bearer {pdrrmo_token}"})
    assert res.status_code == 200
    events = res.json()
    for ev in events:
        assert ev["detector_layer"] == "both"
        assert ev["confidence_score"] >= 0.840


def test_events_role_scoping_norzagaray(pdrrmo_token, norzagaray_token):
    # PDRRMO sees all events
    res_all = client.get("/events", headers={"Authorization": f"Bearer {pdrrmo_token}"})
    assert res_all.status_code == 200
    all_count = len(res_all.json())

    # Norzagaray DRRMO is automatically scoped
    res_nor = client.get("/events", headers={"Authorization": f"Bearer {norzagaray_token}"})
    assert res_nor.status_code == 200
    nor_events = res_nor.json()
    assert len(nor_events) <= all_count


def test_event_detail_and_status_patch(pdrrmo_token):
    # Fetch an unreviewed event with status=new
    res = client.get("/events?status=new", headers={"Authorization": f"Bearer {pdrrmo_token}"})
    assert res.status_code == 200
    events = res.json()
    assert len(events) > 0
    event_id = events[0]["id"]

    # Detail
    res_det = client.get(f"/events/{event_id}", headers={"Authorization": f"Bearer {pdrrmo_token}"})
    assert res_det.status_code == 200
    det = res_det.json()
    assert det["id"] == event_id
    assert "alerts" in det
    assert "dam_correlations" in det
    assert "flood_correlations" in det

    # Update status from NEW -> UNDER_REVIEW -> CONFIRMED (FSM transition)
    res_review = client.patch(
        f"/events/{event_id}",
        headers={"Authorization": f"Bearer {pdrrmo_token}"},
        json={"status": "under_review", "reviewed": True}
    )
    assert res_review.status_code == 200
    assert res_review.json()["status"] == "under_review"
    assert res_review.json()["reviewed"] is True

    res_confirm = client.patch(
        f"/events/{event_id}",
        headers={"Authorization": f"Bearer {pdrrmo_token}"},
        json={"status": "confirmed", "reviewed": True}
    )
    assert res_confirm.status_code == 200
    assert res_confirm.json()["status"] == "confirmed"


# ---------------------------------------------------------------------------
# 4. Dam Levels Contract Tests
# ---------------------------------------------------------------------------

def test_dam_levels_list(pdrrmo_token):
    res = client.get("/dam-levels", headers={"Authorization": f"Bearer {pdrrmo_token}"})
    assert res.status_code == 200
    data = res.json()
    assert isinstance(data, list)
    dam_names = [d["dam_name"] for d in data]
    assert "Angat" in dam_names


def test_dam_levels_history_filter(pdrrmo_token):
    res = client.get("/dam-levels?dam=Angat", headers={"Authorization": f"Bearer {pdrrmo_token}"})
    assert res.status_code == 200
    history = res.json()
    assert isinstance(history, list)
    assert len(history) >= 30
    first = history[0]
    assert "dam_name" in first
    assert "level_m" in first
    assert "reading_date" in first
    assert first["level_m"] > 150.0  # Angat normal baseline is ~210m


# ---------------------------------------------------------------------------
# 5. Flood Reports Contract Tests
# ---------------------------------------------------------------------------

def test_flood_reports(pdrrmo_token):
    res = client.get("/flood-reports", headers={"Authorization": f"Bearer {pdrrmo_token}"})
    assert res.status_code == 200
    reports = res.json()
    assert isinstance(reports, list)
    assert len(reports) > 0
    first = reports[0]
    assert "barangay" in first
    assert "municipality" in first
    assert "report_date" in first


# ---------------------------------------------------------------------------
# 6. Alerts Summary Contract Tests
# ---------------------------------------------------------------------------

def test_alerts_summary(pdrrmo_token):
    res = client.get("/alerts/summary", headers={"Authorization": f"Bearer {pdrrmo_token}"})
    assert res.status_code == 200
    summary = res.json()
    assert "active_alerts_count" in summary
    assert "severity_breakdown" in summary
    assert "dam_levels" in summary


# ---------------------------------------------------------------------------
# 7. Notifications Simulation Contract Tests
# ---------------------------------------------------------------------------

def test_notifications_simulate(pdrrmo_token):
    res_ev = client.get("/events", headers={"Authorization": f"Bearer {pdrrmo_token}"})
    event_id = res_ev.json()[0]["id"]

    res_sim = client.post(
        "/notifications/simulate",
        headers={"Authorization": f"Bearer {pdrrmo_token}"},
        json={"event_id": event_id, "channel": "sms"}
    )
    assert res_sim.status_code == 200
    data = res_sim.json()
    assert data["simulated"] is True
    assert data["channel"] == "sms"


# ---------------------------------------------------------------------------
# 8. System & Public Health Probes
# ---------------------------------------------------------------------------

def test_health_and_ready():
    r1 = client.get("/health")
    assert r1.status_code == 200
    assert r1.json() == {"status": "ok"}

    r2 = client.get("/ready")
    assert r2.status_code == 200

    r3 = client.get("/public/about")
    assert r3.status_code == 200
