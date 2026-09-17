# TANAW — Frontend Developer Integration Guide

> **Quick Reference for Frontend Engineers:** This document details how to connect the Angular frontend to the TANAW FastAPI backend, explaining every endpoint, expected data formats, role-scoping behaviors, and common domain traps to avoid.

---

## 1. Quickstart: Running the Backend Locally

### Prerequisites
- Python virtual environment in repository root (`.venv`)
- Backend directory: `backend/`

### Launch Steps
```powershell
# 1. Seed realistic demo data (idempotent, takes ~5 seconds)
& .\.venv\Scripts\python.exe backend/seed_demo_data.py

# 2. Start the API server with auto-reload
& .\.venv\Scripts\python.exe -m uvicorn app.main:app --app-dir backend --reload --port 8000
```

- **Base URL**: `http://127.0.0.1:8000`
- **Interactive Swagger Docs**: `http://127.0.0.1:8000/docs`
- **Health Check**: `GET http://127.0.0.1:8000/health` $\to$ `{"status": "ok"}`
- **CORS Support**: Already enabled for `http://localhost:4200` and `http://127.0.0.1:4200`.

---

## 2. Authentication & Role-Based Scoping

Every protected endpoint requires an HTTP header:
```http
Authorization: Bearer <access_token>
```

### Pre-Configured Demo Accounts
All accounts share the password: **`tanaw-local-demo`**

| Email | Role (`role`) | Scope (`municipality`) | UI Permissions & Behavior |
| :--- | :--- | :--- | :--- |
| `pdrrmo@tanaw.gov.ph` | `pdrrmo` | `null` (Province-wide) | Full view of all Bulacan municipalities, all dam cards, all alerts. |
| `drrmo.norzagaray@tanaw.gov.ph` | `municipal_drrmo` | `norzagaray` | **Auto-filtered**: Dashboard, map, and alerts list only show Norzagaray events. |
| `drrmo.drt@tanaw.gov.ph` | `municipal_drrmo` | `drt` | **Auto-filtered**: Scoped strictly to Doña Remedios Trinidad events. |
| `drrmo.sjdm@tanaw.gov.ph` | `municipal_drrmo` | `san_jose_del_monte` | **Auto-filtered**: Scoped strictly to San Jose del Monte events. |
| `denr@tanaw.gov.ph` | `denr` | `null` (Watershed-wide) | Full view of all protected watershed forest zones across municipalities. |
| `demo@tanaw.example.com` | `pdrrmo` | `null` (Province-wide) | Legacy demo account with full administrative privileges. |

### Login Contract
`POST /auth/login`
```json
// Request
{
  "email": "drrmo.norzagaray@tanaw.gov.ph",
  "password": "tanaw-local-demo"
}

// Response (200 OK)
{
  "access_token": "eyJhbGciOiJIUzI1NiIsIn...",
  "role": "municipal_drrmo",
  "municipality": "norzagaray"
}
```

> [!IMPORTANT]
> **Server-Side Scoping Rule**: When logged in as `municipal_drrmo`, the backend **automatically** filters events and alerts to the user's municipality extracted from their JWT token. The frontend does not need to append `?municipality=` query parameters for MDRRMO users.

---

## 3. Screen-by-Screen API Blueprint

---

### Screen 1: Login & Landing (`/login`)
- **API Call**: `POST /auth/login`
- **Error Handling**: On invalid credentials, the backend returns `401 Unauthorized` with `{"detail": "Invalid email or password"}`.
- **Client Storage**: Save `access_token`, `role`, and `municipality` in `localStorage`.

---

### Screen 2: Main Dashboard (`/dashboard`)
The dashboard requires three core data blocks:

#### 1. Summary Cards & Risk Level
- **API Call**: `GET /dashboard/summary` (or `GET /alerts/summary`)
- **Sample Response**:
```json
{
  "active_alerts_count": 100,
  "severity_breakdown": {
    "normal": 0,
    "watch": 0,
    "elevated": 100
  },
  "hectares_lost_this_month": 184.5,
  "overall_severity": "elevated",
  "dam_levels": [
    {
      "dam_name": "Angat",
      "level_m": 205.99,
      "reading_date": "2026-09-17T06:00:00"
    },
    {
      "dam_name": "Ipo",
      "level_m": 100.55,
      "reading_date": "2026-09-17T06:00:00"
    },
    {
      "dam_name": "Bustos",
      "level_m": 17.30,
      "reading_date": "2026-09-17T06:00:00"
    }
  ]
}
```

#### 2. Dam Water Level Reference Thresholds
Use these official PAGASA/NWRB reference numbers for the reservoir progress bars:

| Dam | Normal Spill Level | Minimum Operating Level | Critical Low Level | UI Caution State |
| :--- | :--- | :--- | :--- | :--- |
| **Angat Dam** | **212.0 m** | **180.0 m** | **160.0 m** | Below 210.0 m $\to$ Yellow; Below 180.0 m $\to$ Red |
| **Ipo Dam** | **101.0 m** | **98.0 m** | **95.0 m** | Above 100.5 m $\to$ Spill warning |
| **Bustos Dam** | **17.5 m** | **15.0 m** | **14.0 m** | Above 17.3 m $\to$ Gate opening alert |

#### 3. Map Hotspot Pins
- **API Call**: `GET /dashboard/map`
- **Sample Response**:
```json
[
  {
    "event_id": 1,
    "latitude": 14.922,
    "longitude": 121.052,
    "severity": "elevated",
    "hectares_lost": 2.45,
    "detector_layer": "both",
    "confidence_score": 0.945
  }
]
```

---

### Screen 3: Before / After Slider (`/imagery/before-after/:eventId`)
- **API Call**: `GET /imagery/before-after/{event_id}`
- **Sample Response**:
```json
{
  "event_id": 1,
  "before_image_url": "http://127.0.0.1:8000/scenes/1/image?type=true-color",
  "after_image_url": "http://127.0.0.1:8000/scenes/2/image?type=true-color",
  "change_map_url": "http://127.0.0.1:8000/scenes/2/image?type=change-map",
  "cloud_cover_pct": 2.4,
  "ndvi_delta": -0.524,
  "hectares_lost": 0.99
}
```

---

### Screen 4: Timeline Scrubber (`/imagery/timeline`)
- **API Call**: `GET /imagery/timeline?from=2026-08-01&to=2026-09-17`
- **Sample Response**:
```json
{
  "from_date": "2026-08-01",
  "to_date": "2026-09-17",
  "ndvi_series": [
    { "date": "2026-09-10", "ndvi_mean": 0.742, "scene_id": 1 },
    { "date": "2026-09-11", "ndvi_mean": null, "scene_id": null }
  ],
  "dam_series": [
    { "date": "2026-09-10", "dam_name": "Angat", "level_m": 207.12 }
  ],
  "flood_ticks": [
    { "date": "2026-09-12", "municipality": "norzagaray", "barangay": "Bigte", "flood_depth_ft": 2.5 }
  ]
}
```

> [!WARNING]
> **Timeline Gap Rule**: When a satellite scene is missing on a specific date (e.g. cloud obscuration or satellite orbit revisit gap), `ndvi_mean` is `null`. **Never render `0` or fake a flat line across data gaps.** Chart libraries (Chart.js / ngx-charts / ECharts) should be configured with `spanGaps: false`.

---

### Screen 5: Alert Detail (`/alerts/:id`)
- **API Call**: `GET /events/{id}`
- **Sample Response**:
```json
{
  "id": 1,
  "scene_id": 1,
  "hectares_lost": 0.99,
  "ndvi_delta": -0.524,
  "detector_layer": "both",
  "confidence_score": 1.0,
  "status": "new",
  "reviewed": false,
  "dam_correlations": [
    {
      "dam_reading_id": 2,
      "dam_name": "Angat",
      "level_m": 211.3,
      "reading_date": "2025-12-29T10:00:00",
      "source_url": "https://nwrb.gov.ph/angat-2025-12-29",
      "label": "co-occurrence"
    }
  ],
  "flood_correlations": [
    {
      "flood_report_id": 1,
      "municipality": "norzagaray",
      "barangay": "San Lorenzo",
      "report_date": "2025-12-28T10:00:00",
      "source_url": "https://ndrrmc.gov.ph/sitrep-norzagaray-2025-12",
      "label": "co-occurrence"
    }
  ]
}
```

> [!CAUTION]
> **Language Compliance Rule**: In the cross-reference panel, always display the text **"Co-occurrence"** or **"Correlated In-Window"**. Never display "Caused by" or "Deforestation triggered flood". The correlation is a temporal co-occurrence within a 14-day window.

#### Updating Alert Status (Reviewer Action)
- **API Call**: `PATCH /events/{id}`
- **Request Body**:
```json
{
  "status": "confirmed", // or "under_review", "dismissed", "false_positive"
  "reviewed": true
}
```

---

### Screen 6: Alerts List Table (`/alerts`)
- **API Call**: `GET /events?status=new&detector_layer=both`
- **Filter Query Parameters**:
  - `status`: `new` | `under_review` | `confirmed` | `dismissed` | `false_positive`
  - `detector_layer`: `both` | `rule_based` | `random_forest`
  - `municipality`: `norzagaray` | `drt` | `san_jose_del_monte` (only allowed for PDRRMO/DENR; ignored for MDRRMO)

#### Understanding the Output Values
- **`detector_layer`**:
  - `"both"`: **Dual-Layer Confirmed**. The rule-based threshold detector flagged canopy loss, AND the bi-temporal Random Forest model verified it with probability $\ge 0.840$. Highlight this with a badge!
  - `"rule_based"`: Candidate flagged by rule thresholds, pending or unverified by ML.
- **`confidence_score`**: Value between `0.00` and `1.00`. Formatted as percentage (`confidence_score * 100`) or badge.
- **`ndvi_delta`**: Negative value (e.g. `-0.524`). Indicates drop in Normalized Difference Vegetation Index. Larger negative values mean severe canopy clearing.
- **`hectares_lost`**: Physical area estimate in hectares (1 hectare = $10,000 \text{ m}^2$).

---

### Screen 7: Notification Preview & Simulation (`/notifications`)
- **Preview Template**: `GET /notifications/preview/{event_id}?channel=sms` (or `channel=email`)
- **Simulate Send**: `POST /notifications/simulate`
```json
// Request
{
  "event_id": 1,
  "channel": "sms" // or "email"
}

// Response (200 OK)
{
  "status": "simulated",
  "recipient_count": 4,
  "channel": "sms",
  "disclaimer": "SIMULATION ONLY: No actual SMS was dispatched."
}
```

> [!NOTE]
> All notification screens must prominently display the badge: **`[SIMULATION ONLY]`**. Real telecom carrier dispatch is disabled per the research paper's scope.

---

### Screen 8: About & Data Sources (`/public/about`)
- **API Call**: `GET /public/about` (Public, no JWT header needed)
- Returns markdown and citation metadata for Copernicus Sentinel-2, PAGASA Hydrology, and NDRRMC.

---

## 4. Map & GIS Geometry Integration

### Angat Watershed Boundary
- **API Call**: `GET /watershed/boundary`
- **Response Shape**:
```json
{
  "id": 1,
  "proclamation_ref": "Proclamation No. 391, s. 1968 (amended by Proc. No. 712, s. 1991)",
  "municipality": ["norzagaray", "drt", "san_jose_del_monte"],
  "geometry": {
    "type": "Polygon",
    "coordinates": [
      [
        [121.02, 14.88],
        [121.05, 14.85],
        [121.12, 14.82],
        ...
        [121.02, 14.88]
      ]
    ]
  }
}
```

### Rendering with Leaflet
```typescript
// Add official watershed polygon overlay
this.http.get<WatershedBoundaryOut>('http://127.0.0.1:8000/watershed/boundary')
  .subscribe(data => {
    L.geoJSON(data.geometry as any, {
      style: {
        color: '#10b981', // Emerald boundary line
        weight: 2,
        fillColor: '#059669',
        fillOpacity: 0.1,
        dashArray: '4, 4'
      }
    }).addTo(this.map);
  });
```

> [!TIP]
> **GeoJSON Coordinate Order**: The coordinates are standard GeoJSON order: `[longitude, latitude]`. Leaflet `L.geoJSON()` handles this automatically, but if manually instantiating `L.latLng()`, remember to invert: `[coord[1], coord[0]]`.

---

## 5. Summary Checklist Before Defense Testing

- [ ] Backend is running on port `8000` via `python -m uvicorn app.main:app --app-dir backend --reload`.
- [ ] Seed script ran successfully via `python backend/seed_demo_data.py`.
- [ ] Angular frontend connects to `http://127.0.0.1:8000`.
- [ ] HTTP interceptor attaches `Authorization: Bearer <token>`.
- [ ] Tested login with `pdrrmo@tanaw.gov.ph` (unfiltered) and `drrmo.norzagaray@tanaw.gov.ph` (scoped).
- [ ] Verified `detector_layer` chips render as `both` (dual-confirmed) or `rule_based`.
- [ ] Dam progress bars reflect current water levels against the 212m / 101m / 17.5m marks.
- [ ] Event detail panel displays "Co-occurrence" for correlated dam/flood records.
