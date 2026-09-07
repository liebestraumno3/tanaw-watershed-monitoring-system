# TANAW — BACKEND & ML CHEATSHEET

*The backend counterpart to the UI/UX & Frontend Cheatsheet. Same idea: one reference to keep open while building `backend/` and `ml/`, so every route, table, and correlation rule matches what the frontend already expects.*

## 0. How to Use This

Section 1 is the stack and folder layout — mirrors `main.py` and `app/` as already scaffolded in the repo. Section 2 is the data model. Section 3 is the REST API contract, one block per frontend screen, so a backend dev can build an endpoint by reading the matching cheatsheet screen. Section 4 is the correlation/ML contract. Section 5 is definition of done. This supersedes nothing in the Full Paper Draft (Ch. 3) — it just makes it buildable.

## 1. Stack & Folder Layout

| Layer | Tool |
|---|---|
| API | Python + FastAPI |
| ORM | SQLAlchemy + GeoAlchemy2 |
| DB | PostgreSQL + PostGIS |
| Auth | JWT via FastAPI (`python-jose`), roles below |
| ML pipeline | GEE Python API, GeoPandas, Rasterio, scikit-learn |
| Migrations | Alembic |

```
backend/app/
├── main.py                 # FastAPI app, router registration
├── api/routers/             # one file per resource: auth, dashboard, alerts, imagery, notifications, public
├── models/                  # SQLAlchemy tables (models.py)
├── schemas/                 # Pydantic request/response schemas
├── services/                 # correlation.py, auth.py, scoping.py
├── core/                     # config, security (JWT), settings
└── db/                       # Base, session, engine

ml/
├── ingestion/                # pull Sentinel-2/Landsat via GEE
├── ndvi/                     # NDVI computation
└── detectors/
    ├── rule_based.py
    └── random_forest/
```

Rule: routers stay thin (validate → call service → return schema). All correlation and scoping logic lives in `services/`, never inline in a router — that's what `services/correlation.py` and `services/scoping.py` are for.

## 2. Data Model Quick Reference

Tables already scaffolded in `app/models/models.py`:

| Table | Key Fields | Maps To |
|---|---|---|
| `users` | email, hashed_password, role, municipality | Screen 1 auth, role scoping |
| `events` | geom, hectares, ndvi_delta, confidence_score, detector_layer, severity, reviewed | Screens 2, 5, 6 |
| `dam_readings` | dam_name, level_m, reading_time, source_url | Screen 2 dam cards, Screen 4 chart |
| `flood_reports` | municipality, reported_at, source_url | Screen 4 flood ticks |
| `dam_correlations` / `flood_correlations` | event_id → dam/flood row | Screen 5 cross-reference panel |
| `notification_logs` | event_id, channel, simulated=True | Screen 7 |

`role` enum: `pdrrmo` / `municipal_drrmo` / `denr` — matches Cheatsheet §2.2 exactly, DENR provisionally unfiltered like PDRRMO until the DENR interview lands (Full Paper §3.1 note). `severity` enum (`normal`/`watch`/`elevated`) drives the contour-ring badge — keep ring-count logic server-side too, don't leave it purely visual, so API consumers other than the dashboard get consistent severity.

## 3. REST API Contract — Per Screen

**Screen 1 — Login**
- `POST /auth/login` → `{access_token, role, municipality}`
- Errors: 401 invalid credentials (plain-language message, per Cheatsheet States)

**Screen 2 — Main Dashboard**
- `GET /dashboard/summary?municipality=` → active_alerts count, hectares_lost_this_month, dam_levels[], overall_severity
- `GET /dashboard/map` → hotspot pins (event geoms + severity, scoped by role)
- Scoping: `municipal_drrmo` auto-filters to `user.municipality`; `pdrrmo`/`denr` see all

**Screen 3 — Before/After Slider**
- `GET /imagery/before-after/{event_id}` → two image URLs, cloud_cover %, ndvi_delta, hectares

**Screen 4 — Timeline Scrubber**
- `GET /imagery/timeline?municipality=&from=&to=` → paired NDVI + dam-level series, flood tick markers
- Must explicitly flag sparse-data gaps (`null` not `0`) — never render a misleading flat line (Cheatsheet Screen 4 States)

**Screen 5 — Alert Detail**
- `GET /events/{id}` → full event + dam_correlations + flood_correlations (label field must literally say "co-occurrence")
- `PATCH /events/{id}` → `{reviewed: true}`
- `POST /notifications/simulate` → `{event_id, channel}` → writes `notification_logs`, never sends live

**Screen 6 — Alerts List**
- `GET /events?municipality=&status=&detector_layer=&sort=` → paginated, scoped by role

**Screen 7 — Notification Preview**
- `POST /alerts/{id}/notify-test` — body: `{"channel": "email"}` only → pre-filled bubble/email content

**Screen 8 — About / Data Sources**
- `GET /public/about` → static content, no auth required

## 4. Correlation & ML Contract

`services/correlation.py` is what Stage 4 in Full Paper §2 (Chapter 2 pipeline table) actually means in code: given a new `Event`, find dam readings within N days showing a level drop, and flood reports in the same municipality within a window, and write `dam_correlations` / `flood_correlations` rows. Detection layer (`ml/detectors/`) only writes `Event` rows with `detector_layer` set — it never talks to the correlation service directly; that's a backend job triggered after ingestion.

Confidence and detector_layer are **never optional fields** — Cheatsheet §5 Definition of Done says confidence must always be visible, so the API must never return an event without them, even for low-confidence ones (flag `low_confidence` instead of omitting the score).

## 5. Definition of Done, Per Endpoint

| Check | Passes When... |
|---|---|
| Matches a screen | Every field a screen's Layout Region needs (per UI/UX Cheatsheet §3) is in the response schema |
| Role-scoped | municipal_drrmo requests are filtered server-side, not trusted from a frontend query param alone |
| Confidence always present | No event response omits `confidence_score` or `detector_layer` |
| Traceable | Any dam/flood figure includes its `source_url` |
| Simulation labeled | Notification endpoints return/store `simulated: true`, never imply live send |
