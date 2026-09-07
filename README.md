# TANAW

**Timely Alert on NDVI-based Analysis of Watershed-degradation**
*A satellite-based early-warning system for deforestation and flood risk in the Angat Watershed, Bulacan.*

[![Backend CI](https://github.com/<your-username>/tanaw-watershed-monitoring/actions/workflows/backend-ci.yml/badge.svg)](https://github.com/<your-username>/tanaw-watershed-monitoring/actions/workflows/backend-ci.yml)
[![Frontend CI](https://github.com/<your-username>/tanaw-watershed-monitoring/actions/workflows/frontend-ci.yml/badge.svg)](https://github.com/<your-username>/tanaw-watershed-monitoring/actions/workflows/frontend-ci.yml)

## The Problem

The Angat Watershed Forest Reserve feeds Angat Dam — the primary water source for Metro Manila and a major irrigation source for Central Luzon. When its forest cover degrades (illegal logging, unregulated clearing), the watershed's ability to buffer heavy rainfall drops, raising flood risk for Norzagaray, Doña Remedios Trinidad, and San Jose del Monte. No system currently monitors this reserve specifically — global tools like Global Forest Watch are too broad, and vegetation loss isn't cross-referenced against dam-level or flood-incident data at all.

## What TANAW Does

A five-stage pipeline, satellite scene → dashboard alert:

1. **Ingest** — pulls Sentinel-2 (primary) / Landsat (fallback) imagery via Google Earth Engine, cloud-masks it, computes NDVI
2. **Detect** — a two-layer pipeline: a rule-based threshold detector + a Random Forest classifier trained to tell sharp clearing events apart from normal seasonal vegetation change
3. **Correlate** — cross-references flagged events against PDRRMO-reported dam levels and flood incident reports (co-occurrence, not claimed causation)
4. **Deliver** — role-scoped web dashboard (PDRRMO province-wide, municipal DRRMO scoped to their own area, DENR) plus a public read-only transparency page, with a simulated email alert flow (SMS planned as future work, per Ch. 5 — not built due to gateway cost)

Validated against Global Forest Watch's published forest-loss data as a precision/recall benchmark.

## Tech Stack

| Layer | Tech |
|---|---|
| Frontend | Angular 18+, Angular Material, ngx-charts, Leaflet.js |
| Backend | Python, FastAPI, JWT auth |
| ML / Geospatial | Google Earth Engine, GeoPandas, Rasterio, scikit-learn (Random Forest) |
| Database | PostgreSQL + PostGIS |
| CI/CD | GitHub Actions, branch-protected `main`, required PR review |

## Status

Active development — Software Engineering thesis project, Dr. Yanga's Colleges Inc. Detection pipeline architecture and access-tier design are finalized; stakeholder interview data and cost-benefit analysis are in progress.

## Structure

```
tanaw/
├── frontend/   Angular 18+ dashboard (see docs/UIUX_CHEATSHEET.md)
├── backend/    FastAPI REST API, auth, correlation logic
├── ml/         GEE ingestion, NDVI computation, detection pipeline
└── docs/       Cheatsheets + reference docs for each layer
```

Each subfolder deploys independently but shares one REST API contract
(defined in `backend/app/api/routers/`) so frontend and ML never
duplicate business logic. See `docs/BACKEND_CHEATSHEET.md` for the
backend build reference — same format as the frontend cheatsheet.

## Getting started

- Backend: `cd backend && pip install -r requirements.txt && uvicorn app.main:app --reload`
- Frontend: `cd frontend && npm install && ng serve`
- ML: `cd ml && pip install -r requirements.txt`

## Team

Built by **Group 3**, BS Information Technology, Dr. Yanga's Colleges, Inc.

Alejo, Hart Jaztin — *Lead, Fullstack* · Delos Santos, Joevan · Ecal, Richmon ·
Licanda, Celin · Millar, John Yzhekiel · Morelos, Robbie
Adviser: Mary Ann T. Lim
