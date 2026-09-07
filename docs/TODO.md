# TANAW — Team TODO (by person)

*Source of truth: `TANAW_Complete_Documentation.docx`. Roles below are from that doc's team table. Update the checkboxes as you go — don't delete lines, so progress stays visible for defense prep.*

**Priority:** 🔴 Critical (blocks others / needed for demo) · 🟡 Medium (needed for full defense) · 🟢 Low (polish)

---

## Hart Jaztin Alejo — Backend, AI/ML, DevOps (Lead)

**Status as of tonight:** repo live, CI/CD configured, Postgres+PostGIS running locally, all 7 tables migrated (`watershed_boundary`, `ndvi_scenes`, `degradation_events`, `dam_levels`, `flood_reports`, `alerts`, `users`), `POST /auth/login` working end-to-end with real JWT.

- [x] 🔴 Repo, CI/CD, branch protection setup
- [x] 🔴 Database schema migrated, matches Complete Doc §2.2
- [x] 🔴 `POST /auth/login`
- [x] 🔴 JWT auth guard (`app/core/security.py` → `get_current_user()` dependency) — every other router needs this
- [x] 🔴 `GET /watershed/boundary` (`watershed.py`)
- [x] 🔴 `GET /alerts/summary` (`alerts.py`) — backs Screen 2's cards
- [x] 🔴 `services/correlation.py` — dam/flood cross-reference logic (§2.2, §4)
- [x] 🟡 `POST /alerts/{id}/notify-test` — simulated only, per §2.3
- [ ] 🔴 DevOps: turn on branch protection on GitHub (Settings → Branches, manual click)
- [ ] 🔴 DevOps: add all 5 teammates as GitHub collaborators
- [ ] 🟡 Own `ml/pipeline.py` orchestration once Joevan's individual ML pieces exist
- [ ] 🟡 Scheduling setup — GitHub Actions scheduled workflow or APScheduler (§2.5)
- [x] 🟢 Seed script with realistic demo data before defense day

---

## Delos Santos, Joevan — Backend, AI/ML

*Best pairing: since Hart's building the API skeleton tonight, Joevan should start on the ML pipeline in parallel — they don't block each other until `pipeline.py` needs to write into `degradation_events`.*

- [ ] 🔴 `ml/ingestion/gee_auth.py` — GEE service account auth (needs a GEE account set up first — flag to Hart if blocked)
- [ ] 🔴 `ml/ingestion/fetch_scenes.py` — Sentinel-2 primary / Landsat fallback pull + cloud masking
- [ ] 🔴 `ml/ndvi/compute_ndvi.py` — per-pixel NDVI, writes to `ndvi_scenes`
- [ ] 🔴 `ml/detectors/rule_based.py` — Layer 1 threshold detector (must work standalone — this is the Month-1 demoable baseline per base Spec §9.1)
- [ ] 🟡 `ml/detectors/random_forest/features.py` — magnitude, rate, patch compactness/size/shape
- [ ] 🟡 `ml/detectors/random_forest/train.py` — needs dam/flood ground-truth labels first
- [ ] 🟡 `ml/detectors/random_forest/evaluate.py` — benchmark vs Global Forest Watch, target ≥80% precision
- [x] 🔴 `GET /events` + `GET /events/{id}` (`events.py`) — once Hart's auth guard exists
- [x] 🟡 `PATCH /events/{id}` — status transitions (new → under_review → confirmed/dismissed/false_positive)
- [ ] 🟢 `ml/notebooks/` — exploratory only, never imported by `pipeline.py`

---

## Millar, John Yzhekiel — Frontend, Backend, QA

*The swing role — best used to unblock whichever side is behind, and to own testing since nobody else has QA listed.*

- [x] 🔴 `GET /dam-levels` (`dam_levels.py`)
- [x] 🔴 `GET /flood-reports` (`flood_reports.py`)
- [x] 🔴 `GET /scenes` + `GET /scenes/{id}/image` (`scenes.py`) — returns signed URLs, not raw bytes (§2.3)
- [ ] 🟡 Integration tests — every router against the API contract, pytest + httpx TestClient (§2.6)
- [ ] 🟡 Unit tests — Pydantic schema validation, `correlation.py` logic in isolation
- [ ] 🟢 CI job: `ml-validate.yml` pipeline smoke test (runs `pipeline.py` end-to-end on a known date range)
- [ ] 🔴 Once backend endpoints exist: help wire frontend screens to real APIs (pick up whichever screen is behind schedule)
- [ ] 🟡 QA pass on every screen against "States to Design For" in the Complete Doc §3 before defense (default / loading / error / empty states — not just the happy path)

---

## Ecal, Richmon — Frontend, UI/UX

- [x] 🔴 `ng new` the actual Angular project (currently just an empty scaffold folder — first real frontend commit)
- [x] 🔴 Screen 1 — Login/Landing: form, "Enter Dashboard" button, invalid-credentials state, loading state
- [x] 🔴 Route guard — redirect to Screen 1 if no valid JWT in storage
- [ ] 🟡 Screen 8 — About/Data Sources (public, no login required — link from Screen 1 footer)
- [ ] 🟢 Wordmark + contour-ring mark component, reused across screens
- [ ] 🟢 Mist (light) / Basin Night (dark) theme tokens set up early so every screen after this one just uses them

---

## Licanda, Celin — Frontend, UI/UX

- [ ] 🔴 Screen 2 — Main Dashboard: header bar, satellite map w/ NDVI-tinted hotspot pins, risk badge, 3 summary cards
- [ ] 🔴 Municipality-default logic for DRRMO users — map/cards auto-scope to their municipality (§4.2), PDRRMO/DENR see everything
- [ ] 🟡 Screen 3 — Before/After Slider, consuming `GET /scenes/{id}/image`
- [ ] 🟢 Loading/error/empty states for the map and cards (not just the happy-path design)

---

## Morelos, Robbie — Frontend, UI/UX

- [x] 🔴 Screen 6 — Alerts List, filter bar (municipality/status/date), consuming `GET /events`
- [ ] 🔴 Screen 5 — Alert Detail: event info + dam/flood cross-reference panel (label it "co-occurrence," not causation)
- [ ] 🟡 Screen 4 — Timeline Scrubber, NDVI + dam-level series, flood tick marks — must visually flag data gaps, never fake a flat line
- [x] 🟢 Screen 7 — Notification Preview (email mockup, always labeled "simulation only"; SMS shown as disabled/Coming Soon — future work per thesis Ch. 5)

---

## Shared / whoever's free first

- [ ] 🟡 Everyone: local Postgres + `.env` setup once you're back online (repeat what Hart did tonight — same steps, same `docs/`)
- [ ] 🟡 Everyone: `git checkout develop`, work on feature branches, PR into `develop` — don't push to `main` directly
- [ ] 🟢 Install pre-commit hooks locally (`pip install pre-commit && pre-commit install`)
- [ ] 🟡 Replace every `[SCREENSHOT PLACEHOLDER]` in the Complete Documentation with real Figma/app captures before defense
- [ ] 🟡 DENR stakeholder interview — still marked in-progress in the paper, needed before role-scoping for DENR is finalized

---

## Where things live

| Thing | Location |
|---|---|
| Repo | https://github.com/0phem/tanaw-watershed-monitoring |
| Source-of-truth spec | `docs/04-complete-documentation.docx` (or wherever the team drops it in `docs/`) |
| Backend cheatsheet | `docs/BACKEND_CHEATSHEET.md` *(note: written before the Complete Doc existed — Complete Doc wins on any conflict)* |
| GitHub/CI setup guide | `docs/GITHUB_SETUP.md` |
| This file | `docs/TODO.md` |
| Local DB | Postgres.app → `psql -h localhost -U $(whoami) -d tanaw` |
| Local backend | `cd backend && python3 -m uvicorn app.main:app --reload` → `http://127.0.0.1:8000/docs` |

---

## Dashboard (Screen 2) rebuild — matching classmate's Figma mock

*Reference: figma mock in `docs/` (add the exported PNG here) — matches Cheatsheet §Screen 2 exactly: risk badge = concentric rings, left 60% map, right 40% cards, bottom mini timeline strip. Current implementation is a rough functional placeholder — rebuild in these chunks, not all at once:*

- [ ] 🟡 Icon sidebar rail (left edge — dashboard/notifications/layers/info icons)
- [ ] 🟡 Header: TANAW wordmark + tagline, date/time, office + province on the right
- [ ] 🔴 Circular "Watch/Normal/Elevated" risk badge — concentric rings, replaces plain badge text
- [x] 🟡 Active Alerts card — count + breakdown chips (e.g. "2 Critical, 5 Watch")
- [x] 🟡 Dam/Reservoir levels as horizontal progress bars (not just plain numbers) — color-coded Normal/Caution/Alert
- [ ] 🟢 Flood Risk Index sparkline strip at the bottom (needs historical data — placeholder until real dam/NDVI history exists)
- [ ] 🟢 Actual Leaflet map with hotspot pins (needs real lat/lng from watershed_boundary + degradation_events — currently placeholder)
- [x] 🟢 Legend (Alert Zone / Watch Zone / Monitor) matching pin colors
