# TANAW — Project TODO & Status

*Single source of truth for what's done, what's next, and where everything lives. Update this as you go — check a box, don't delete the line, so progress stays visible for the team and for your adviser.*

## Priority Legend
🔴 **Critical** — blocks other work, needed for MVP demo
🟡 **Medium** — needed for full paper defense, not blocking daily dev
🟢 **Low** — nice to have, polish, can slip past deadline

---

## Backend

- [x] 🔴 PostgreSQL + PostGIS running locally
- [x] 🔴 SQLAlchemy models for all 8 tables (matches Full Paper §3.3)
- [x] 🔴 Alembic migrations working (`alembic upgrade head`)
- [x] 🔴 `POST /auth/login` — real JWT auth, bcrypt password hashing
- [ ] 🔴 JWT auth guard/dependency — reusable `get_current_user()` so other endpoints can require a valid token
- [ ] 🔴 Role-based scoping — municipal_drrmo users auto-filtered to their own municipality (Backend Cheatsheet §2)
- [ ] 🔴 `GET /dashboard/summary` — Screen 2 main dashboard data
- [ ] 🔴 `GET /dashboard/map` — Screen 2 hotspot pins
- [ ] 🟡 `GET /imagery/before-after/{event_id}` — Screen 3
- [ ] 🟡 `GET /imagery/timeline` — Screen 4, must flag data gaps as `null` not `0`
- [ ] 🔴 `GET /events/{id}` — Screen 5 alert detail + correlations
- [ ] 🟡 `PATCH /events/{id}` — mark reviewed
- [ ] 🟡 `POST /notifications/simulate` — always `simulated: true`, never live send
- [ ] 🔴 `GET /events` — Screen 6 alerts list, paginated, scoped
- [ ] 🟢 `GET /notifications/preview/{event_id}` — Screen 7
- [ ] 🟢 `GET /public/about` — Screen 8, no auth required
- [ ] 🟡 `services/correlation.py` — dam/flood correlation logic (Backend Cheatsheet §4)
- [ ] 🟢 Seed script — realistic demo data for defense day (don't demo with 1 test user)

## ML Pipeline

- [ ] 🔴 GEE authentication + first successful image pull (Sentinel-2)
- [ ] 🔴 Cloud masking
- [ ] 🔴 NDVI computation
- [ ] 🔴 Rule-based threshold detector
- [ ] 🟡 Random Forest classifier — needs labeled training data first
- [ ] 🟡 Validation against Global Forest Watch data (precision/recall benchmark, per paper)
- [ ] 🔴 Write detected events into `events` table with `detector_layer` set

## Frontend

- [ ] 🔴 Angular project actually scaffolded (`ng new`) — currently just an empty folder
- [ ] 🔴 Login screen wired to `POST /auth/login`, store JWT
- [ ] 🔴 Route guard — redirect to login if no valid token
- [ ] 🔴 Main Dashboard (Screen 2) — map + summary cards
- [ ] 🟡 Before/After Slider (Screen 3)
- [ ] 🟡 Timeline Scrubber (Screen 4)
- [ ] 🔴 Alert Detail (Screen 5)
- [ ] 🔴 Alerts List (Screen 6)
- [ ] 🟢 Notification Preview (Screen 7)
- [ ] 🟢 About page (Screen 8)

## DevOps / Team

- [x] 🔴 GitHub repo created, README + CI/CD workflows in place
- [ ] 🔴 Branch protection turned on for `main` (Settings → Branches — needs manual click)
- [ ] 🔴 All teammates added as collaborators + confirmed they can clone
- [ ] 🟡 `develop` branch created, team using feature-branch workflow
- [ ] 🟡 Each teammate has local Postgres + `.env` set up (repeat what we just did, per person)
- [ ] 🟢 Pre-commit hooks installed by every teammate

## Hosting / Deployment (do this closer to demo day, not now)

- [ ] 🟡 **Backend + Postgres → Railway** — one Railway project, add a Postgres+PostGIS service, deploy `backend/` from GitHub (auto-deploys on push to `main`)
- [ ] 🟡 **Frontend → Vercel** — connect the GitHub repo, set root directory to `frontend/`, auto-deploys on push
- [ ] 🟡 Point frontend's API base URL at the deployed Railway backend URL (env var, not hardcoded)
- [ ] 🟢 Custom domain (optional, only if you want it for the defense)

## Full Paper / Documentation

- [ ] 🟡 Stakeholder interview data (DENR) — mentioned as in-progress in Ch. 3
- [ ] 🟡 Cost-benefit analysis (Ch. 4) — in progress per paper
- [ ] 🟢 Update Chapter 3 architecture diagram if backend structure changes from what's documented

---

## Where things live

| Thing | Location |
|---|---|
| Repo | https://github.com/0phem/tanaw-watershed-monitoring |
| Backend cheatsheet | `docs/BACKEND_CHEATSHEET.md` |
| GitHub/CI setup guide | `docs/GITHUB_SETUP.md` |
| This file | `docs/TODO.md` |
| Local DB | Postgres.app, database name `tanaw`, connect via `psql -h localhost -U $(whoami) -d tanaw` |
| Local backend | `cd backend && python3 -m uvicorn app.main:app --reload` → `http://127.0.0.1:8000/docs` |
| `.env` (never committed) | `backend/.env` — each teammate makes their own locally |
