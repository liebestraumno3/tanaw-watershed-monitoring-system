# TANAW — GitHub & CI/CD Setup Guide

Follow this once (as the lead). Everyone else only does Part 3.

## Part 1 — Get the code into the repo

You said you'll upload the extracted files through GitHub's web UI rather than `git push` from the CLI — that's fine for the *first* commit. Steps:

1. Unzip `tanaw-repo-starter.zip` locally.
2. On your new repo's page → **Add file → Upload files**.
3. Drag the *contents* of the unzipped `tanaw/` folder in (not the zip itself, and not the outer `tanaw/` folder — select everything inside it so files land at the repo root). Modern browsers preserve folder structure and dotfiles (`.github/`, `.gitignore`), so `.github/workflows/` should upload correctly as a real folder.
4. Commit directly to `main` (this one time — it's the initial scaffold, before branch protection is on).

**Important:** empty folders don't survive a browser upload (git doesn't track empty folders at all, actually — so this isn't unique to the web UI). If `backend/tests/` or similar look like they're missing after upload, that's expected since they already have files in them (`__init__.py`, `test_smoke.py`) so they'll come through fine.

After this first upload, switch to the normal git workflow below for everything else — the web upload doesn't give you branches, and your team needs `develop` + feature branches for the CI/branch-protection setup to mean anything.

```bash
# clone what you just uploaded, so local and GitHub are in sync
git clone https://github.com/<your-username>/tanaw-watershed-monitoring.git
cd tanaw-watershed-monitoring
git checkout -b develop
git push -u origin develop
```

## Part 2 — Lock down `main` (do this on github.com)

Go to **Settings → Branches → Add branch protection rule**, apply to `main` (and `develop` too):

- ✅ Require a pull request before merging
- ✅ Require approvals — set to **1**
- ✅ Require status checks to pass before merging → select `lint-and-test` (backend), `lint-and-build` (frontend), `lint-and-test` (ml) once they've run once
- ✅ Require branches to be up to date before merging
- ✅ Do not allow bypassing the above settings (even for you)

This is the actual answer to "how do I make sure what they push is good": **nobody can push straight to `main`.** Everyone works on a branch, opens a PR into `develop`, CI has to pass, and one other person has to approve before it merges. `CODEOWNERS` (already in `.github/`) auto-requests you as reviewer — update the usernames in that file first.

Then **Settings → Collaborators** → add all 5 teammates as collaborators (or push to `gh repo create` with `--team` if you're in an org).

## Part 3 — Each teammate's VS Code setup

Send this to the team:

```bash
git clone https://github.com/<your-username>/tanaw-watershed-monitoring.git
cd tanaw
git checkout develop
pip install pre-commit
pre-commit install
```

That last command makes `.pre-commit-config.yaml` run automatically on every local `git commit` — lint errors, trailing whitespace, accidental API keys get caught **before** it even reaches GitHub, not after.

**VS Code extensions everyone should install** (add to `.vscode/extensions.json` if you want it to prompt automatically):
- Python (backend/ml)
- Ruff
- Angular Language Service (frontend)
- GitLens

**Daily workflow for the team:**
```bash
git checkout develop
git pull
git checkout -b feature/screen-5-alert-detail   # one branch per screen/endpoint
# ... make changes ...
git add .
git commit -m "feat: implement GET /events/{id}"   # pre-commit runs here
git push -u origin feature/screen-5-alert-detail
gh pr create --base develop   # or just open the PR on github.com
```

CI runs automatically on the PR. Once it's green and you've approved it, they merge. `main` only gets updated from `develop` when you cut a release (e.g. before a defense demo).

## Why this setup specifically

- **Path-filtered workflows** (`paths: ["backend/**"]`) mean a frontend-only PR doesn't wait on Python tests that don't apply — faster feedback, which is what you asked for.
- **CODEOWNERS** means you don't have to manually watch every PR — GitHub pings you.
- **Pre-commit hooks** catch obvious mistakes locally, so CI failures on GitHub become rare instead of the norm.
- **Branch protection + required approval** is the actual gate — CI passing doesn't auto-merge anything, a human still looks at it once.
