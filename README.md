# E3 – Edge-AI Home Anomaly Detection for Elder Care

SYSC 4907 capstone (Fall 2026 – Winter 2027), supervised by Dr. Rose Gomar.

## Deployed app

- [Caregiver dashboard](https://gray-flower-0b39f4510.8.azurestaticapps.net)
- [Backend health check](https://e3-api-fareed-cxerdyfactajescj.northcentralus-01.azurewebsites.net/api/health)

One repository holds every part of the system. Each top-level folder has its own
GitHub Actions workflow and only runs when files in that folder change.

```
.
├── backend/     Azure Functions (Python). Receives events from the Pi, stores them in
│                PostgreSQL, serves the dashboard API. DB migrations live in backend/db/.
│                → deploys to Azure Functions on merge to main
├── frontend/    React + TypeScript (Vite) caregiver dashboard
│                → deploys to Azure Static Web Apps on merge to main
├── edge/        Code that runs on the Raspberry Pi 5 (capture, inference, baseline,
│                event queue). → tested in CI; installed on the Pi with git pull
├── ml/          Training notebooks and scripts (YAMNet + classifier, baseline experiments)
│                → lint only, never deployed
├── shared/      Things more than one part needs, e.g. the event JSON schema
│                → changing it re-runs backend, frontend and edge checks
├── docs/        Architecture notes, setup guide, decision records
└── scripts/     Helper scripts for the whole repo
```

## What runs when

| You change…           | On a pull request           | On merge to `main`                      |
|-----------------------|-----------------------------|-----------------------------------------|
| `backend/**`          | tests                       | tests → deploy Functions → run DB migrations |
| `frontend/**`         | build                       | build → deploy Static Web App           |
| `edge/**`             | tests                       | tests (Pi pulls manually)               |
| `ml/**`               | lint                        | lint                                    |
| `shared/**`           | backend + frontend + edge   | backend + frontend deploy, edge tests   |
| `docs/**`             | nothing                     | nothing                                 |

Every workflow can also be started by hand from the **Actions** tab (`workflow_dispatch`).

## Getting started

First-time GitHub and Azure setup: **[docs/SETUP.md](docs/SETUP.md)**.
How we work (branches, PRs, commits): **[CONTRIBUTING.md](CONTRIBUTING.md)**.

Monitoring expansion: **[setup, testing and edge coordination](docs/monitoring-setup.md)**.
Start here before provisioning event credentials or deploying migrations 008–011.

### Local cloud development

After the one-time setup, run **`make dev`** from the repository root to start
PostgreSQL, apply local migrations, and launch Azurite, the backend and the frontend.
Open **http://localhost:5173**. Logs are labelled by service and saved in a temporary
directory. **Ctrl+C** stops the services started by this command; an already-running
PostgreSQL server is left running.
The launcher allows local login at both `http://localhost:5173` and
`http://127.0.0.1:5173`; these origin settings apply only to the launched backend.

**`make dev-check`** runs the same prerequisite checks without starting services.
`make dev` always runs these checks first and explains anything missing. You need
Python **3.11** in `backend/.venv` with the backend requirements installed, Node.js
**22.12+** with `npm ci` completed in `frontend/`, Azure Functions Core Tools **v4**,
Azurite, and PostgreSQL **16.x** (any minor version). Core Tools and Azurite installed
globally or cached by the existing `npx --package ...` commands are recognised.

Configure `backend/local.settings.json` using its example: set a **localhost**
`DATABASE_URL` for an existing database, `AzureWebJobsStorage=UseDevelopmentStorage=true`,
and `EMAIL_MODE=preview` (or `disabled`). Cloud databases and SMTP mode are refused.
Ports **5173**, **7071** and **10000–10002** must be free; stop separately launched
frontend/backend/Azurite sessions before using the launcher.

Postgres.app and standard Homebrew PostgreSQL 16 installations are recognised, as
are version-16 tools on `PATH`. If the database is stopped, the launcher looks for
the existing E3/Postgres.app/Homebrew data folder. For another installation, start
the server yourself or set **`PGDATA`** to its initialized PostgreSQL 16 data folder,
for example `PGDATA="/path/to/data" make dev`. It does not install tools, initialize
a cluster or create a database. See the [one-time local setup](docs/monitoring-setup.md).

Run each part locally:

| Part      | Commands |
|-----------|----------|
| backend   | `cd backend && python -m venv .venv && source .venv/bin/activate && pip install -r requirements-dev.txt && func start` |
| frontend  | `cd frontend && npm install && npm run dev` |
| edge      | `cd edge && python -m venv .venv && source .venv/bin/activate && pip install -e ".[dev]" && python -m e3_edge` |
| ml        | `cd ml && python -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt && jupyter lab` |

## Privacy rule for this repo

Raw audio never goes into Git (the proposal says raw audio is never stored or
transmitted). `.gitignore` blocks audio files and `ml/data/`; datasets and recordings
live in the team's shared drive. Never commit keys or connection strings: use
`local.settings.json` / `.env` (both git-ignored) locally and GitHub Secrets in CI.

## Team

| Area | Folder | Owner |
|------|--------|-------|
| Hardware & edge integration | `edge/` | Member 1 |
| Data collection & preprocessing | `ml/` | Member 2 |
| Fall detection | `ml/`, `edge/` | Member 3 |
| Behavioural anomaly detection | `ml/`, `edge/` | Member 4 |
| Alerting & monitoring interface | `backend/`, `frontend/` | Member 5 |
