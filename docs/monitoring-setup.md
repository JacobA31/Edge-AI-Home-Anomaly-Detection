# Monitoring implementation and setup

The existing React/TypeScript, Python Functions and PostgreSQL design is retained.
No production runtime dependencies or Azure services were added. Frontend test-only
dependencies are Vitest, jsdom and React Testing Library. Temporary local QA tools
are outside the repository. Changes do not operate microphones or modify ML code.

## Before deploying

1. Review [the audit](implementation-audit.md) and the edge coordination steps below.
2. Back up the existing PostgreSQL database using the team's normal process.
3. Test this branch locally and review the additive migrations. Do not run test
   schemas on the production database. The test suite explicitly needs a test URL.
4. Coordinate per-device credentials before switching a live sender. The current
   edge sender discards all 4xx responses; provisioning a token before updating it
   would cause its legacy submissions to be rejected and discarded.
5. Merge/deploy only after approval. This implementation made local commits only.

## Database migrations

Run from `backend/` with the backend environment activated and `DATABASE_URL` set:

```sh
python -m db.migrate
```

The runner uses the existing advisory lock and transaction-per-file structure.
Merged migrations 001–007 are unchanged. New migrations:

| Migration | Purpose |
| --- | --- |
| 008_device_history | Connection state, tracking start, connectivity and monitoring history, indexes; preserves old explicit mute reports |
| 009_system_logs | Fixed-message device system logs and notification attempt history |
| 010_physical_mute | Nullable last explicitly reported physical mute flag |
| 011_notification_history | Stable integer cursor for notification pages |

No existing table is dropped or recreated. Historical connectivity before tracking
begins stays unknown. Existing events, accounts, memberships, consent and queues are
preserved. Run the migration command again to confirm `nothing new`.

## Local startup and tests

Use Python 3.11, Node 22 and a local PostgreSQL database. Azure Functions Core Tools
v4 and Azurite are needed for `func start` with local timers.

```sh
cd backend
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt
cp local.settings.example.json local.settings.json
```

Edit the ignored `local.settings.json` with your local database URL. Set
`AZURE_FUNCTIONS_ENVIRONMENT=Development` in your shell. Export `DATABASE_URL`
before running the migration CLI; Core Tools reads local settings, the migration
CLI does not. Keep `EMAIL_MODE=preview` locally, then run `python -m db.migrate`
and `func start`. Run Azurite in a separate terminal if using the example storage.

In another terminal:

```sh
cd frontend
npm ci
npm run dev
```

Open `http://localhost:5173`. Existing account setup and linking flows remain in use.
Provision a fictional device with `python -m provision_device demo-pi --room "Demo room"`.
Link the first caregiver, give the fictional resident's
consent using `python -m consent provision DEVICE_ID` and `/consent`, then provision
the event/control credential with `python -m device_commands provision DEVICE_ID`.
Use only synthetic identities for simulations; consent codes and tokens stay private.

```sh
cd backend
ruff check .
pytest -q
E3_TEST_DATABASE_URL='postgresql://TEST_USER:TEST_PASSWORD@localhost:5432/TEST_DB' pytest -q
python -m verify_timing --help
python -m timing_evidence --help
```

Without `E3_TEST_DATABASE_URL`, DB tests are explicitly skipped. With it, each test
creates and removes its own random `e3_test_...` schema. Never set this to production.
CI starts its own PostgreSQL 16 service and runs these tests without skips.

```sh
cd frontend
npm test
npm run lint
npm run build
```

## Simulated device events and controls

Save a synthetic event locally, matching `shared/sample-event.json`, with a fresh
UUID, your fictional device ID and a current UTC detection time. Its creation must
be after consent was granted. Set `elapsed_seconds` to its actual age each retry.
Read the token privately into `E3_DEVICE_TOKEN` in your shell, then:

```sh
curl -X POST "http://localhost:7071/api/device-events/DEVICE_ID" \
  -H "Authorization: Bearer $E3_DEVICE_TOKEN" \
  -H 'Content-Type: application/json' -d @synthetic-event.json
```

Use a new ID for a new event, the same ID for retries. 202 means accepted; 200 means
already stored. Duplicate retries create no notification, status update or log.
The server accepts at most 8 KiB, forbids unknown fields and only allows bounded
scalar summary fields from `shared/event.schema.json`. Audio, transcripts, embeddings,
arrays and nested metadata are rejected. Adding another summary needs a reviewed
schema change; neither payloads nor validation values are written to application logs.

On the dashboard, open **Device monitoring**. Select connectivity, mute/resume,
remote requests, email status or system logs; use **Load older records** for paging.
Change the statistics window. Alert history supports device, type and detection
date filters, applied before pagination in SQL. Test error/loading/empty states via
browser network controls or the automated frontend tests.

Request mute/resume as the trusted caregiver and run:

```sh
cd backend
python -m device_commands simulate DEVICE_ID
```

This existing simulator processes consent before commands. Leave a request
unconfirmed to see requested vs confirmed state; rerun to simulate success/failure.
Send heartbeat metadata `{"monitoring_state":"muted","physical_muted":true}`
to verify that remote resume is blocked. Only a newer device report of physical
release clears that block. A legacy device that does not report physical mute must
still enforce it locally; the cloud cannot discover an unreported switch position.

To test outages quickly, set `DEVICE_OFFLINE_AFTER_SECONDS=10` locally, send one
heartbeat, stop sending and wait for the minute timer (or run `python -c
'from db.monitoring import check_connectivity; print(check_connectivity())'` with
the local DB URL). Send a fresh heartbeat to record reconnection. Restore 270 for
normal operation; the Pi's current default heartbeat interval is 90 seconds.

## API behavior and permissions

| Endpoint | Authentication and result |
| --- | --- |
| POST /api/device-events/{device_id} | Device bearer credential; JSON ID must match route; saves metadata only |
| POST /api/events | Existing Azure function-key route, migration path only |
| GET /api/devices/{device_id}/monitoring?days=7 | Current member plus initial consent; 1–90 days; heartbeat-based statistics |
| GET /api/devices/{device_id}/history?kind=connectivity | Current member plus initial consent; also monitoring, commands, logs, notifications |
| GET /api/events?alerts_only=true&event_type=fall&since=...&until=... | Existing session/membership scope, cursor paging and optional timezone-aware date filters |
| GET /api/health | Public readiness; HTTP 503 on DB/schema failure; no connection details |

History accepts `limit` (1–100) and `before` (the returned `next_cursor`). Integer
cursors are descending record IDs. Monitoring reports show both report time and
whether they affected the latest state. Read-only caregivers can view history and
their own email statuses; the trusted caregiver can view all device email statuses.
No recipient addresses or email bodies are exposed by the history API. Existing
session cookies, CSRF checks, role restrictions and resident-code consent remain.
Old retained history stays accessible after withdrawal, but new monitoring alerts,
resume and invitations are blocked. Stopping on the Pi remains explicitly confirmed.

Connection uptime is an estimate of communication availability, not proof of power,
audio capture, or network uptime. Offline begins at last receipt plus the timeout;
the timer records it later. Reconnection is confirmed by a new accepted message or
authenticated control exchange. No routine duplicate logs are added for check-ins.
Unknown time is reported separately and excluded from the uptime denominator.

## Azure Portal configuration

Use the existing Function App, storage, PostgreSQL and Application Insights resource.
No additional cloud service is required. Timer usage still counts toward the existing
plan's allowance; verify student/free allowances in the Portal.

1. In Function App → Settings → Environment variables, retain `DATABASE_URL`,
   `AUTH_ALLOWED_ORIGINS`, `FUNCTIONS_WORKER_RUNTIME`, and `AzureWebJobsStorage`.
   The existing storage connection enables both timers; never put it in Git.
2. Retain/set `DEVICE_OFFLINE_AFTER_SECONDS=270`. Connectivity checks run once a
   minute, at most 500 stale devices per tick; indexes and changed-only logs bound
   work. The small capstone deployment does not need another scheduler.
3. Set `ALLOW_LEGACY_DEVICE_EVENTS=true` only during coordinated migration. Legacy
   ingestion works only for devices with no provisioned per-device token. After all
   senders migrate, set it to `false`; legacy event POSTs then return 401.
4. Keep the existing `APPLICATIONINSIGHTS_CONNECTION_STRING` linked to Application
   Insights. Functions forwards Python logs; structured worker logs include a fixed
   `code` and counts in `custom_dimensions`. Error logs contain fixed codes rather
   than exception strings or payloads. Existing sampling settings remain enabled.
5. Configure the existing free SMTP service: `EMAIL_MODE=smtp`, `SMTP_HOST`,
   `SMTP_PORT` (587 by default), `SMTP_SECURITY=starttls` (or ssl/465),
   `SMTP_USERNAME`, `SMTP_PASSWORD`, `SMTP_FROM_EMAIL`, and HTTPS `DASHBOARD_URL`.
   Store credentials only in Azure settings. `preview` and `disabled` remain explicit
   alternatives; previews are never converted to real sends.
6. Keep the dashboard origin in Function App CORS and `AUTH_ALLOWED_ORIGINS`.
7. After an approved deployment/migration, inspect `/api/health`, the timer function
   invocation results and Application Insights traces. Use `python backend/smoke_test.py
   "$FUNCTION_APP_URL"` for read-only readiness and anonymous-access checks.

The email timer remains every 10 seconds and processes at most 10 jobs per invocation.
Retries use the existing capped backoff and maximum six attempts. SMTP acceptance
is `sent`, not inbox delivery. Uncertain SMTP outcomes require operator review,
never automatic resubmission. `python -m notifications list`, `preview` and `retry`
retain their existing operator-only behavior. Recent attempt history is shown in
the UI (six per notification), while older attempts remain in PostgreSQL.
Histories do not have automatic deletion; agree on retention before real household use.

## GitHub configuration

Retain existing production environment approvals, secrets
`AZURE_FUNCTIONAPP_PUBLISH_PROFILE`, `AZURE_FUNCTIONAPP_MIGRATE_KEY`,
`AZURE_STATIC_WEB_APPS_API_TOKEN`, and variables `AZURE_FUNCTIONAPP_NAME`,
`AZURE_FUNCTIONAPP_URL`. No new GitHub secret is needed.

Add repository variable `AZURE_STATIC_WEBAPP_URL` with the existing dashboard HTTPS
origin to enable frontend route smoke checks. Backend migration secret is now required
for deployment. Both workflows deploy only from main, including manual dispatch;
feature-branch runs can test/build without deploying. Smoke tests do not create
accounts, events, emails or cloud resources. GitHub production deployment has not
been run by this implementation.

## Edge coordination required before live rollout

Changes belong in `edge/src/e3_edge/config.py`, `sender.py`, `runtime.py` and the
edge team's control/physical-mute integration. No changes to these files were made.

1. Add a private per-device token setting. Change sender POST to
   `/api/device-events/{device_id}` with `Authorization: Bearer TOKEN`; keep the
   existing event JSON, IDs, elapsed-age updates, SQLite queue and retry behavior.
2. Coordinate provisioning and switching the route together. Do not provision a live
   token first: the old sender discards 401/403/422 events. Treat authentication/config
   failures as operator problems without silently dropping valid alerts. Explicit
   consent rejection should discard prohibited monitoring data rather than retry it.
3. Poll the existing `/device-control/{device_id}/next` route, apply consent first,
   and acknowledge only after applying it. Synchronize checks with actual capture
   and queue flushing. Start stopped without valid consent; stop capture, inference,
   baseline updates, recording and data collection on withdrawal. Discard queued
   data from invalid consent periods. Persist the policy and local privacy stop.
4. Enforce physical mute immediately and across restart without internet. A remote
   resume must fail while physical mute/local withdrawal is active. Polling a command
   does not change actual state. Ack failure if the action cannot safely be applied.
5. Include actual `monitoring_state` and `physical_muted` in status reports. Existing
   `audio_active` and pipeline counters are accepted but do not establish consent or
   monitoring state. Continue minimal control/status communication while stopped.
6. Deduplicate command IDs locally and preserve execution age across ack retries.
   Follow [the command/consent contract](../backend/device-command-protocol.md).

The cloud cannot stop an offline microphone or certify unreported physical state.
End-to-end enforcement and real outage recovery require this edge work and testing.
The proposal feedback about requiring resident accounts remains a team decision;
the existing account-optional private-code consent flow is preserved.

## Timing and current verification limits

See [timing instructions](../backend/timing-check.md). The local helper now uses the
secure device route and additionally measures a synthetic held queue after simulated
restoration. `timing_evidence` evaluates supplied browser, SMTP acceptance and
recovery observations against 10/30/60 seconds. Missing evidence stays NOT_MEASURED.
Preview completion never establishes SMTP acceptance. The backend unit tests verify
the calculations, not Azure speed. Core Tools was unavailable in this development
environment, so the interactive timing run and live SMTP tests were not executed.

Proposal FR6/8/9/12 cloud functions and section 1.7.5 UI/API/database requirements
are implemented and tested locally. Sections 1.12.1/2 are supported by strict summary
validation, authorization, consent and physical-mute checks. Full FR10/11, edge consent
enforcement, NF2 deployed timing, and seven-day NF4 reliability remain integrated
system verification tasks. The application is a capstone prototype for caregiver
review, without automatic emergency calls or clinical validation claims.

Known existing issue: npm audit reports nine moderate development-tool advisories
through ESLint/typescript-eslint/minimatch. Production React dependencies are not
implicated by that report. No unrelated dependency upgrades were made.
