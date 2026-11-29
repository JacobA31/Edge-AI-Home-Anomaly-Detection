# Monitoring expansion handoff

Implemented on `cloud-monitoring-enhancements`, starting from clean `bad0be1`.
No push, merge, production deployment, production DB change, or external Azure
configuration was performed. Existing edge, ML, audio and hardware code is unchanged.

## Delivered

- Additive history migrations, preserved old mute reports and observed-period uptime.
- Inferred heartbeat timeout and confirmed communication/reconnection records.
- Structured fixed-message device logs and notification attempt/failure history.
- Authorized history/statistics endpoints with stable pagination and initial-consent checks.
- Per-device event authentication using the existing hashed control credential.
- Bounded metadata allowlist, payload limit, idempotent events and monitoring records.
- Physical mute safeguards and requested vs device-confirmed monitoring state.
- Responsive dashboard, monitoring page, history views and server-side alert filters.
- Connectivity timer, DB readiness, privacy-safe errors and deployment smoke checks.
- Local/supplied-evidence tools for the proposal's separate 10/30/60-second targets.

Existing account, consent, remote-command, notification queue and UI components were
extended. Uptime measures estimated communication availability; unknown time is
separate. Requests never directly change confirmed monitoring state. Email `sent`
means SMTP acceptance. Legacy ingestion is retained for coordinated sender migration;
it cannot bypass a provisioned device credential.

## Validation actually performed

| Check | Result |
| --- | --- |
| Backend pytest with isolated PostgreSQL 14, all tests enabled | 40 passed |
| Backend ruff | Passed |
| Backend Python compileall | Passed |
| Fresh migrations 001–011 | Applied successfully to isolated test cluster |
| Upgrade from populated 007, repeat migration run | Passed; existing device/event/mute records retained |
| Frontend Vitest/React Testing Library | 9 passed |
| Frontend production TypeScript/Vite build | Passed |
| Frontend ESLint | Passed |
| Headless Chrome, three routes at 1440px and 390px, simulated API | Passed; no page errors or horizontal overflow; screenshots visually reviewed |
| Timing CLI help and calculation tests | Passed |
| Real Functions timer host, interactive timing run, live SMTP, Azure smoke/performance | Not run |

The initial four backend tests and lint also passed before changes. Integration
tests used only random schemas in a temporary local cluster. CI is configured to
repeat them with PostgreSQL 16. Frontend QA used synthetic household data. The
Functions host was unavailable locally; no claim is made about deployed latency,
email delivery, physical mute hardware or seven-day reliability. Existing npm
development-tool audit advisories are documented in the setup guide.

## Configuration and next steps

Follow [the complete setup guide](monitoring-setup.md) for exact local commands,
manual Azure/GitHub steps, API examples and edge-team file changes. Follow
[timing instructions](../backend/timing-check.md) for measurement formats.

1. Review and run migrations 008–011 in an approved environment with `python -m db.migrate`.
2. Coordinate the Pi sender/config update before provisioning credentials for live
   devices. The old sender discards 4xx responses. Then disable legacy ingestion.
3. Apply consent/control/physical-mute enforcement on the Pi using the existing
   contract; the cloud cannot physically stop an offline microphone.
4. Review existing Azure storage, DB, CORS, Application Insights and SMTP settings.
5. Add GitHub variable `AZURE_STATIC_WEBAPP_URL` for frontend smoke checks. Existing
   deployment secrets remain in use; no new GitHub secret is needed.
6. After approved deployment, run smoke checks, then collect real browser, SMTP and
   queue-recovery measurements before claiming NF2 compliance.

New backend setting: `ALLOW_LEGACY_DEVICE_EVENTS` (defaults true for migration;
set false after coordinated sender conversion). New test-only setting:
`E3_TEST_DATABASE_URL`. Existing `DEVICE_OFFLINE_AFTER_SECONDS` remains 270 by default.
`E3_DEVICE_TOKEN` in the curl example is a temporary private shell variable, not a
cloud app setting. No new production dependency or cloud service was introduced.
New frontend dev dependencies: `vitest`, `jsdom`, `@testing-library/react`.

## Proposal coverage

| Requirement | Result and remaining verification |
| --- | --- |
| FR6, FR8; 1.7.5.3/4 | Cloud metadata ingestion, history, notification queue/status implemented; real SMTP/provider configuration and integrated checks still required |
| FR9; 1.7.5.2/4 | Dashboard, connectivity, monitoring, last communication, mute/request/log/email history and filters implemented |
| FR12 | UUID deduplication and delayed alert presentation retained; synthetic recovery evaluation added; actual Pi outage recovery still needs testing |
| NF2 | Separate 10/30/60-second evidence evaluation added; deployed targets not verified |
| 1.12.1 | Typed summary-only schema, no nested/audio/transcript fields, bounded payloads and safe logs |
| 1.12.2 | Existing voluntary consent and read-only roles retained; cloud rejects resume after withdrawal/known physical mute; real edge enforcement remains team work |
| 1.12.5 / NF9 | Caregiver-review prototype messaging; no emergency-call or clinical-validation feature added |

## Changed file inventory

`A` means created, `M` means modified. No files were deleted.

```text
M .github/workflows/backend.yml
M .github/workflows/frontend.yml
M README.md
M backend/README.md
M backend/api/admin.py
M backend/api/auth.py
M backend/api/device_commands.py
M backend/api/events.py
M backend/api/health.py
A backend/api/monitoring.py
A backend/connectivity_worker.py
M backend/db/consent.py
M backend/db/device_commands.py
M backend/db/devices.py
M backend/db/events.py
A backend/db/migrations/008_device_history.sql
A backend/db/migrations/009_system_logs.sql
A backend/db/migrations/010_physical_mute.sql
A backend/db/migrations/011_notification_history.sql
A backend/db/monitoring.py
M backend/db/notifications.py
M backend/device-command-protocol.md
M backend/device_status.py
M backend/function_app.py
M backend/local.settings.example.json
M backend/notification_worker.py
A backend/smoke_test.py
A backend/system_log.py
A backend/tests/conftest.py
A backend/tests/test_api.py
A backend/tests/test_device_security.py
A backend/tests/test_migrations.py
A backend/tests/test_monitoring.py
A backend/tests/test_notifications.py
A backend/tests/test_system_log.py
A backend/tests/test_timing.py
M backend/tests/test_validation.py
M backend/timing-check.md
A backend/timing_evidence.py
M backend/validation.py
M backend/verify_timing.py
M docs/architecture.md
A docs/implementation-audit.md
A docs/monitoring-setup.md
A docs/monitoring-handoff.md
M frontend/package-lock.json
M frontend/package.json
M frontend/src/App.css
M frontend/src/App.tsx
M frontend/src/api/client.ts
M frontend/src/api/devices.ts
A frontend/src/api/monitoring.ts
M frontend/src/components/AlertHistoryPage.tsx
M frontend/src/components/DeviceControls.tsx
M frontend/src/components/DeviceDashboard.tsx
A frontend/src/components/DeviceMonitoringPage.tsx
M frontend/src/components/DevicePanel.tsx
M frontend/src/components/DeviceStatus.tsx
A frontend/tests/monitoring.test.tsx
M frontend/tsconfig.json
A frontend/vitest.config.ts
M shared/event.schema.json
```

## Local commit progression

```text
7ab106c add monitoring history and system log migrations
0963299 track connectivity and confirmed monitoring changes
a4716c3 secure event submission and restrict cloud metadata
85c3b8f respect reported physical mute in remote controls
2d05d24 expose authorized monitoring and notification history
b557be6 test connectivity consent and device authentication
4e7812c filter alert history by type and detection dates
8ac6bd6 add device monitoring and history page
33705a4 refresh dashboard layout and responsive styling
e1971a7 add alert type and date range filters
ffb81ab add connectivity timer and database readiness checks
4440f36 test monitoring endpoints and notification retries
d76ef7d test monitoring screens and permission controls
6024bba extend timing checks for queue recovery and smtp evidence
d8d23c6 add deployment smoke checks and database tests in ci
8c0308d tighten monitoring safety and preserve edge metadata compatibility
931eb88 preserve existing mute history and verify database upgrades
49f711e verify safe retries health failures and structured logs
85bab14 keep history filters accessible while loading records
        document monitoring setup and implementation handoff
```

The final documentation commit contains this file. To obtain every hash, run
`git log --reverse --oneline bad0be1..HEAD` on the feature branch.
