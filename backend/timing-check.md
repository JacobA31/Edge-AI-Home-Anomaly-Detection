# Local cloud timing check

Run this with PostgreSQL, Azurite, the backend and `npm run dev` already running.
Use the backend virtual environment. The backend must be in local Development mode
with `EMAIL_MODE=preview`, and its database must be on this computer. No Azure
resource or real Pi is exercised, and the helper refuses SMTP mode.

## Run

From `backend/`:

```sh
python3 -m verify_timing run
```

1. The helper prints a dashboard URL and credentials for a temporary fictional
   caregiver/device. Open that exact URL, log in with those credentials, and wait
   for the **Local timing check** panel to say **Ready**. Do not use your normal account.
2. Press Enter in the terminal to begin. Return to the dashboard immediately and
   keep it as the active tab. Do not refresh it, navigate away or switch accounts.
3. Five synthetic alerts are created at different offsets relative to the normal
   dashboard poll and notification timer. Wait about 25 seconds. A missing/stopped
   worker may make the check take about a minute and produce a failure.
4. Once the dashboard has recorded five timings, click **Download browser timings**.
   The terminal prints the matching backend report path under `reports/timing/`.
5. After saving the browser file, press Enter in the terminal again. The helper
   deletes only its temporary account, device, alerts, sessions and notification jobs.
6. Combine the two matching files:

```sh
python3 -m verify_timing report \
  --backend-file reports/timing/run-RUN_ID.json \
  --browser-file /path/to/browser-timing-RUN_ID.json
```

The combined report is saved beside the backend report as `summary-RUN_ID.json`.
Generated backend reports are git-ignored and excluded from deployment. The files
contain synthetic IDs and measurements, not login passwords, consent codes or sessions.

Use `--samples 1` for a quick single-alert check. Use `--backend-url` and
`--frontend-url` only for alternate HTTP loopback ports; remote sites are refused.

## What the measurements mean

- **Dashboard render (10 seconds):** time from the helper creating an alert to an
  after-paint observation of the actual alert cards on the active development
  dashboard. A development-only probe runs after two animation frames. This is a
  conservative render bound, not an exact timestamp of the first visible pixel.
  The panel/probe is absent from production builds.
- **API availability:** a separate polling observation. It does not prove the
  dashboard displayed the alert and cannot replace the browser measurements.
- **Notification preview (30 seconds):** creation to completion of the real
  notification worker's preview path. The helper never manually runs the worker
  to make a slow timer pass. Preview completion is not SMTP acceptance.
- **Email-service submission:** explicitly **NOT_MEASURED** in this local check.
  It requires real SMTP configuration and submission evidence in a later run.
  Inbox arrival is a separate measure outside the 30-second submission target.
- **Full Pi-to-cloud targets:** explicitly **NOT_VERIFIED**. Real device/network
  behavior and deployed Azure behavior still need integration measurements.

The helper now provisions a credential only for its temporary fictional device and
posts to `/api/device-events/{device_id}`. After the live-alert samples, it holds
three synthetic alerts in memory, simulates restored connectivity and records how
long sequential server acceptance takes. `simulated_queue_recovery` evaluates the
60-second target using one monotonic clock. This does not exercise the Pi's SQLite
outbox, network reconnection or hardware. It must not be reported as a real outage test.

## SMTP and integrated measurement evidence

To evaluate independently collected observations, run:

```sh
python -m timing_evidence /path/to/evidence.json
```

The format below is an illustrative example, not a measured result:

```json
{
  "kind": "e3-timing-evidence",
  "schema_version": 1,
  "environment": "local",
  "samples": [{
    "event_id": "00000000-0000-4000-8000-000000000001",
    "created_at": "2026-11-28T12:00:00Z",
    "dashboard_observed_at": "2026-11-28T12:00:05Z",
    "foreground": true,
    "clock_consistent": true,
    "email_submitted_at": "2026-11-28T12:00:20Z",
    "email_mode": "smtp",
    "email_status": "sent",
    "connectivity_restored_at": "2026-11-28T12:00:01Z",
    "cloud_received_at": "2026-11-28T12:00:03Z"
  }]
}
```

For a real run, synchronize device, browser, observer and server clocks. Preserve
original creation times. Record actual alert rendering in a foreground browser,
not a GET response. Record `email_submitted_at` from the notification's `finished_at`
only when mode is SMTP and status is `sent`; that timestamp follows SMTP acceptance.
For queued events, record a measured restoration instant and the original event's
server `received_at`. Include every expected queued event, including failed or
missing ones, to avoid selecting only successes. Recovery measured through server
receipt conservatively includes network transit after transmission.

For Azure use `environment: "azure"` only with actual deployed observations. The
evaluator labels supplied evidence, and does not run deployment tests itself.
Fields without observations are NOT_MEASURED; partial samples and exceeded or
negative durations fail. Exit status is nonzero unless all three targets pass.
Do not store tokens, addresses or email content in timing evidence. Perform a
real SMTP or deployed-device run only with approval and dedicated synthetic
accounts/devices and an approved recipient; this tool sends no email by itself.

The backend and browser reports must have the same run and event IDs. Missing
samples, a hidden tab, inconsistent clocks, rejected alerts or exceeded budgets
cannot produce a dashboard PASS. The helper checks the local database clock;
measurements from unsynchronized computers must not be compared this way.

## Interruptions

Ctrl+C performs cleanup. If the process is killed forcibly, use the report/manifest
saved at the start of that run:

```sh
python3 -m verify_timing cleanup --backend-file reports/timing/run-RUN_ID.json
```

Cleanup validates the exact synthetic run/account/device identifiers before deleting
anything. Reports remain available after their database fixtures have been removed.
No existing household records, consent settings or device tokens are changed.
