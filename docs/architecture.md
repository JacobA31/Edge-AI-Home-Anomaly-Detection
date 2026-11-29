# Architecture

See proposal Figure 1.7.1. How it maps to this repo:

```
 Microphone (ReSpeaker XVF3800)
        │ USB audio, 16 kHz
        ▼
 Raspberry Pi 5 ── edge/ ─────────────────────────────┐
   capture → features → fall model + baseline        │
   → event record → SQLite outbox                    │  raw audio never leaves this box
        │ HTTPS POST /api/device-events/{id} (bearer) │
        ▼                                             ┘
 Azure Functions ── backend/ ── PostgreSQL (backend/db/migrations)
        │ GET /api/events
        ▼
 Static Web App ── frontend/ ── caregiver browser

 ml/      trains the models offline → .tflite → GitHub Release → Pi
 shared/  event.schema.json, the contract between edge, backend and frontend
```

The legacy function-key `/api/events` route remains only for unprovisioned senders
during coordinated migration. Event and control credentials share the existing
device-scoped hashed token. Browser sessions still enforce device memberships.

One minute timer records missing-check-in outages as inferred; new accepted traffic
records communication/reconnection. PostgreSQL histories retain connectivity,
monitoring reports, commands, consent, notification attempts and fixed-message logs.
The device monitoring page reads authorized history APIs. Unknown pre-tracking time
is excluded from estimated uptime. The existing 10-second email worker retains its
durable retry queue. Requests and consent delivery remain separate from Pi-confirmed
state. See [setup and limitations](monitoring-setup.md).
