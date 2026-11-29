# Cloud monitoring audit

Baseline: `bad0be1`, branch `cloud-monitoring-enhancements`, clean working tree.
Reviewed the attached November 22 feedback proposal, repository proposal, schemas,
API blueprints, React components, deployment workflows, timing helper, and edge
sender/runtime/outbox and event summaries. Baseline backend: 4 tests and lint pass.

| Area | Existing | Work needed |
| --- | --- | --- |
| Accounts | Password hashing, sessions, CSRF, trusted/read-only memberships | Regression tests |
| Consent | Resident private code, disclosure, versioned decisions, edge policy/ack | History/log integration, edge coordination |
| Commands | Ordered durable requests, expiration, idempotent pickup/ack | Monitoring history, physical mute reporting |
| Events | UUID deduplication, schema, consent guard, delayed labels, cursor paging | Device authentication, bounded metadata, filters |
| Connectivity | Last receipt, computed freshness, reported monitoring state | Persist transitions, inferred outages, observation-based uptime |
| Notifications | Durable queue, SMTP TLS, retry/backoff, uncertain outcome protection | Attempt history, authorized status API, tests |
| Frontend | Dashboard, device/access controls, history, consent, account screens | Monitoring page, consistent layout, filters, accessibility, tests |
| Cloud | Functions, PostgreSQL migrations, email timer, App Insights host settings | Connectivity timer, DB readiness, smoke tests |
| Timing | Local synthetic API/browser/preview probe | Recovery and SMTP evidence reporting; deployed testing remains separate |

Proposal mapping: FR6/8/9/12 and section 1.7.5 are the implementation focus.
NF2 requires measured dashboard rendering, email-service acceptance, and queue
recovery. Unit tests and local previews cannot establish deployed Azure latency.
Sections 1.12.1/2 require metadata-only transmission, voluntary consent and a local
privacy stop that remote resume cannot override. Section 1.12.5 excludes clinical
claims. The resident-code flow already implements the proposal's optional-account
model; the supervisor's suggestion to require an account needs team agreement.

Coordination: Matthew's sender/config must support a per-device bearer token before
legacy ingestion is disabled or a credential is provisioned for a live sender.
The runtime must apply consent before capture/queue flush, retain physical mute,
poll/ack commands and policy, and report actual state. Current `audio_active` is
not equivalent to confirmed monitoring permission. No ML, capture, hardware or
anomaly code is changed by this work.
