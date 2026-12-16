# ADR-0035: Deployment package and monitoring (Phase 5)

Date: 2026-12-16
Status: Accepted (package built and locally verified; NOT deployed)

## Decision
Ship a deployment package, not a deployment: non-root pinned Docker
image, compose with localhost-bound app + optional Caddy TLS profile
and data/log/model volumes, hardened systemd unit, env template with
no secrets. Production mode (`SENTINEL_ENV=production`) fails closed:
tenant keys required, TLS required (in-process or declared trusted
proxy), legacy token refused. Demo remains explicit and labelled.

Monitoring is in-process and dependency-free: `/health/live`,
`/health/ready`, `/ops/metrics` (requests/latency per endpoint+tenant,
forecast alert/degraded/risk distribution, shadow agreement, live
lag, model version), structured JSON stderr logs, documented alert
rules with minimum-sample guards, console operations panel.
Backup/restore script with SHA-256 manifest, traversal refusal and
no-overwrite default; drill verified locally.

## Verification (local only)
Tests 49/49, frontend build, compose YAML valid (docker unavailable
in this VM, image build unverified here), prod-mode HTTPS smoke with
temp tenant+cert: live/ready 200, unauthenticated ops 401, 16
concurrent forecasts all 200 (median 417ms, max 1307ms CPU),
ops metrics coherent, fail-closed refusal without tenants/TLS,
backup verify + restore drill (48 files).

## Consequences / owner decisions for go-live
Target host, domain + certificate, first tenant provisioning, backup
destination/retention enforcement, and alert routing are owner
decisions. Residual: stdlib HTTP server, in-memory ops counters
(reset on restart; audit JSONL is the durable record), single-file
tenant store. Early-warning/generalisation caveats unchanged.
