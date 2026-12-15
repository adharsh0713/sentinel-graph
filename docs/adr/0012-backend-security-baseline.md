# ADR-0012: Backend security baseline

Date: 2026-12-15
Status: Accepted

## Context
ADR-0006 listed the demo server's weaknesses: wildcard CORS, no auth, no
rate/size limits, internal error leakage, unsafe checkpoint loading,
single-threaded, stale metrics, unchecked static paths.

## Decision
Harden the stdlib server in place before any framework migration:
- Optional bearer auth via SENTINEL_API_TOKEN on /forecast and /metrics
  (unset = local demo mode, localhost only); constant-time comparison.
- No wildcard CORS; same-origin console only.
- 256 KiB body cap, finite-value validation, sanitised errors.
- Per-IP rate limit (120/min), threaded server.
- Static asset path containment; traversal returns 404.
- Checkpoint loaded with weights_only=True.
- /metrics serves canonical m2 metrics JSON, not a stale report.
- Append-only forecast audit log (input hash + outcome, never raw traffic).

## Alternatives considered
- Immediate FastAPI migration: deferred until live ingestion defines the
  real API surface; hardening now removes the known holes without churn.

## Consequences
Still not internet-facing: no TLS, no RBAC, no multi-tenancy. Those arrive
with the live-data phase. Token must be set for any non-localhost bind.
