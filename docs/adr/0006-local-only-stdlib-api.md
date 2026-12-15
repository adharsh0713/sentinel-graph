# ADR-0006: Local-only stdlib API server (current state, under review)

Date: 2026-11-13 (recorded retroactively 2026-12-15)
Status: Accepted, under review

## Context
The demo needed to run offline on one machine, independent of college Wi-Fi,
with traffic data staying local. The API is a Python standard-library HTTP
server (single-threaded) serving the built frontend, /health, /metrics, and
POST /forecast for a 10x24 sequence.

## Decision (current state)
Keep the stdlib server for the offline demo. It is intentionally local-only.

## Known weaknesses (verified 2026-12-15)
- Wildcard CORS, no authentication, no rate limiting, no request-size limit.
- Error responses leak internal exception text.
- Static asset path is joined without containment checks (path traversal
  risk if ever exposed beyond localhost).
- Checkpoint is loaded with weights_only=False — unsafe for untrusted files.
- Single-threaded; /metrics returns a stale benchmark report file.
- Model class is duplicated between training and inference (drift risk).

## Alternatives considered
- FastAPI + proper serving stack: deferred until live-data direction is
  decided (ADR-0009); the plan says add it only if justified. Live ingestion
  plus security hardening is likely that justification.

## Consequences
Do not expose this server beyond localhost in its current form. Backend and
security work is an explicit next phase, decided together with ADR-0008/0009.
