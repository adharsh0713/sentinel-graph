# ADR-0008: Redo the frontend from scratch

Date: 2026-12-15
Status: Accepted 2026-12-15 — design direction being finalised with owner (options A/B/C shown)

## Context
The current React frontend (three.js topology canvas, scenario replay, live
CSV upload) grew by accretion. The owner does not like it and wants a redo
from scratch rather than incremental patching. It also could not build from
a fresh clone (missing package.json, restored 2026-12-15 as a stopgap).

## Decision (proposed)
Rebuild the frontend from scratch around the real product surface:
live forecast timeline per horizon, intensity, alert state vs threshold,
attributions, input/live-stream status, and the fenced illustrative scenario
mode (ADR-0005). Design options are shown and approved before anything is
applied. The redo is sequenced after the backend/live-data direction
(ADR-0009) so the UI is built against the real API contract, not guesses.

## Alternatives considered
- Patch the current UI: rejected by the owner.
- Streamlit: faster, but caps the flagship/demo quality the project needs.

## Consequences
Current frontend is frozen except build fixes. No new features land in it.
