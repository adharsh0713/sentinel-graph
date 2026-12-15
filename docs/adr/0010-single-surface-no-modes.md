# ADR-0010: One surface, no modes — sources feed one pipeline

Date: 2026-12-15
Status: Accepted (supersedes ADR-0005)

## Context
The dashboard split into Scenario Mode (hardcoded stories) and Live Backend
Mode (real inference on uploaded CSV). The owner rejects the entire
two-mode concept: it makes the product feel like a demo prop, forces every
screen to exist twice, and the hardcoded half can only ever embarrass the
real half.

## Decision
There is one surface and one pipeline. What varies is the data source, not
the mode:
- Replay: stream a held-out day file through the pipeline at controlled rate.
- Upload: a prepared state sequence, for inspection.
- Live: flow telemetry aggregated into 30s states (ADR-0009).
All three produce the same rolling 10-state window and the same forecast
view: per-horizon risk vs threshold, intensity, alert state, attributions,
current-state features, stream health. Nothing on screen is hardcoded
theatre: no invented topology, no literal MITRE labels, no canned risk
curves. Evaluation evidence (per-day metrics, persistence comparison,
holdout results) lives in the same product as an evaluation view, fed by
real metrics files.

## Alternatives considered
- Keep Scenario Mode but fence it harder (ADR-0005): rejected by owner.
- Separate demo app vs real app: same split, more maintenance.

## Consequences
Scenario constants, the 3D topology canvas, and the legacy dashboard are
deleted in cleanup (after verification, with backup). The frontend redo
(ADR-0008) designs this single surface; design options are shown to the
owner before anything is applied. Teaching/demo narrative comes from
replaying real attack days, which is stronger anyway.
