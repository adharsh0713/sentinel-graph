# ADR-0033: Model registry, shadow serving, gated promotion/rollback

Date: 2026-12-16
Status: Accepted (owner approved Phase 3 product build)

## Decision
- Registry: `models/registry.json`, schema v1. Entries carry artifact
  paths + SHA-256, feature contract, thresholds, metrics, caveats,
  training provenance, status (champion|shadow|candidate|retired).
  Seeded from artifacts that exist: SentinelNet champion, LSTM-10
  rollback, GRU-10 shadow, LSTM-30 candidate (30-step contract),
  GNN subset retired (gate not passed), TCN-10 benchmark record
  (no checkpoint retained, integrity honestly fails).
  Integrity (existence + hash) verified on inspect, shadow load,
  promotion, rollback, and champion reload.
- Shadow serving: `SENTINEL_SHADOW_MODEL=<id>` /
  `SENTINEL_SHADOW_SAMPLE_RATE`, or `POST /shadow/config`. Shadow scores
  /forecast and /live/forecast traffic in parallel, sampled, failure-
  isolated (load or scoring errors never reach the response), and logs
  risk delta, alert agreement, latency to
  `logs/shadow_comparison.jsonl`. Shadow output never affects the
  forecast or alerts. Contract-incompatible entries (e.g. LSTM-30
  30-step, GNN graph input) load as disabled with the reason surfaced.
- Promotion gate, predeclared here before any Phase-3 evaluation:
  integrity ok; servable kind; contract compatible with serving
  (10×30s, aggregate 24, horizons 30/60/120/300); metrics present;
  mean test F1 ≥ champion; quiet-day h1 F1 ≥ champion; onsets
  reported. No auto-promotion, ever. Current challengers fail the
  gate (GRU-10: F1 and quiet below champion) — verified live.
- Rollback: one switch to the previous champion, integrity + servable
  checks only (beat-the-champion gate intentionally not applied),
  atomic registry replace (`os.replace`), serving engine reloaded,
  every promote/reject/rollback/register audit-logged to
  `logs/model_switch_audit.jsonl`. `SENTINEL_MODEL=lstm` env rollback
  from ADR-0031 retained.
- Surfaces: CLI `scripts/model_registry.py`
  (list/inspect/verify/gate/promote/rollback/register); API
  `GET /registry`, `GET /registry/<id>`, `POST /registry/promote`,
  `POST /registry/rollback`, `POST /registry/register`,
  `GET /shadow/status`, `POST /shadow/config` (auth + rate limit);
  console Models view registry + shadow panels.

## Consequences
Full-coverage challenger (ADR-0030) enters as a registered candidate,
runs in shadow against live traffic, and promotes only through the
gate with an owner decision. Phase 4 (RBAC/TLS/multi-tenancy) builds
on the auth surface these endpoints already require.
