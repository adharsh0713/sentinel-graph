# Stage 5 live pipeline — provisional emission, sensor health, revisions

Scope: the challenger live path (`src/pipeline/live_pipeline.py` over
`LiveStateBuilder`). Champion serving is untouched and remains the
default; nothing here promotes or deploys the challenger.

## Implemented

- **Incremental/provisional state emission**
  (`LiveStateBuilder.provisional_state`): partial-bin snapshot with
  `provisional=True`, completeness = elapsed bin fraction, per-bin
  revision counter. Provisional emission never consumes host/edge
  novelty and never mutates the bin, so the final state counts each
  new host/edge exactly once.
- **Partial-flow aggregation**: still-open flows contribute their
  so-far derived values to the provisional aggregate without being
  closed; final states recompute from closed flows only (no
  double-counting, tested).
- **Late events without rewriting issued predictions**: emitted-bin
  accumulators are retained (bounded, `retain_emitted_bins`); a late
  flow/packet updates the retained accumulator and is recorded as a
  `LateEvent`. The prediction ledger is append-only with
  `prediction_id` + `revision_id`; a correction issues a new
  revision superseding the previous prediction for that window.
  Packet corrections are labelled `approximate_packet`, flow-record
  corrections `flow_record`. Without retention the event is
  explicitly unapplied — no fake revision. Issued records are
  deep-copied in/out of the ledger and cannot be mutated by callers.
- **Sensor health** (`SensorHealthTracker`): heartbeat, freshness
  (ok/stale/missing), coverage over expected sensors. Capture-drop
  and clock-offset fields the sensor never reported stay
  `"unavailable"` — never fabricated.
- **Missing ≠ zero**: a fresh heartbeat proves liveness, so
  covered-empty bins emit as observed zero traffic (mask 1). A
  missing/stale heartbeat makes elapsed bins *missing*
  (`aggregate_observed=False`, reason recorded) and forecasts
  abstain; no fabricated aggregate reaches the model. Host missing
  is per-state mask 0 with train-mean imputation inside the model
  and a degraded label (mixed-mask windows preserved, fixing the
  audit Section 7.4 all-or-nothing degradation for this path).
- **Abstention with reasons**: `sensor_heartbeat_missing`,
  `sensor_stale`, `aggregate_missing`, `stale_state`,
  `risk_uncertainty_width` (ensemble abstention). Abstained records
  carry `None` risk when no forecast was made.
- **Explicit CIDR fail-safe in the live path**: `LiveForecaster`
  requires `internal_cidrs` matching the builder config;
  `POST /live/start` requires `internal_cidrs` (missing/empty/
  malformed → 400). Offline builders keep the training-network
  default for dataset reproduction only.
- **Latency + remaining lead measured**
  (`scripts/live_latency_benchmark.py` →
  `reports/live_latency.json`): synthetic packet traffic
  (60 packets/bin, 12 internal hosts, 40 bins, heartbeat per bin),
  real `probgru-ens5-v1` ensemble at M=32/member, AMD EPYC 9D25,
  torch threads 2.
  - Final-state path (default 185 s emit lag): window-close →
    forecast p50 0.239 s / p95 0.285 s / p99 0.302 s (n=24);
    remaining lead at issuance p50 −166 s at 30 s horizon,
    +104 s at 300 s. The short horizons are already past in
    wall-clock terms — stated, not hidden.
  - Provisional path (partial bin, completeness ~0.5): p50
    0.215 s / p95 0.267 s / p99 0.274 s (n=26); remaining lead
    p50 +45 s at 30 s, +315 s at 300 s, labelled provisional in
    every record.

## Tested

`tests/test_live_pipeline.py` (14 tests) + existing
`tests/test_live_ingestion.py` (9) + auth live-start cases:
partial-flow aggregation, provisional emission/revision,
late-event revision IDs with issued-record immutability,
approximate packet correction labelling, unapplied late event
without retention, capture interruption and recovery, missing
heartbeat, stale sensor, zero traffic under fresh heartbeat,
mixed coverage masks, uncertainty abstention, invalid/empty/
mismatched CIDR, latency/remaining-lead accounting. Offline
schema compatibility preserved (`EmittedState` additions are
defaulted fields; `window()` unchanged).

## Not verified

- No real capture hardware, Zeek, or flow exporter was exercised;
  heartbeat/capture-drop/clock-offset are interface + synthetic
  tests only.
- Latency is synthetic in-process traffic on this VM, not a
  production claim; ingestion at line rate is unmeasured.
- The API `/live/*` champion path still forecasts from final
  states only; the provisional/revision ledger is the challenger
  pipeline, not wired into the HTTP API.
- No sealed/live deployment claim: sensor-health semantics are
  implemented and tested, field behaviour is not.
