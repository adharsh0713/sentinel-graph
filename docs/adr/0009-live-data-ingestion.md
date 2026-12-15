# ADR-0009: Live-data ingestion path

Date: 2026-12-15
Status: Proposed (open)

## Context
Today the only real input is a prepared 10x24 state CSV uploaded by hand.
"Works for live data" means turning real traffic into the same 30-second
state representation continuously: flows -> 24 aggregate features -> rolling
10-state window -> forecast every 30s. The feature contract (ADR-0003) is
the fixed point; everything upstream of it is open.

## Options to evaluate
1. Flow exporter (e.g. softflowd/nProbe-style NetFlow/IPFIX) + collector that
   aggregates into states. Closest to CICFlowMeter semantics; needs a
   mapping proof that live features match training features.
2. Zeek conn.log / Suricata EVE flow records as the flow source. Rich,
   identity-preserving (enables the future host graph), but feature
   definitions differ from CICFlowMeter and must be reconciled.
3. Packet capture + CICFlowMeter (or a reimplementation) on a mirrored
   interface. Most faithful to training data; heaviest to run, most
   sensitive operationally and legally.
4. Replay/streaming simulator first: stream held-out day files through the
   live path at accelerated rate to prove the pipeline before touching a
   real interface.

## Decision
Not yet. Direction to be decided with the owner after the as-is run-through
and the 10-day holdout/retrain. Whatever is chosen must prove feature parity
with training (same 24 features, same aggregation, same empty-window policy)
and include security design: auth, rate limits, input validation, safe
checkpoint loading, audit log of forecasts.

## Consequences
Until this lands, claims stay scoped: offline forecasting on prepared
states, demonstrated live only via upload/replay.
