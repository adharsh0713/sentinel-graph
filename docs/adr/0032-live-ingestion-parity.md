# ADR-0032: Live ingestion architecture and feature-parity criteria

Date: 2026-12-16
Status: Accepted (architecture + predeclared parity criteria; results appended
after evaluation, criteria fixed before measuring)

## Decision (resolves ADR-0009)

Primary: **in-process packet ingestion** — dpkt/manual pcap parser (existing
`host_graph.iter_packets`) feeding a streaming 30s state builder that
reconstructs bidirectional flows for the aggregate 24 and computes the host
24 + coverage mask from the same packets. One capture, both streams, no
degraded mode.

Second source: **Zeek conn.log adapter** mapping conn records to the same
normalised flow-record contract (identity-preserving, so host features are
approximated from flow endpoints; flag counts approximated from `history`).

Compatibility source: **CICFlowMeter CSV adapter** mapping processed-CSV rows
to the same contract (exact aggregate semantics; host stream absent unless
paired with packets, so forecasts are labelled degraded).

Rejected as primary: NetFlow/IPFIX exporter + collector (extra moving parts,
sampled flows break host features, flag semantics lost); external
CICFlowMeter process (Java dependency, batch orientation, no host stream);
Suricata EVE (viable later as another flow adapter, not needed now).

## Streaming semantics (contract)

- Internal time is **epoch seconds (UTC)**; 30s bins are epoch-aligned.
  No local-time or 12-hour-clock arithmetic anywhere in the live path
  (ADR-0019 bug class excluded by construction). Adapters that read naive
  timestamps must declare their timezone; the CIC adapter declares AST
  (UTC-4) and applies the ADR-0019 12-hour correction explicitly.
- A flow belongs to the bin containing its **start** timestamp, matching
  offline aggregation. A state is emitted when the watermark
  (max observed ts − allowed lateness, default 5s) passes bin end plus the
  flow grace period (default 120s, the flow idle/active timeout bound), or
  on explicit flush. Live forecasts therefore lag real time by
  lateness + grace; that lag is reported in session status, never hidden.
- Late packets/flows for already-emitted bins are counted
  (`dropped_late`) and dropped; emitted states never mutate.
- Empty bins between first and last activity are explicit zero-traffic
  states, same as offline. Bins are emitted contiguously.
- Bounded memory: open-flow table capped (oldest force-closed, counted);
  seen-host/edge sets capped with FIFO eviction (novelty counts may
  over-count after eviction; evictions counted and reported); rolling
  window keeps only the last 10 states. All caps configurable.
- Host identity: internal = configured CIDRs (default 172.31.0.0/16, the
  training network). External peers collapse to one supernode for edge
  counting, matching offline host-graph semantics.

## Predeclared parity criteria (fixed before evaluation)

Replay: one recorded day (Thursday-15-02-2018, train) through the live
builder vs the offline pipeline artifacts (states parquet + host feature
.npy), plus champion forecast risk on rolling windows.

1. **Flow-record path** (CIC CSV adapter, same records as offline):
   per aggregate feature Pearson r ≥ 0.999 and relative MAE ≤ 0.1%;
   forecast risk |Δ| median ≤ 0.001, p95 ≤ 0.01. (Exactness expected;
   anything less is a builder bug.)
2. **Packet path, host features** (same subset pcaps as offline):
   per host feature r ≥ 0.99; forecast risk |Δ| median ≤ 0.01, p95 ≤ 0.05.
3. **Packet path, aggregate features** (flow reconstruction vs
   CICFlowMeter): median per-feature r ≥ 0.90 and ≥18/24 features
   r ≥ 0.80; forecast risk |Δ| median ≤ 0.05, p95 ≤ 0.15.
   Known semantic gaps expected: CICFlowMeter flow timeout/splitting,
   packet-length definition, subset-capture coverage (aggregate offline
   comes from full flow CSV, packet replay sees only subset hosts).
4. Any feature failing its criterion is named, with cause classified as
   builder bug (fix), semantic gap (document + bound), or coverage gap
   (document; closes with full-coverage capture, ADR-0030).

## Results

(Appended after evaluation; criteria above unchanged.)
