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
  flow grace period (default 180s, the flow idle/active timeout bound), or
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

## Results (2026-12-16, reports/live_parity.json)

Replay day Thursday-15-02-2018, 1,144 offline states, champion risk on
114 rolling windows. Verdicts against the predeclared criteria:

- **Flow-record path: risk PASS, exactness marginal FAIL.** All 24
  features r >= 0.99998; 22/24 exactly equal. byte/packet-rate means
  differ by rel. MAE 0.22-0.23% (criterion 0.1%): the offline chunked
  merge weights chunk means by total flow count while chunk means skip
  NaN (inf) rates, a small offline approximation. Live computes the
  mathematically exact finite mean. Risk |delta| median 0.00010,
  p95 0.00036. Classified: offline semantic gap, not a builder bug;
  fixing the offline merge would change training artifacts and needs
  its own retrain decision.
- **Packet path, host features: exact except coverage_ratio.**
  23/24 features r = 1.000 (builder replicates offline semantics).
  coverage_ratio r = 0.147 because its denominator is the aggregate
  total_packets_sum: subset-packet aggregate (~11% of full traffic)
  vs full flow-CSV denominator in training. Risk delta host-only
  median 0.008, p95 0.019 (PASS).
- **Combined deployment arm: PASS.** Aggregate from flow records
  (full coverage) + host from subset packets: host min r ~1.000,
  risk |delta| median 0.00001, p95 0.00007. This is the scoped-host
  deployment configuration (`host_scope_cidrs`): full aggregate,
  host stream scoped to a host set comparable to training captures.
- **Packet-only aggregate: FAIL, coverage gap.** Median feature
  r = 0.072, 1/24 >= 0.80; risk |delta| median 0.216. The subset
  captures see ~11% of packets and a different flow population
  (short/incomplete flows; syn_rate mean 0.18 vs 0.016 full). This is
  not a builder defect: with full-interface capture the aggregate
  population matches training. It closes with full-coverage capture
  (ADR-0030 streaming) and must be re-proven there. Until then,
  packet-only live forecasts on subset captures are not parity-proven
  and the console/API label the source accordingly.
- **Train/serve skew warning:** champion host features were trained
  on subset captures. Full-capture host features (distinct hosts,
  edges, coverage_ratio ~1 vs training mean 0.17) shift distribution.
  Mitigations: scoped host stream (implemented) or retrain at full
  coverage when ADR-0030 completes; either needs a gate evaluation.

Bugs found and fixed during parity: CIC flag counts are presence
indicators (<=1/flow), CIC flow duration capped at 120s (active
timeout), NaN rates must stay NaN, out-of-order bins before first
emission, float64 aggregate accumulation.

## Shipped

`src/pipeline/live_ingestion.py` (builder + CIC/Zeek/pcap adapters),
live session API (`/live/start|ingest|replay|status|forecast|stop`,
auth/rate-limit/audit), console Live source with real status and
degraded indicator, 9 new tests (suite 31/31).

## Remaining for real-network deployment

Capture privileges / mirror port, packet bridge into the ingest API
(or in-process libpcap), internal CIDR configuration per network,
full-coverage parity re-proof, host-scope vs full-coverage retrain
decision. Phase 3 (registry/shadow/rollback) can proceed: champion
contract and live feature contract are both frozen and versioned.
