# Architecture Decision Records (ADRs)

Every important decision in SentinelGraph gets a short record here: what we
decided, why, what we rejected, and what it costs us. Research decisions
(evaluation protocol, splits, thresholds) count as architecture here — they
are what make the numbers defensible.

Rules:
- One decision per file, numbered, never renumbered.
- Status is one of: Proposed / Accepted / Superseded by ADR-XXXX / Deprecated.
- A decision that changes gets a new ADR that supersedes the old one; the old
  file stays, with its status updated. History is not rewritten.
- Record the decision when it is made, including "we decided not to decide
  yet" for open questions that affect the build.
- Evidence over opinion: link the report, metric, or experiment behind it.

## Index

| ADR | Title | Status |
|---|---|---|
| [0001](0001-forecasting-not-detection.md) | Forecast future attack risk, do not just detect current attacks | Accepted |
| [0002](0002-day-level-splits-and-ten-days.md) | Day-level splits; 8 days first, then holdout + 10-day 5/2/3 | Accepted |
| [0003](0003-state-representation-10x24.md) | 30-second states, 10x24 aggregate features, no IP/port/label | Accepted |
| [0004](0004-multi-horizon-lstm-and-thresholds.md) | Multi-horizon LSTM, separate heads, validation FPR-capped thresholds | Accepted |
| [0005](0005-scenario-mode-is-illustrative.md) | Scenario Mode is illustrative; Live Mode is real inference only | Superseded by 0010 |
| [0006](0006-local-only-stdlib-api.md) | Local-only stdlib API server (current state, under review) | Accepted, under review |
| [0007](0007-chunked-ingestion-and-reproducibility.md) | Chunked low-memory ingestion and reproducible setup | Accepted |
| [0008](0008-frontend-redo.md) | Redo the frontend from scratch | Proposed |
| [0009](0009-live-data-ingestion.md) | Live-data ingestion path | Proposed (open) |
| [0010](0010-single-surface-no-modes.md) | One surface, no modes — sources feed one pipeline | Accepted |
| [0011](0011-champion-model-explainability-mitre.md) | Champion model; explainability and MITRE with evidence | Accepted |
| [0012](0012-backend-security-baseline.md) | Backend security baseline | Accepted |
| [0013](0013-calibration-leadtime-findings.md) | Calibration and lead-time findings (R1) | Accepted |
| [0014](0014-r2-family-mitre-negative-result.md) | R2 family classifier + MITRE abstention | Accepted |
| [0015](0015-gru-and-sequence-length-ablation.md) | GRU + sequence-length ablation (scrambled grid, superseded by 0019) | Superseded |
| [0016](0016-pcap-sample-host-graph-prototype.md) | PCAP sample + host-graph prototype | Accepted |
| [0017](0017-host-graph-dataset-subset.md) | Host-graph dataset subset | Accepted |
| [0018](0018-gnn-subset-gate-verdict.md) | GNN subset gate verdict | Accepted |
| [0019](0019-timestamp-ordering-fix-and-retrain.md) | 12-hour timestamp ordering fix + full retrain | Accepted |
| [0020](0020-threshold-rule-investigation.md) | Threshold-rule investigation: both failures, no defensible rule yet | Accepted |
| [0021](0021-multi-seed-lstm30-gru10.md) | Multi-seed LSTM-30 vs GRU-10: ranking vs stability | Accepted |
| [0022](0022-challenger-batch2-ensembles-classical-tcn.md) | Challenger batch 2 — ensembles, classical, TCN | Accepted |
| [0023](0023-quiet-host-packet-features.md) | Quiet-attack host/packet features — quiet moves, onsets don't | Accepted |
| [0014](0014-r2-family-mitre-negative-result.md) | R2 family classifier — negative result, MITRE assignment off | Accepted |
| [0015](0015-gru-and-sequence-length-ablation.md) | GRU challenger and sequence-length ablation | Accepted |
| [0016](0016-pcap-sample-host-graph-prototype.md) | PCAP sample extraction and host-graph prototype | Accepted |
| [0024](0024-gru-programme-verdict.md) | GRU programme: ensemble, temporal resolution, capacity | Accepted |
| [0025](0025-host-programme.md) | Host programme: ablation, coverage, GNN multi-seed | Accepted |
| [0026](0026-own-formulation-sentinelnet.md) | Own formulation: SentinelNet dual-stream delta-attention | Accepted |
| [0027](0027-coverage-feature-retest-predeclared.md) | Coverage-feature ablation retest, predeclared | Accepted |
| [0028](0028-calibration-regime-predeclared.md) | Calibration regime work, predeclared | Accepted |
| [0029](0029-cross-dataset-r5.md) | R5 cross-dataset validation on CIC-IDS2017 | Accepted |
| [0030](0030-full-coverage-streaming.md) | Full-coverage host/GNN streaming extraction | Completed |
| [0031](0031-champion-promotion-sentinelnet.md) | Champion promotion — SentinelNet ensemble | Accepted |
| [0032](0032-live-ingestion-parity.md) | Live ingestion architecture + predeclared parity criteria | Accepted |
| [0033](0033-model-registry-shadow-rollback.md) | Model registry, shadow serving, gated promotion/rollback | Accepted |
| [0034](0034-rbac-tls-multitenancy.md) | RBAC, TLS, multi-tenancy | Accepted |

## Template

```markdown
# ADR-XXXX: Title

Date: YYYY-MM-DD
Status: Proposed | Accepted | Superseded by ADR-XXXX

## Context
What problem or question forced this decision? What constraints apply?

## Decision
What we chose, stated plainly.

## Alternatives considered
What else was on the table, and why it lost.

## Consequences
What this makes easier, what it makes harder, what we now owe.
```

| [0035](0035-deployment-monitoring.md) | Deployment package and monitoring (Phase 5) | Accepted |
| [0036](0036-docs-packaging-claims-discipline.md) | Documentation, packaging, claims discipline (Phase 6) | Accepted |
| [0037](0037-full-coverage-retrain-results.md) | Full-coverage retrain results — host features win, GNN does not | Accepted |
| [0038](0038-packet-level-features-w1-predeclared.md) | Phase W1 packet-level features — definitions predeclared | Accepted |
| [0039](0039-world-model-w2-predeclared.md) | Phase W2 world model — architecture and evaluation predeclared | Accepted |
| [0040](0040-world-model-w2-results.md) | Phase W2 world-model results — partial/negative, dynamics criterion failed | Accepted |
| [0041](0041-world-model-v2-predeclared.md) | World model v2 — revised design predeclared, train when W1 lands | Accepted |
| [0042](0042-packet-feature-w1-results.md) | Phase W1 packet-feature results — packet block does not help | Accepted |
| [0043](0043-world-model-v2-results.md) | World model v2 results — dynamics criterion failed again, F1 improved | Accepted |
| [0058](0058-lofo-operating-curve-protocol-correction-predeclared.md) | Protocol correction + decisive V6-shrunk LOFO operating-curve run predeclared | Accepted |
| [0059](0059-lofo-operating-curve-results.md) | V6-shrunk LOFO operating-curve results — fail, calibration branch, DANN not triggered | Accepted |
| [0060](0060-crossfit-threshold-calibration-predeclared.md) | Cross-fit threshold calibration predeclared (gap-to-oracle bar, DANN parked) | Accepted |
| [0061](0061-crossfit-threshold-calibration-results.md) | Cross-fit threshold calibration results (saturation fixed BF/DoS, DDoS family shift, leakage audit clean) | Accepted |
| [0062](0062-stage-monotonicity-reframe-predeclared.md) | Stage monotonicity reframe predeclared | Accepted |
| [0063](0063-stage-monotonicity-results.md) | Stage monotonicity results — progression consistent, boundary crossings only | Accepted |
| [0064](0064-precursor-existence-w0-predeclared.md) | Precursor existence W0 predeclared | Accepted |
| [0065](0065-precursor-existence-w0-results.md) | Precursor existence W0 results — negative, placebo-invalidated, W1 not run | Accepted |
| [0066](0066-stage-progression-forecast-predeclared.md) | Stage progression forecast W2 predeclared | Accepted |
| [0067](0067-stage-progression-forecast-results.md) | Stage progression forecast results — negative, consistency-only retained | Accepted |
| [0068](0068-ddos-external-w3-predeclared.md) | External DDoS W3 predeclared | Accepted |
| [0069](0069-ddos-external-w3-results.md) | External DDoS results — weak ranking transfer, operating point dead, DANN bounded negative | Accepted |
| [0070](0070-cross-dataset-w4-predeclared.md) | Cross-dataset W4 predeclared | Accepted |
| [0071](0071-cross-dataset-w4-results.md) | Cross-dataset results — asymmetric transfer, fine-tune curve | Accepted |
| [0072](0072-calibration-adaptive-transfer-predeclared.md) | Adaptive calibration transfer W5 predeclared | Accepted |
| [0073](0073-calibration-adaptive-transfer-results.md) | Adaptive calibration results — FAIL, not transferable without local labels | Accepted |
| [0074](0074-final-test-run-predeclared.md) | Final test run predeclared — claims locked, nothing branches on outcome | Accepted |
| [0075](0075-final-test-run-results.md) | Final test run results — serving recipe reported once, champion unchanged, no promotion | Accepted |
| [0076](0076-probabilistic-gru-challenger-decision.md) | Probabilistic GRU challenger decision — one challenger, as an amendment, champion untouched | Accepted |
| [0077](0077-probabilistic-gru-protocol-amendment.md) | Probabilistic GRU protocol amendment — architecture/schema/config/comparators/gates frozen before sealed access | Accepted |
| [0078](0078-probabilistic-gru-stage7-assessment.md) | Probabilistic GRU Stage 7 assessment — INCONCLUSIVE, no promotion, champion untouched | Accepted |
| [0079](0079-packet-stage2-ablations-predeclared.md) | Packet Stage 2 ablations predeclared | Accepted |
| [0080](0080-packet-architecture-no-packet-stream.md) | Packet architecture selection — no packet stream | Accepted |
| [0081](0081-residual-transition-risk-stages45-predeclared.md) | Stages 4+5 predeclared — ridge-anchored residual transition + generated-state risk | Accepted |
| [0082](0082-residual-transition-risk-stages45-results.md) | Stages 4+5 results — residual dynamics pass dev gate, risk ties LR490, packet bound tightened | Accepted |
| [0083](0083-fresh-confirmation-cidds001-predeclared.md) | Stages 6+7 predeclared — fresh confirmation on CIDDS-001, V2 form frozen | Accepted |
| [0084](0084-fresh-confirmation-cidds001-results.md) | Stages 6+7 results — fresh CIDDS-001: dynamics PASS, risk FAIL, packet bound stands, reliability PASS | Accepted |
| [0085](0085-temporary-pcap-artifact-remediation.md) | Temporary PCAP artifact remediation — 267 orphaned _tmp_*.pcap (70.922 GiB) inventoried and deleted, derived artifacts unchanged | Accepted |
