# SentinelGraph — Application Plan (revised 2026-12-15)

Supersedes the demo-first framing. The 8-month research plan remains the
research engine; this document defines the sellable application around it.

## Positioning

**The attack-forecasting layer that sits beside your IDS/SIEM.**
Your IDS tells you that you are under attack. SentinelGraph estimates
sustained attack risk over the next 30-300 seconds, shows its driver
evidence, and returns a MITRE candidate with abstention — with an audit
trail for every alert. (Corrected 2026-12-22, ADR-0055: onset early
warning is not demonstrated; onset counts are consistent with chance.)

Not a SIEM replacement. Not another detection dashboard. The wedge is
*sustained-risk forecasting with evidence*.

## USPs (each must be demonstrable in the product, not just claimed)

1. **Lead time, measured.** Every alert carries how early it fired versus
   confirmed onset in evaluation; lead-time distribution is a product
   metric, not a slide claim. (Requires lead-time evaluation — Phase R1.)
2. **False-alarm budget.** Thresholds are chosen under an explicit FPR cap
   and the realised FPR is shown live. SOCs buy alert quality, not F1.
3. **No black box.** Every forecast ships with: top contributing features
   and their direction, what changed versus the previous window, calibrated
   confidence, data-quality flags, and the exact model/version/threshold
   that produced it. An analyst can reproduce any alert from the audit log.
4. **MITRE ATT&CK with evidence.** Technique mapping is produced by an
   attack-family classifier + behaviour rules, each with confidence and the
   observed signals behind it — never a hardcoded label. When evidence is
   weak, the product says "unassigned" and shows why. (Phase R2.)
5. **Champion-model governance.** Research benchmarks every candidate
   (LSTM, GRU/RNN, GNN, world model, classical baselines) under one protocol
   — persistence baseline, onset subset, per-day, FPR-capped. Production
   runs exactly one champion; challengers run in shadow and must beat the
   champion on the locked protocol to be promoted. The benchmark evidence
   is visible in-product (Evaluation view).
6. **Three data realities, one pipeline.** Live capture/flow, recorded
   PCAP/flow replay, and labelled test data all enter the same state
   builder. Test mode scores forecasts against ground truth so a buyer can
   validate on their own captures before trusting live alerts.
7. **On-prem / private by default.** Traffic data never has to leave the
   network; single-command local deployment, no cloud dependency.
8. **Attack progression, when the graph earns it.** If the host-graph GNN
   beats the champion on the locked protocol, the console shows IP/host
   nodes, edge formation, and per-host risk propagation over time. If it
   does not beat the champion, the graph stays a research view — we do not
   ship theatre. (Decision gate, Phase R3.)

## Architecture

```
Sources                Ingestion              State            Models              Serving
─────────              ─────────              ─────            ──────              ───────
Live capture (PCAP) ─┐
Flow exporter ───────┼─► parser + feature ──► 30s states ──►  champion model ──►  forecast API
Recorded PCAP/flow ──┤   parity checks        rolling 10      challengers        console
Labelled test data ──┘   data-quality flags   window          (shadow)           alerts/webhooks
                                                              attack-family      audit log
                                                              + MITRE evidence
```

- Feature parity is a tested contract: live/recorded features must match
  training features exactly, or the source is flagged, not silently used.
- Model registry: versioned checkpoints, training data manifest, metrics,
  promotion record. Rollback is one action.
- Security: auth + RBAC, rate/size limits, safe checkpoint loading
  (weights_only), no internal error leakage, signed audit log of forecasts
  and operator actions, secrets out of the repo.

## Frontend (single console, ADR-0010)

Views: **Forecast** (risk timeline per horizon vs threshold, intensity,
alert state, explanation panel, MITRE evidence), **Hosts** (graph +
progression, gated on GNN value), **Incidents** (alert timeline, lead time,
analyst verdicts), **Evaluation** (benchmarks: every model, persistence,
onset, per-day, holdout; test-data scoring), **Models** (champion/
challengers, promotion), **Sources** (live/recorded/test, health, parity).
Source switcher is global; the screen never changes shape by mode.

Design language: dark SOC console, dense but calm, Manrope + mono numerals,
one accent for risk, no gradients, no 3D. Design options approved by owner
before build.

## Research phases feeding the product

- R1 Calibration + lead-time evaluation (makes USP 1/2/3 real).
- R2 Attack-family classification + MITRE evidence mapping (USP 4).
  Ground truth: dataset attack labels per family; mapping table reviewed
  against ATT&CK; report per-technique precision, abstain when unsure.
- R3 PCAP pipeline + host graph + temporal GNN vs champion (USP 8 gate).
- R4 GRU/RNN and latent world-model challengers under the same protocol.
- R5 Cross-dataset validation (second dataset) before any generalisation
  claim in sales material.

## Build phases

1. Verification lock: 10-day holdout + 5/2/3 retrain, canonical metrics.
2. Cleanup + reproducibility (backup kept), fresh-clone green.
3. Backend/security + model registry + audit log.
4. Replay/recorded streaming, then live ingestion with parity tests.
5. Frontend console against the real API.
6. R1–R5 research, each landing behind the champion gate.

## Claims discipline

Every number in the product and in sales material traces to a metrics file
and a split. Persistence and onset results are shown next to headline
metrics. If a capability is research-stage, the UI labels it as such.

## Best-model programme (owner goal, 2026-12-15)

Find the best of LSTM / GRU / GNN under the locked protocol, then try an
own formulation/model to beat it; if it does not beat the best, ship the
best. Sequence-length ablation (5/10/20/30 steps) is part of the search.
Own-formulation ideas logged: onset-weighted loss, delta/change features,
attention pooling over states, multi-scale horizons. GNN benchmark waits
for the host-identity data pipeline (R3); prototype/design only until then.
No champion promotion without owner approval.
