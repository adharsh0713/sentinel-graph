# Changelog

All notable changes to SentinelGraph. Format follows
[Keep a Changelog](https://keepachangelog.com/); no version has been tagged
yet, so entries are grouped by build phase with dates. Research entries
record negative results as well as wins — several "no promotion" verdicts
are load-bearing for the claims in `docs/model-card.md`.

**Retired numbers:** metrics produced before the ADR-0019 timestamp
correction (2026-12-16) were computed on scrambled ordering and must not be
quoted. Everything below that cites metrics uses the corrected ordering.

## [Unreleased] — Probabilistic GRU challenger, Stage 7 assessment (ADR-0076–0078)

### Added
- Probabilistic GRU challenger `probgru-ens5-v1`: observation-space
  transition distributions over the 49 schema, sampled free-running
  rollouts, risk readout trained on generated states, live
  provisional/revision/sensor-health pipeline, registry candidate
  identity with extended promotion gate, explicit-selection CLI
  (champion default unchanged).
- Stage 7 verdict **INCONCLUSIVE**, no promotion: no sealed partition
  exists for the frozen ADR-0077 gates; dev dynamics −1.5% vs ridge AR
  (validation −7.3%, gate ≥+5%), validation risk PR-AUC 0.160 vs
  matched LR 0.187 (pooled-dev +0.078 in-sample dominated). Champion
  `sentinelnet-ens5-v1` untouched. Reports:
  `docs/research/probabilistic_gru_experiment_report.md`,
  `docs/research/challenger_promotion_assessment.md`.

## [Unreleased] — Full-coverage retrain (ADR-0037)

### Added
- Full-coverage PCAP extraction completed (3,558/3,558 entries,
  coverage 1.0 all 8 days, ADR-0030) and locked-protocol retrains:
  GRU+host F1 0.757 / quiet 0.674 / onsets 1/5; SentinelNet F1 0.739 /
  quiet 0.623 / 1/5; temporal GNN F1 0.134 / 0/5 (full coverage did
  not rescue the GNN). No champion promotion; Evaluation view serves
  `reports/full_coverage_retrain.json`.

## [Unreleased] — Phase 6: model card and packaging docs

### Added
- `docs/model-card.md` — SentinelNet `sentinelnet-ens5-v1` card: data and
  corrected-timestamp split, per-day/quiet/onset/cross-dataset/calibration
  limits, intended and not-intended use, alert-budget threshold policy.
- `docs/release-checklist.md` — claims audit, tests, parity, backup, and
  go-live owner decisions.
- `docs/demo-walkthrough.md`, `docs/support-incident-guide.md`,
  `docs/pricing-packaging-draft.md` (draft, owner decisions pending),
  `docs/sales-one-pager.md`, and this changelog.

## 2026-12-16 — Phase 5: deployment and monitoring (ADR-0035)

### Added
- Production deployment package: non-root pinned Docker image, compose with
  optional Caddy TLS profile, systemd unit, fail-closed production config.
- Backup/restore script with SHA-256 manifest verification; restore drill
  verified locally.
- Operational monitoring: `/health/live`, `/health/ready`, `/ops/metrics`
  (request/latency/degraded/alert rates, shadow agreement), structured JSON
  logs, alert rules for 5xx, degraded rate, alert-rate drift, shadow
  disagreement.
- Complete deployment runbook (`docs/deployment.md`). No external deployment
  performed; go-live needs owner-chosen target, domain, tenants.

## 2026-12-16 — Phase 4: multi-tenancy, RBAC, TLS (ADR-0034)

### Added
- Multi-tenancy with per-tenant API keys (hashed at rest, shown once),
  roles viewer/operator/admin, per-tenant rate limits, daily forecast
  quotas, per-tenant audit logs.
- TLS serving (in-process cert/key or reverse proxy); console API-key entry
  with tenant/role chip and role-aware actions.
- Legacy `SENTINEL_API_TOKEN` retained as a single admin token; no-auth
  mode is explicitly labelled local demo, localhost only.

## 2026-12-16 — Phase 3: model registry, shadow, rollback (ADR-0033)

### Added
- Model registry (`models/registry.json`) versioning champion and
  challengers with artifact hashes, contracts, metrics, caveats; integrity
  verified on load.
- Gated promotion (integrity, contract, F1 and quiet-day at least champion,
  onsets reported), never automatic; audited rollback.
- Shadow scoring (`SENTINEL_SHADOW_MODEL=...`) observing forecast traffic
  without affecting forecasts or alerts; registry/shadow API endpoints,
  console Models panels, `scripts/model_registry.py` CLI.

## 2026-12-16 — Phase 2: live ingestion parity (ADR-0032)

### Added
- Live session API (`/live/start|ingest|replay|stop`, `/live/status`,
  `/live/forecast`) and console Live source with degraded indicator.
- Streaming 30 s state builder with packet/Zeek/CIC adapters producing both
  aggregate and host streams.
- Parity proof against predeclared criteria: flow path exact, host path
  exact in combined/scoped deployment, packet-only aggregate parity bounded
  by capture coverage.

## 2026-12-16 — Phase 1: champion promotion (ADR-0031)

### Changed
- Production champion is now SentinelNet −onset-weight 5-seed ensemble
  (`sentinelnet-ens5-v1`, ADR-0026), replacing LSTM-10: test F1 0.707,
  ROC-AUC 0.832, PR-AUC 0.833, quiet-day h1 F1 0.213, ECE 0.143, 16 alert
  episodes (4 false), onsets 0/5. Thresholds 0.388/0.403/0.433/0.452
  (validation FPR≤5%).
- Aggregate-only requests run degraded (host block train-mean imputed,
  mask 0, labelled in the response) instead of failing.
- Console shows champion chip and degraded indicator.

### Added
- Champion artifact `models/champion/` with manifest (hashes, feature
  contract, thresholds, metrics, caveats); rollback via
  `SENTINEL_MODEL=lstm`, tested in both modes.

## 2026-12-16 — Evidence programme (ADR-0020–0030)

### Research
- Own formulation SentinelNet (dual-stream delta-attention GRU) with
  ablations (ADR-0026): delta channels keep (quiet F1 halves without them),
  attention keeps for episode control, onset weighting dropped (no onset
  gain), dual stream keeps for operating point.
- GRU programme completed (ADR-0024): host ensemble, temporal resolutions
  5–60 s, capacity; host programme with group ablation, coverage
  sensitivity, GNN multi-seed (ADR-0025).
- Challenger batch 2 — ensembles, classical models, TCN (ADR-0022) and
  multi-seed LSTM-30 vs GRU-10 (ADR-0021): decision matrix recorded, no
  promotion from either.
- Quiet-attack host/packet features (ADR-0023): quiet signal moves, onsets
  stay 0/5, no promotion.
- Threshold-rule investigation (ADR-0020): both candidate rules failed
  predeclared criteria; validation FPR≤5% stands as an alert-budget policy,
  not a validated operating point.
- Coverage-feature retest (ADR-0027) and calibration-regime work
  (ADR-0028): neither adopted under predeclared criteria; raw probabilities
  stay, labelled with per-regime ECE.
- Cross-dataset validation on CIC-IDS2017 (ADR-0029): zero-shot operating
  point fails (FPR 17–27%); no generalisation claim.
- Full-coverage PCAP extract-process-discard streaming built and running
  (ADR-0030), resumable with per-entry retry; results pending, any
  challenger enters through the registry gate.

### Fixed
- CSE-CIC-IDS2018 12-hour-clock timestamps corrected (01–07 → 13–19 AST)
  and everything retrained on the corrected ordering (ADR-0019). Earlier
  headline metrics retired.

## 2026-12-15 — Host graph, console, foundations (ADR-0001–0018)

### Added
- All 10 dataset days with chronological 5/2/3 day-level split and chunked
  low-memory pipeline; locked evaluation protocol (persistence baseline,
  onset subset, per-day results).
- Single-surface console (earth palette, light/dark, no scenario/demo
  modes, ADR-0010) with replay streaming and Evaluation panels
  (calibration, challengers).
- PCAP host-graph pipeline: range extraction, bounded-memory streaming
  graph builder, host-graph dataset (8 days, 32 nodes), temporal GNN
  benchmark — subset gate not passed (ADR-0017/0018).
- R1 calibration/lead-time evaluation (ADR-0013); R2 attack-family
  classifier with MITRE candidate-plus-abstention (negative result,
  ADR-0014); GRU challenger and sequence-length ablation (ADR-0015).
- Backend security baseline, pinned requirements, ADR log, application
  plan, frontend spec, MIT licence.

### Removed
- Duplicate repo copy, legacy dashboard, and dead inference path.

## 2026-11-13

- First commit.
