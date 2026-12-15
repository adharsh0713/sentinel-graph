# ADR-0011: Champion model in production; explainability and MITRE with evidence

Date: 2026-12-15
Status: Accepted

## Context
Research evaluates many models (LSTM today; GRU/RNN, host-graph GNN, latent
world model planned). A product cannot show five competing forecasts.
Separately, MITRE mapping was removed from live output because binary flow
labels give no tactic ground truth, and hardcoded technique labels in the
old scenario mode were theatre. The owner wants MITRE back — done properly.

## Decision
- Research layer benchmarks all candidates under one locked protocol
  (day-level splits, persistence baseline, onset subset, FPR-capped
  thresholds, per-day reporting). Results are visible in the Evaluation view.
- Production runs one champion model. Challengers run in shadow; promotion
  requires beating the champion on the locked protocol, recorded in the
  model registry with training manifest and metrics.
- Every forecast is explainable by construction: contributing features with
  direction, change versus previous window, calibrated confidence,
  data-quality flags, model/version/threshold provenance, audit-log entry.
- MITRE ATT&CK returns via an attack-family classifier plus behaviour
  rules. Each mapping carries confidence and observed evidence; the system
  abstains ("unassigned") when evidence is weak. Per-technique precision is
  evaluated against dataset family labels before the feature is claimed.
- Live, recorded, and labelled test data are equal citizens through one
  state builder; test mode scores against ground truth.
- Host/IP graph visualisation with attack progression ships only if the
  GNN earns champion or a defined complementary role; otherwise it remains
  a research view.

## Alternatives considered
- Ensemble/average of all models in production: unaccountable, hides which
  model was wrong.
- Rule-only MITRE labels without evaluation: repeats the scenario-mode sin.

## Consequences
More backend surface (registry, shadow serving, audit) — accepted as the
cost of a sellable, trustworthy product. Full plan: docs/application-plan.md.
