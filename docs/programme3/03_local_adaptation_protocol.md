# Programme 3 Phase 1 — local-adaptation protocol (R5)

Purpose: measure labelled local data required for a useful operating
point in a new environment. Ranking transfer and operating-point
transfer are reported separately; no fixed threshold is claimed to transfer.

## Separation of roles (disjoint, chronological)

1. Model fitting: frozen before adaptation; no refit in primary protocol.
2. Calibration (optional arm): fitted only on adaptation days.
3. Threshold selection: only on adaptation days, fixed criterion below.
4. Final evaluation: later days only, never used for 1-3.

Adaptation days strictly precede evaluation days in the same environment.
Same records never serve adaptation and evaluation.

## Frozen elements

Model + preprocessing + feature schema + score definition frozen and
hashed before adaptation data is accessed. Allowed to change, by arm:
(a) threshold only (primary), (b) threshold + monotone calibration
(Platt/isotonic, predeclared), (c) model update (separate arm, labelled
fine-tuning, not adaptation). Nothing else.

## Budgets and criterion

Labelled adaptation budgets: 0, 1, 2, 3, 5 days (where data permits;
0 = zero-shot operating point as-is). Threshold criterion fixed in
advance: highest recall subject to false alarms <=1 per benign hour on
adaptation days (product requirement: an analyst-actionable alert rate;
if unattainable, report unattainable, do not relax post hoc).
Minimum acceptable operating point: recall >=0.50 at <=1 false
alarm/benign hour on evaluation days. Derived from SIH/product utility,
not from observed test performance.

## Reporting (per budget, per environment)

Ranking: PR-AUC, ROC-AUC. Operating point: recall, precision, FPR,
alert rate, false alarms per benign hour. Calibration where justified:
Brier, ECE (only with calibration arm; raw scores are not probabilities).
Adaptation days required to first reach minimum operating point.
Uncertainty: day/campaign-clustered bootstrap CIs; per-day and
per-family tables; seed stability where model is stochastic.

## Data sufficiency

Existing surfaces cannot execute this protocol confirmatorily: CSE has
no benign day and family-confounded days; CIDDS-001/CIC-IDS2017/
CIC-DDoS2019 are exposed. Required additional data: one new environment
with >=5 labelled adaptation-eligible days followed by >=5 later
evaluation days, benign periods in both, documented families/campaigns,
frozen before access. Until then this protocol is specified, not run;
any run on exposed data is exploratory and labelled so.
