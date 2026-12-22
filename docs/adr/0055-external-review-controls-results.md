# ADR-0055: External-review controls — results

Date: 2026-12-22
Status: Accepted (results of ADR-0054 predeclared controls; no promotion)

Reports: `reports/dynamics_controls.json`,
`reports/onset_chance_test.json`,
`reports/logistic_regression_benchmark.json`. Scripts of the
same names in `scripts/`. Tests 100/100.

## 1. Dynamics controls: claim stands at full strength, with quiet cost

Transition-subset MAE, compact 23-dim state, identical windows
(n=743/798/842/768 at steps 1/2/4/10). Reproduction of v4/v5
report numbers exact (max diff 7.7e-08).

| Step | v4 | v5 | Persist | Damped | Train mean | Time-of-day | Ridge AR |
|---|---|---|---|---|---|---|---|
| 1 | 0.466 | 0.469 | 0.544 | 0.531 | 0.747 | 0.710 | 0.496 |
| 2 | 0.494 | 0.494 | 0.589 | 0.569 | 0.748 | 0.725 | 0.540 |
| 4 | 0.517 | 0.514 | 0.613 | 0.600 | 0.744 | 0.716 | 0.571 |
| 10 | 0.583 | 0.575 | 0.688 | 0.661 | 0.782 | 0.734 | 0.644 |

Ridge autoregression (train-only, alpha=1.0 fixed a priori) is
the strongest control; v4/v5 beat it by 0.027-0.057 at steps
1/2/4. Train-mean and time-of-day (30-min bins, train only)
lose by wide margins, so the transition win is not mean
reversion or diurnal pattern in disguise. Per ADR-0054 rule the
dynamics claim stands: transition dynamics learned beyond
copying, mean reversion, climatology and linear autoregression.

Quiet-step cost, which must accompany the claim: v4 quiet MAE
is +10.3%/+14.2%/+26.0%/+29.0% worse than persistence at steps
1/2/4/10; v5 +7.3%/+9.8%/+19.3%/+21.3%. Overall MAE still
fails at steps 4/10. Dynamics are learned where state changes;
on quiet steps learned deltas remain a noise tax.

Code verification: transition taus and damped k are
validation-only in code (`scripts/world_model_v3.py`
transition_taus/damped_k, reused by v4/v5); standardisation
train-only; v5 shrinkage alphas validation-only. Compact-state
selection is NOT independently auditable from repo code:
COMPACT_IDX is a hardcoded constant and no selection script
exists; that claim rests on ADR-0044's predeclared criteria and
train/validation statistics stated there. Recorded plainly.

## 2. Onset chance test: no early-warning evidence, any model

20,000 simulations per null (random episode placement and
periodic alarms, matched per day on raw episode count and total
alert windows; onset = h1 alert on exactly the window
forecasting the first attack state; 5 test onsets). Expected
onsets by chance meet or exceed observed in every row:
champion 0/5 (expected 0.58/0.78), GRU+host 1/5 old (1.30/1.22)
and 2/5 fixed 0.5 (2.05/1.98, p=0.70/0.74), SentinelNet 1/5
and 2/5 (p=0.79/0.75), blend 1/5 (expected 1.70, p=0.92),
world model v2/v5 1/5, logistic regression 1/5 old and 4/5
fixed 0.5 (expected 2.96/2.97, p=0.31/0.14; it alerts on 61%
of windows). No row meets p<0.05 vs both nulls. 1/5 and 2/5
are not improvements over 0/5; they are what the alert budget
buys by chance. Sustained-risk language stands; early warning
is not demonstrated.

## 3. Multiple-testing disclosure

Roughly 69 distinct model/configurations, and over 130
configurations including threshold-rule (51), calibration (12)
and operating-point (7) variants, were evaluated on the same
test days 28 Feb-2 Mar, seeds collapsed; pre-correction
scrambled-grid evaluations excluded, so the historical count
is higher. Disclosure text added to README and model card:
winner scores on reused test data are upper-bound same-test
comparisons (0.757 vs 0.707, blend 0.794 included); confirming
gaps requires a fresh holdout. No correction factor fabricated.

## 4. Brief gaps

- Logistic regression, current protocol (5/2/3, corrected 30s
  grid, aggregate+host full coverage, 10-state history
  flattened, scaler train-only): F1 0.742 at validation
  FPR<=5% (per-day h1 0.755/0.641/0.787), F1 0.675 at fixed
  0.5 (per-day 0.601/0.558/0.830), ROC 0.873, quiet 0.698/0.580.
  Comparable to SentinelNet full 0.739 under old protocol;
  sequence models' edge is ranking (ROC 0.903-0.914) and
  episode economy, not a large F1 gap. Scores saturate
  (thresholds 0.995-0.999, ECE 0.312).
- Explainability: exists = per-horizon top-5 gradient-times-input
  driver magnitudes (unsigned) in API/console, MITRE candidate
  evidence (3 feature names) with abstention, provenance and
  audit log. Does not exist: signed direction, change vs
  previous window (docs claiming it corrected), exposed
  attention weights, SHAP or any second attribution method,
  global champion importance, per-forecast calibration context.
- MITRE progression: not achieved. Candidate + abstention only;
  chronological split is family-disjoint, test families unseen,
  family precision/recall 0 on test (ADR-0014).
- Time step: one step = 30s state; 10-state history = 5 min;
  horizons 30/60/120/300s = steps 1/2/4/10. "Hourly state"
  wording existed only in the problem-statement doc; fixed.
  Repo docs had no wrong hourly-state claim.

## Consequences

Lead claim, updated: host behaviour features improved
sustained-risk forecasting; world-model transition dynamics
are demonstrated against persistence, damped persistence,
train-mean, time-of-day and linear-AR controls on transition
steps, at a quantified quiet-step cost; early warning is not
demonstrated and onset counts are consistent with chance.
Promotion table unchanged (ADR-0053); owner decides. No
promotion made here.
