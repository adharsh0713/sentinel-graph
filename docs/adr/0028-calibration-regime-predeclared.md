# ADR-0028: Calibration regime work — predeclared criteria

Date: 2026-12-16
Status: Predeclared before evaluation

## Question

Host-arm ensembles (GRU+host, SentinelNet) have ECE 0.14–0.15 vs
aggregate GRU 0.037. Is miscalibration regime-specific (quiet vs loud
days, prevalence shift), and can recalibration fitted without test
data fix it?

## Method (declared before evaluation)

Cached 5-seed ensemble scores from ADR-0027 arms (full host block).
Per-regime ECE/Brier/log-loss: each val/test day separately, quiet
test days (28 Feb, 1 Mar) vs loud (2 Mar), per horizon and mean.

Recalibrators, per horizon: temperature scaling, Platt (logistic),
isotonic regression. Fitted on (a) validation only, (b) train+val
pooled. Caveat declared: train scores are in-sample for the ensemble
members, so pooled fitting is expected to be optimistic; it is
included because deployment recalibration would use recent labelled
data the model may have seen in training, and the size of the
optimism is itself a finding. No test data in any fit.

After recalibration, thresholds are re-chosen on recalibrated
validation scores at FPR≤5% (same alert-budget rule), then test
F1/FPR/episodes evaluated once.

## Adoption criteria

Recommend a recalibrator for the champion path only if, for BOTH
models: mean test ECE improves by ≥0.03 vs raw, mean test Brier does
not worsen, and mean test F1 at re-chosen thresholds drops by no
more than 0.01. Otherwise raw probabilities stay, labelled with
per-regime ECE. No promotion; owner decides.
