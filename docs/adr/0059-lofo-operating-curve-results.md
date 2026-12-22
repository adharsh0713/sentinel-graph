# ADR-0059: V6-shrunk LOFO operating-curve run — results

Date: 2026-12-22
Status: Accepted (results of ADR-0058 predeclared protocol;
no DANN run; no promotion)
Report: `reports/lofo_operating_curve.json`;
script: `scripts/lofo_operating_curve.py`.

## Determinism

`seed_everything` added to LOFO training (random/NumPy/torch
seeds, deterministic algorithms, seeded DataLoader generator,
1 thread). Two identical short V6-shrunk trainings (2 epochs,
1024 windows, seed 42, CPU) produced identical scores
(mean 0.5013376474 both, identical SHA-256). Remaining
nondeterminism: none observed on CPU short run; full-length
multi-worker LOFO retrains were not rerun (existing scores
reused per ADR-0058); GPU not used; in-process
PYTHONHASHSEED does not change an already-started
interpreter's hash seed.

## LOFO V6-shrunk, train-only alarm-rate thresholds

Threshold = fold-train score quantile pooled across horizons.
Fold-train scores are in-sample and saturated, so 1/5/10%
train alarm-rate thresholds sit at 0.981-0.9997 and realised
held alarm rates collapse to ~0 on DoS/DDoS folds.

| Fold | n | Pos | ROC h1 | Onset AUC | F1 @1% | F1 @5% | F1 @10% | Onsets @5% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Brute-force | 1067 | 380 | 0.878 | 0.636 | 0.026 | 0.668 | 0.675 | 0/2 |
| DoS | 1751 | 211 | 0.934 | 0.513 | 0.000 | 0.000 | 0.000 | 0/6 |
| DDoS | 2124 | 257 | 0.545 | 0.841 | 0.000 | 0.000 | 0.000 | 0/11 |

Mean h1 F1: 0.009 @1%, 0.223 @5%, 0.225 @10%.
DDoS ROC 0.545, window-bootstrap 95% CI [0.513, 0.579]
(257 positives, excludes 0.5); day-bootstrap CI over the
2 DDoS days [0.360, 0.866] (overlaps 0.5; two days cannot
resolve it). Both reported; the predeclared CI criterion
is met on window bootstrap and not established at day level.

Supplementary diagnostic (not train-only, not in verdict):
threshold at held-fold score quantile (matched realised
alarm rate) gives F1 brute 0.056/0.249/0.439, DoS
0.157/0.555/0.703, DDoS 0.108/0.126/0.098 at 1/5/10%,
mean @5% 0.310, DDoS onsets 7/11 @5%. Even matched, mean
and DDoS F1 do not clear 0.5 at <=5% alarm rate: ranking
on DDoS (ROC 0.545) is too weak at a 5% budget against
12.1% prevalence, not only calibration.

## Verdict vs ADR-0058 predeclared rule

**FAIL, calibration branch on the predeclared window-CI
criterion; DANN not triggered by that rule.** Mean F1 @5%
0.223 is not > 0.5 and DDoS F1 @5% 0.000 is not > 0.5, so
PASS fails. DDoS ROC window CI excludes 0.5, so the
"ROC collapsed / CI overlaps" DANN branch is not triggered
as predeclared. Caveat stated plainly: day-level CI
overlaps 0.5, and the matched-alarm diagnostic shows the
failure is not threshold placement alone. Next step per
protocol is threshold-rule iteration (out-of-sample /
cross-fit train scores for threshold quantiles, since
in-sample train quantiles are saturated), not model change
and not DANN, unless owner re-predeclares using day-level
CI as the criterion.

## Spent test re-reported as operating curve

V6 final (base), train-only alarm-rate thresholds,
reporting only, no tuning: ROC h1 0.876, onset AUC 0.521,
onsets 0/5 at every rate below.

| Alarm rule | Threshold | F1 h1 | Realised alarm | Day-bootstrap 95% CI |
|---|---:|---:|---:|---:|
| 1% | 0.9996 | 0.016 | 0.31% | [0.000, 0.058] |
| 5% | 0.9986 | 0.132 | 2.82% | [0.000, 0.361] |
| 10% | 0.9966 | 0.240 | 5.51% | [0.000, 0.573] |

The earlier 0.708 mean-horizons F1 at 59.5% alarm rate
remains "always on", not a claimed result; at defensible
train-only alarm budgets the same scores give F1
0.016-0.240 and catch no onsets. Sustained-risk language
only; no early-warning claim.

No promotion. Champion unchanged. Blend remains dropped
as overfit artifact (ADR-0058).
