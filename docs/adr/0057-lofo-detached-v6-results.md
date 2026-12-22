# ADR-0057: LOFO selection + detached latent injection v6 — results

Date: 2026-12-22
Status: Accepted (results of ADR-0056 predeclared protocol;
promotion deferred by owner; no promotion made)
Report: `reports/lofo_detached_v6.json`;
audit: `reports/protocol_audit.json`.
Scripts: `scripts/lofo_detached_v6.py`,
`scripts/protocol_audit.py`, `src/pipeline/world_model_v6.py`.
Checkpoints: `models/world_model_v6/seed_{42,1,7,123,2024}.pt`.

## 1. LOFO ordering vs test ordering

Leave-one-family-out inside train (brute 14 Feb n=1067,
DoS 15+16 Feb n=1751, DDoS 20+21 Feb n=2124), 3 seeds,
ensemble per fold, fixed epochs, no validation selection.
Mean/worst-fold h1 F1 at fixed 0.5:

| Model | LOFO mean | Worst fold | Brute | DoS | DDoS | Test F1 (hist.) |
|---|---|---|---|---|---|---|
| SentinelNet (champion arch) | 0.476 | 0.000 | 0.673 | 0.754 | 0.000 | 0.707 |
| GRU+host | 0.482 | 0.125 | 0.598 | 0.723 | 0.125 | 0.757 |
| World model v2 (joint, 20ep) | 0.479 | 0.081 | 0.699 | 0.656 | 0.081 | 0.732 |
| World model v6 (detached) | 0.499 | 0.152 | 0.661 | 0.683 | 0.152 | 0.708* |

*mean-over-horizons at chosen rule; h1 0.736. Historical test
F1 is mean-over-horizons at validation-chosen thresholds
(ADR-0052/0053 for fixed-0.5 variants), so columns are not the
same surface; ordering comparison is qualitative.

Findings: (a) LOFO ordering is compressed and different —
v6 best mean and worst-fold, champion architecture worst
worst-fold; the 0.732 vs 0.707 test ordering does not survive
LOFO (v2 0.479 vs SentinelNet 0.476, inside noise).
(b) Unseen DDoS is near-chance or inverted for every model:
fold ROC 0.33-0.46, F1 0.00-0.15. No architecture here
generalises to a wholly unseen volumetric family; test
families (infiltration/botnet) are apparently easier than
unseen DDoS. (c) Go/no-go bar LOFO mean F1 >= 0.73: FAILED
for every model including v6 (0.499). The bar was set against
test-surface numbers; LOFO is a harder surface. Recorded
plainly, bar not moved.

## 2. Threshold rule chosen on LOFO

Rules from fold-train scores only, chosen by worst-fold then
mean LOFO F1 for v6: alarm_rate_30pct (worst 0.177, mean
0.467) beat fixed 0.5 (worst 0.152, mean 0.499), conformal
alpha=0.05 (worst 0.069), and lower alarm rates. Caveat:
fold-train scores are in-sample, alarm-rate thresholds are
very low (final threshold 0.0265), final test alarm rate
59.5% of windows. LOFO pooled calibration is non-monotonic
in mid bins (positive rate 0.121 at score<0.1, 0.027 at
0.2-0.3, 0.944 at >0.9): scores are ranking signals, not
calibrated probabilities, on unseen families.

## 3. Detached topology: dynamics PASS, readout E_read-dominated

Shrink iteration (E_read 32, dropout 0.3) triggered by
mean F1 < 0.70: worst-fold 0.108 < base 0.152, base kept.
Ablation on LOFO at fixed 0.5: zeroing E_read gives F1 0.000
on all folds; zeroing dynamics features gives mean 0.465 vs
full 0.499. E_read dominates; dynamics/divergence features
add ~0.034 mean F1. Detach protected dynamics (below) but
cross-family signal does not mainly flow through E_dyn as
hypothesised. Gradient norms at final epoch (5 seeds):
dynamics 0.35-0.45, readout 0.46-0.71 — separate parameter
sets, no conflict by construction; PCGrad moot as predicted.
Stopgrad zero-gradient properties unit-tested both ways.

Final candidate (full train, 5 seeds, alarm_rate_30pct
threshold 0.0265), single test run: h1 F1 0.736,
mean-horizons F1 0.708, ROC h1 0.876, PR 0.801, quiet-day
h1 F1 0.620, per-day h1 0.620/0.620/0.878, episodes 44
merged (30 false) / 74 raw, onsets 3/5 at 59.5% alarm rate
(chance caveat ADR-0055 applies with force; not early
warning). Per-seed h1 F1 0.62-0.76. Day-bootstrap 95% CI
h1 F1 [0.620, 0.878]; candidate-minus-blend CI
[-0.160, -0.005] (blend h1 F1 0.806 at fixed 0.5): blend
remains better on this spent test set. Historical gaps such
as 0.732 vs 0.707 sit well inside day-level CIs of this
width; three days cannot resolve them. Sidak: ~69 historical
configurations, corrected alpha 0.00074 at family 0.05; no
significance claim is made for v6 vs comparators.

Dynamics, transition subset, train-only taus/damped k:
v6 MAE steps 1/2/4/10 = 0.395/0.433/0.468/0.530 vs
persistence 0.448/0.496/0.532/0.597, damped
0.448/0.483/0.518/0.571, ridge AR 0.423/0.467/0.506/0.572,
train-mean ~0.69-0.73, time-of-day ~0.67-0.69. PASS vs all
controls at steps 1/2/4. Quiet-step cost remains: v6 quiet
MAE 0.275/0.316/0.357/0.414 vs persistence
0.228/0.250/0.261/0.302 (+21%/+26%/+37%/+37%).

## 4. Protocol audit (tiered ask, numbers in report)

`reports/protocol_audit.json`: split manifest (windows,
onsets, prevalence per split/day/family), v2 loss
decomposition + gradient norms per epoch (instrumented
retrain seed 42; historical runs logged only total val_loss),
rollout health KL/MSE-z per step k=1..10 on validation for
v2/v4 checkpoints. Headline readings are in the final report
to owner; raw arrays in the JSON.

## 5. Promotion table (owner decides later; no promotion)

| Model | Test F1 | Onsets | Episodes | Dynamics | LOFO mean/worst |
|---|---|---|---|---|---|
| Champion sentinelnet-ens5-v1 | 0.707 | 0/5 | 16 | n/a | 0.476 / 0.000 (arch) |
| Blend equal fixed 0.5 | 0.794 | 1/5 | 39 merged | inherits v5 PASS | UNKNOWN |
| GRU+host fixed 0.5 | 0.766 | 2/5 | 47 merged | n/a | 0.482 / 0.125 |
| World model v2 fixed 0.5 | 0.770 | 1/5 | 61 merged | FAIL | 0.479 / 0.081 |
| World model v6 detached | 0.708 | 3/5* | 44 merged | PASS all controls | 0.499 / 0.152 |

*59.5% alarm rate; chance-consistent per ADR-0055 logic.
Test F1 mean-over-horizons, spent test set, winner optimistic
(~69 configurations). V6 is the only single model with
proven transition dynamics and best LOFO worst-fold, at
champion-level test F1 and high alarm rate. Blend remains
best test F1. Promotion deferred by owner until best model
built; that decision is not made here.

## Scope notes

MITRE stage progression: not achieved; future reframing
stage-monotonicity over rollout (CORAL + monotonicity),
not built. Onset: reframed detection within 1 window +
post-onset progression; pre-onset lead time not demonstrated.
