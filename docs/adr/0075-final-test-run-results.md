# ADR-0075: Final test run — results

Date: 2026-12-23
Status: Accepted (results of ADR-0074 predeclared run; champion
unchanged, no promotion, nothing branches on this outcome)

Report: `reports/final_test_run.json`. Script:
`scripts/final_test_run.py`. Tests:
`tests/test_final_test_run.py` (6 passed, synthetic data only).
One uninterrupted run, 103 s, no interruption to disclose.
The run-once guard now refuses any rerun.

## What ran

Exactly ADR-0074: champion `sentinelnet-ens5-v1` serving
recipe (5 manifest members, manifest normalisation and
thresholds, hash-verified against the registry before scoring),
3,268 test windows over 28 Feb / 1 Mar / 2 Mar 2018, host
stream observed on all three days (mask 1.0), validation days
scored only for operating-curve thresholds. No other model was
scored on test. The headline numbers reproduce the registry
metrics to full precision (mean F1 0.7068131086009506), which
confirms the serving recipe is the evaluated recipe; per the
ADR-0055 reuse disclosure this is a locked final reporting,
not a fresh-holdout confirmation.

## Serving thresholds, per horizon

| Horizon | Thr | Prev | F1 | Prec | Rec | FPR | Alarm | ROC | PR | ECE | Brier |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 30 s | 0.388 | 0.386 | 0.717 | 0.974 | 0.567 | 0.010 | 0.225 | 0.841 | 0.850 | 0.159 | 0.157 |
| 60 s | 0.403 | 0.386 | 0.710 | 0.975 | 0.559 | 0.009 | 0.221 | 0.838 | 0.845 | 0.163 | 0.160 |
| 120 s | 0.433 | 0.386 | 0.705 | 0.972 | 0.553 | 0.010 | 0.219 | 0.832 | 0.833 | 0.145 | 0.158 |
| 300 s | 0.452 | 0.386 | 0.695 | 0.954 | 0.546 | 0.016 | 0.221 | 0.815 | 0.802 | 0.105 | 0.158 |
| mean | | | 0.707 | | | 0.011 | | 0.832 | 0.833 | 0.143 | 0.158 |

Per day at h1 (30 s), serving threshold:

| Day | n | Prev | F1 | ROC | Alarm | Prec | Rec |
|---|---:|---:|---:|---:|---:|---:|---:|
| Wed 28 Feb | 1119 | 0.238 | 0.232 | 0.752 | 0.040 | 0.800 | 0.135 |
| Thu 1 Mar | 1120 | 0.277 | 0.195 | 0.650 | 0.034 | 0.895 | 0.110 |
| Fri 2 Mar | 1029 | 0.665 | 0.966 | 0.988 | 0.633 | 0.991 | 0.943 |

Quiet-day h1 F1 mean (28 Feb, 1 Mar): 0.213. The pooled
headline is carried by the botnet day; the two quiet days are
the honest difficulty, exactly as previously reported.
Persistence at h1 scores F1 0.996 at alarm 0.386, reported
because sustained attacks make copying the last window look
near-perfect; it is context, not a competitor.

Day-cluster bootstrap 95% CIs (3 days, 10,000 draws, seed 42):
h1 F1 at serving threshold [0.195, 0.966], h1 ROC
[0.650, 0.988]. With three heterogeneous days these intervals
mostly restate the per-day spread; they are reported with
that bound, per ADR-0074.

## Operating curve (validation alarm budgets)

Thresholds are validation-score quantiles per horizon; realised
test alarm rates are what they are under prevalence shift.

h1 rows (other horizons in the report, same pattern):

| Val budget | Thr | Realised alarm | F1 | Prec | Rec | FPR | Onsets | F1 day-CI |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| 1% | 0.533 | 0.207 | 0.691 | 0.991 | 0.531 | 0.003 | 0/5 | [0.115, 0.956] |
| 5% | 0.374 | 0.228 | 0.719 | 0.968 | 0.572 | 0.012 | 0/5 | [0.194, 0.967] |
| 10% | 0.296 | 0.251 | 0.735 | 0.933 | 0.606 | 0.027 | 0/5 | [0.219, 0.969] |

Pooled realised alarm (21-25%) far exceeds the nominal
validation budgets because the botnet day is two-thirds attack
prevalence; per day at h1 the quiet days sit near nominal
(28 Feb alarm 1.7/4.6/9.3% at 1/5/10% budgets, F1
0.133/0.258/0.395; 1 Mar alarm 1.8/3.7/5.0%, F1
0.115/0.194/0.219) while 2 Mar alarms 62-64% at every budget
(F1 0.956-0.969). An alarm budget set on validation does not
transfer as a pooled rate across prevalence regimes; this is
the same calibration bound as ADR-0073, now stated on the
final test reporting. No budget was selected from these rows.

## Onsets and episodes

Onsets 0/5 at the serving threshold and 0/5 at every operating
budget. Onset AUC at h1 is 0.382. Mean risk around onsets is
flat before onset (0.076 at -60 s, 0.076 at -30 s, 0.078 at
onset) and rises only after (0.105 at +30 s, 0.120 at
+120 s). Alert episodes at h1: 16, of which 4 false. This is
consistent with the locked claim: sustained-risk forecasting,
early warning not demonstrated (ADR-0055/0065). Nothing about
the claim changes in either direction because of this run.

## Programme close

W0-W5 bounds plus this locked reporting close the gap-closure
programme. Final claim set, unchanged from ADR-0074:
sustained-risk forecasting with inspectable evidence; early
warning not demonstrated; stage progression consistency-only
with MITRE candidate plus abstention; external ranking
transfer weak with a dead zero-shot operating point;
cross-dataset transfer asymmetric; calibration not
transferable without local labels, so a new network needs
labelled local data. Champion `sentinelnet-ens5-v1` keeps
serving. No promotion.
