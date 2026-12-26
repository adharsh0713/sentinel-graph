# Probabilistic GRU — Stage 4 frozen dev evaluation (exploratory, not sealed)

**EXPLORATORY / DEV (train+val) - not sealed, not a holdout, no gate verdict, no promotion.** Model `probgru-ens5-v1`, config hash `e9dbcd33e97fae12ceffbdd83a695f4e62bf1383c641d2e2a6e78f837770eb50`, schema hash `a9b329ba579cb51bdf89ac533de52e97d1edfb42c1dd3cc674816ba6e0c785bb`, 32 trajectories/member. Dev = train days (in-sample for every arm) + validation days (Stage A checkpoint selection). Exposed test days were not loaded. **No sealed data exists**: a sealed partition requires a dated ADR-0077 addendum designating ≥5 not-yet-accessed chronological days with file hashes before first load, so the sealed gate is **INCONCLUSIVE/blocked** and no promotion-grade claim is made. Champion `sentinelnet-ens5-v1` untouched; no promotion.

## Dynamics (transition subset, compact-23, normalised MAE)

| predictor | step 1 | step 2 | step 4 | step 10 | mean 1/2/4 |
|---|---|---|---|---|---|
| probabilistic_gru | 0.415 | 0.424 | 0.434 | 0.443 | 0.425 |
| persistence | 0.425 | 0.467 | 0.512 | 0.576 | 0.468 |
| damped_persistence | 0.425 | 0.460 | 0.503 | 0.554 | 0.463 |
| train_mean | 0.625 | 0.629 | 0.640 | 0.640 | 0.631 |
| time_of_day | 0.596 | 0.602 | 0.610 | 0.607 | 0.603 |
| ridge_ar | 0.383 | 0.418 | 0.454 | 0.496 | 0.418 |

Strongest simple baseline named on dev: **ridge_ar**. Challenger relative improvement -1.5% (day-clustered 95% CI [-5.9%, +3.8%], 10000 draws over 7 dev days). Per-horizon overall/transition/quiet MAE+RMSE, full-48, feature-wise errors, challenger NLL and 50/80/95% coverage are in the machine-readable report.

## Risk vs matched 490-feature LR (sustained, dev)

| horizon | challenger PR-AUC | LR PR-AUC | challenger ROC | LR ROC | challenger F1@0.5 | LR F1@0.5 |
|---|---|---|---|---|---|---|
| 30s | 0.839 | 0.808 | 0.915 | 0.935 | 0.752 | 0.716 |
| 60s | 0.834 | 0.796 | 0.911 | 0.931 | 0.760 | 0.722 |
| 120s | 0.827 | 0.754 | 0.907 | 0.924 | 0.753 | 0.686 |
| 300s | 0.799 | 0.627 | 0.895 | 0.903 | 0.719 | 0.613 |

Mean PR-AUC diff (challenger − LR): +0.078 (day-clustered 95% CI [+0.006, +0.148]). Precision/recall/FPR/Brier/ECE per horizon and per day are in the JSON report. Pooled dev risk is dominated by in-sample train days for every arm;
on the two validation days alone the challenger trails LR at every
horizon (Stages 1-3 dev report: mean PR-AUC 0.160 vs 0.187). The
pooled +0.078 diff is therefore not evidence the risk gate would
pass on sealed data.

## Onsets (descriptive only, no early-warning claim)

Events 213 (evaluable 213), caught before onset at any horizon 40, missed 173. Lead distribution and false alarms per benign-hour (onset and sustained reported separately) are in the JSON report. Sustained-risk forecasting only; early warning is not demonstrated (ADR-0055/0065). Caught-before-onset is descriptive only and is not early warning:
at the 300 s horizon the onset head false-alarms 21.5 times per
benign hour on dev, so event recall at that horizon is bought with
alarm volume (the ADR-0055 chance-level pattern). Sustained false
alarms are reported separately in the JSON and never merged into
the onset account.

## Preliminary gate assessment vs ADR-0077 (dev only)

- **1_dynamics_ge_5pct_vs_strongest_baseline**: preliminary_fail_on_dev — relative transition-MAE improvement >= 5% (point) and day-clustered 95% CI excludes 0, on sealed
- **2_risk_pr_auc_ge_lr_plus_0p02**: preliminary_pass_on_dev — mean PR-AUC >= matched LR + 0.02 (point), on sealed; CI reported alongside
- **3_sealed_once**: INCONCLUSIVE_blocked_no_sealed_data_exists — exactly one sealed run under run-once guard after a dated ADR-0077 addendum designating >= 5 not-yet-accessed days with hashes
- **4_rollout_tests**: preliminary_pass_on_dev — design-doc Section 8 rollout tests pass at the evaluated checkpoint revision
- **5_no_critical_regressions**: preliminary_pass_on_dev — F1@0.5 >= LR - 0.02; ECE <= 0.20; alarm rate <= 2x LR; no NaN/inf; degraded histories labelled; p95 rollout latency <= 1 s CPU at M=32/member (on sealed)
- **6_registry_shadow_rollback**: not_done_blocked_by_sealed_gate — extended registry gate (host contract + schema hash + dynamics evidence) passes, shadow period completed, rollback tested; promotion is an explicit owner decision

Overall: **INCONCLUSIVE_blocked_no_sealed_data**. no promotion; champion sentinelnet-ens5-v1 unchanged and still serving.

Machine-readable report: `reports/probabilistic_gru_dev_evaluation.json`.
