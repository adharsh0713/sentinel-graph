# ADR-0054: External-review controls — predeclared evaluation

Date: 2026-12-22
Status: Accepted (predeclared before running any control below; no promotion)

## Context

An external review of the problem-statement/tried-and-failed
document (written against pre-v3 state) raised four points.
V3/v4/v5 and blend/fixed-0.5 have since completed
(ADR-0044..0053): dynamics PASS v4/v5 vs persistence AND damped
persistence on transition steps; blend F1 0.794 at fixed 0.5.
This ADR predeclares controls answering the review before any
of them are run on test data. Nothing below is chosen on test;
baselines fit on train only (validation only where ADR-0044
already fixed a quantity there, e.g. transition taus, damped k).

## 1. Dynamics controls (transition subset, steps 1/2/4/10)

The transition subset is selected using the true future state
(mean |actual compact change| > validation tau_s, ADR-0044),
exactly where persistence is weakest. Controls on the identical
subset, compact 23-dim standardised state, same test windows:

- persistence and damped persistence (existing, ADR-0044/0046);
- training-mean state (constant predictor, train mean);
- time-of-day average (train mean per time-of-day bin of the
  target step; bin width fixed before running, train only);
- linear autoregression: ridge regression from last observed
  compact state (plus intercept) to compact state at step s,
  one model per step, fit on train windows only, ridge strength
  fixed a priori or chosen on validation, stated in results.

Verdict rule, predeclared: the dynamics claim stands at full
strength only if v4/v5 beat ALL controls at steps 1/2/4 on the
transition subset. Losing to any control downgrades the claim
in docs to naming that control. Also report quiet-step MAE
(non-transition subset) for v4/v5 vs persistence with exact
degradation percentages; no retroactive pass bar is invented
for quiet steps, but the numbers must appear wherever the
transition PASS is claimed. Verify in code that compact-state
selection and transition taus used train/validation only, and
state the verification result plainly.

## 2. Onset chance test

For each model/operating point with a reported onset count
(champion 0/5; challengers 1/5; GRU+host and SentinelNet 2/5 at
fixed 0.5, ADR-0053), compare against null alarms with the same
alert budget: (a) random alarm windows, (b) periodic alarms,
each matched on alert-episode count (and, where feasible, total
alert windows), >=10,000 simulations, same onset definition and
test timeline. Report expected onsets by chance and p-value
P(null >= observed). Predeclared reading: an onset count counts
as evidence of early warning only if p < 0.05 against both
nulls; otherwise it is reported as consistent with chance.
Sustained-risk language stands regardless unless that bar is met.

## 3. Multiple-testing disclosure

Count models/configurations evaluated on the same test days
(28 Feb-2 Mar) across the programme, and write disclosure text
for architecture doc/README/model card: winner scores on reused
test data are optimistic; gaps such as 0.757 vs 0.707 must be
read with that caveat. Quantify roughly if feasible; do not
fabricate a correction factor.

## 4. Brief gaps

- Logistic regression: one figure under current protocol
  (chronological 5/2/3, corrected 30s grid, aggregate+host
  features, threshold rule stated: fixed 0.5 and validation
  FPR<=5% both reported), per-day h1 split. Replaces the
  "0.012 to 0.48" range.
- Explainability: document what exists in API/console
  (drivers/attribution, attention, MITRE candidate evidence)
  and what does not (e.g. SHAP if absent). Implement only if
  trivially missing and evidenced; else document the gap.
- MITRE progression: plainly not achieved; family-disjoint
  chronological split is the reason.
- Time step: one step = 30s state; 10-state history = 5 min;
  horizons 30/60/120/300s = steps 1/2/4/10. Fix any "hourly
  state" wording in docs (the grid was never hourly).

## Consequences

- Results in a follow-up ADR with report JSONs; problem-
  statement doc updated with v3/v4/v5/blend/fixed-0.5 and
  control outcomes. Lead claim: host features improved
  sustained-risk forecasting; dynamics PASS on transition steps
  subject to section 1 controls; early warning not demonstrated
  subject to section 2.
- No promotion. Owner decides. No test tuning.
