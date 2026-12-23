# ADR-0072: W5 calibration transfer, per-day adaptive threshold — predeclared

Date: 2026-12-23
Status: Accepted (predeclared before run; results in ADR-0073;
test sealed, train/LOFO only; no promotion; no git writes by
this workstream, parallel W3 agent owns the repo state)

## Context

ADR-0060/0061 cross-fit: OOF thresholds fixed saturation for
brute-force/DoS (mean h1 F1 @5% target 0.440, day CI
[0.340, 0.524], realised alarm 20.1%/6.9%/0.0%, not
like-for-like vs the ADR-0059 matched-alarm oracle mean
0.310), but DDoS collapsed (F1 0.000 @5%, realised alarm
0.0%): family score-distribution shift remains. ADR-0061
named adaptive per-day normalisation as the next threshold
iteration only if reopened by pre-registration. This is that
pre-registration (W5 of the gap-closing plan). It tests
whether an unlabeled, causal, per-target-day threshold can
transfer where a fixed OOF threshold cannot. No model
change, no retraining, no test access.

## Inputs (existing caches only)

- Held scores: V6-shrunk LOFO 3-seed ensemble (seeds 42/1/7,
  mean), `data/lofo_v6_cache/v6_shrunk_<fold>_seed<s>.npz`,
  folds brute_force (1 held day), dos (2), ddos (2), as
  ADR-0056/0059/0061. Horizon h1 only, as ADR-0059/0061.
- OOF scores: inner leave-one-day-out cross-fit ensemble,
  `data/crossfit_cache/<fold>_<inner_day>_seed<s>.npz`
  (ADR-0060/0061), used for the shift diagnostic only.
- Held windows are in chronological order within each held
  day (`scripts/lofo_detached_v6.py: windows()`); the
  adaptive rule relies on that ordering and resets at every
  day boundary. Labels are used only to score the finished
  alarms, never to set a threshold.

## Step 1 (first, before any adaptive evaluation)

KS statistic and median shift, OOF vs held-out score
distributions, per fold: pooled across horizons (ADR-0061
convention), h1 only, and per held day (h1). This separates
saturation-fixed folds from family-shift folds before the
adaptive rule is looked at. Reported in the JSON report and
ADR-0073 regardless of outcome.

## Step 2: adaptive rule (pre-registered exactly)

For each held day independently, in chronological order,
for window t with h1 score s_t:

- Candidate trailing window lengths N in {120, 240, 480}
  windows (30s states: 1h, 2h, 4h). All three are
  predeclared; no other N is tried.
- Warm-up: the first 60 windows of each day (30 min) are
  abstentions, counted as no-alarm in every metric (honest
  deployment accounting, no free exclusion). From window 61
  on, the calibration set is the trailing min(N, t) prior
  scores of the same day (expanding until N is reached);
  the current window's own score is never in its
  calibration set, and no label is ever used.
- Alarm-rate quantile variant: threshold =
  (1 - alpha) quantile of the calibration set, alarm iff
  s_t >= threshold, alpha in {1%, 5%, 10%}. Primary
  alpha = 5% (ADR-0058/0060 convention); 1%/10% are
  descriptive operating points only.
- Conformal variant (secondary, same N/alpha/warm-up):
  threshold = k-th smallest calibration score with
  k = ceil((m + 1)(1 - alpha)), m = calibration size
  (split-conformal finite-sample correction). Stated
  assumption: calibration scores and the current score are
  exchangeable within the day. That assumption is expected
  to be violated (30s windows are autocorrelated and attack
  episodes are sustained), so no coverage guarantee is
  claimed; the variant is reported as a corrected-quantile
  comparison, not as valid conformal inference under shift.
- Known contamination caveat, stated ex ante: the trailing
  window is unlabeled, so during a sustained attack it
  contains attack scores, the quantile rises, and alarms
  can be suppressed exactly when prevalence is high. That
  is part of what is being tested, not a bug to patch
  mid-run.

## Evaluation

Per fold, per N, per alpha, per variant: h1 F1, realised
alarm rate, onset recall (caught/total), plus threshold-free
ROC h1 and onset AUC per fold. Matched-alarm oracle per
fold/alpha recomputed from the held-fold score quantile
(ADR-0059 diagnostic: F1 @5% brute 0.249, DoS 0.555, DDoS
0.126, mean 0.310); the oracle uses held labels only
through the alarm budget, is not deployable, and is the
bar, not a competitor.

Uncertainty: day-clustered bootstrap (governing), resampling
held days within each fold with replacement, alarms fixed
as computed causally on the original sequence; 10,000
resamples, seed 42. Brute-force has 1 held day, so its day
CI is degenerate (point value) and labelled unresolved at
day level; DoS/DDoS have 2 days, CIs are correspondingly
wide. Mean-over-folds day CI resamples days independently
per fold. Window bootstrap is not reported as governing.

## Pre-registered decision rule (no further iteration)

Primary alpha = 5%, quantile variant.

- **PASS (bounded claim):** one single predeclared N (the
  same N on every fold; if several pass, the smallest is
  named) gives adaptive h1 F1 within 0.03 of the
  matched-alarm oracle F1 on ALL THREE folds
  (adaptive >= oracle - 0.03 per fold). Claim is then
  exactly: "threshold transfer requires a local unlabeled
  adaptation window of N windows (plus 60-window warm-up)"
  — nothing stronger, no early-warning claim, onset numbers
  reported with realised alarm rate.
- **FAIL (close):** no single predeclared N meets that on
  all folds. Conclusion: "not transferable without local
  labels" at these alarm budgets; the calibration-transfer
  branch closes. Sensitivity rows (other N, 1%/10%,
  conformal) are reported as bounds and cannot rescue the
  verdict; no new N, warm-up, or variant is tried after
  seeing results.

A negative result is a deliverable (a proven bound), not a
reason to iterate. Sustained-risk language only; no
promotion; champion unchanged.
