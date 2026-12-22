# ADR-0060: Cross-fit threshold calibration — predeclared

Date: 2026-12-22
Status: Accepted (predeclared before run; DANN not triggered
under any outcome; no promotion)

## Context

ADR-0059: V6-shrunk LOFO with train-only alarm-rate
thresholds failed (mean h1 F1 0.223 @5%) because fold-train
scores are in-sample and saturated (thresholds 0.981-0.9997),
so realised held alarm collapsed to ~0 on DoS/DDoS folds.
The matched-alarm diagnostic (held-fold quantile, not
train-only) gave mean F1 @5% 0.310. This run tests whether
out-of-fold (cross-fit) train scores fix threshold transfer.

## Bar for this iteration

The bar is **gap to oracle 0.310** (matched-alarm mean F1
@5%), not 0.5. The 0.5 LOFO mean bar cannot be met by
threshold iteration; it is not moved. This run tests
threshold transfer only.

Day/attack episode is the independent unit for CIs.
Day-bootstrap is governing; window-bootstrap is reported
and labelled optimistic. With 2 DDoS days the DDoS result
is unresolved at day level; the window CI must not
re-trigger DANN. **DANN is not triggered by this run under
any outcome.** It stays parked until DDoS ROC day-bootstrap
CI excludes 0.5, which requires more DDoS days, not a new
threshold rule.

## Protocol

1. Inner grouped CV inside each LOFO fold. Train families
   are 2 per fold (3-4 days). Split by day (leave-one-day-
   out), never by window: adjacent 30s windows are
   near-duplicates and window-level inner CV reproduces
   saturation. For each inner fold train V6-shrunk, same
   config as ADR-0056/0059 (eread_hidden=32,
   eread_dropout=0.3, 40 epochs, seeds 42/1/7, determinism
   per ADR-0058), normalisation and taus from inner-train
   only. Score inner-val windows; ensemble over seeds;
   OOF scores cover all fold-train windows.
2. Audit OOF vs in-sample (existing fold-train ensemble
   scores) before using OOF: quantiles 50/90/99/99.9 of
   both distributions (pooled across horizons, ADR-0056
   convention), two-sample KS test. If indistinguishable,
   the saturation hypothesis is wrong and the collapse is
   family score-distribution shift: stop and branch, do
   not proceed to thresholds.
3. Thresholds from OOF: alarm-rate quantile at
   alpha = 1/5/10%; conformal threshold with OOF FPR
   <= alpha (alpha = 5% primary); temperature and Platt
   scaling fit on OOF (pooled horizons), ECE/Brier before
   and after on OOF and on held fold (reporting only).
4. Score held-out fold with existing V6-shrunk ensemble
   scores: realised alarm rate, F1 h1 at 1/5/10%, onset
   AUC, onsets caught. Key diagnostic: KS statistic and
   median shift between OOF and held-out score
   distributions, separating saturation-fixed from
   family-shift failure modes.
5. Store `reports/threshold_crossfit.json` (OOF summary,
   thresholds, quantiles, KS statistics, per-fold curves).
   Unit tests: OOF threshold < in-sample threshold;
   KS(OOF, in-sample) significant.

## Pre-registered decision table

| Outcome | Reading | Next |
|---|---|---|
| Cross-fit mean F1 @5% within ~0.03 of oracle 0.310 | Saturation fixed; ranking is the wall | Close calibration branch. Do not re-trigger DANN. Go to deliverables. |
| Cross-fit mean F1 @5% approx 0 but held-out scores shifted down vs OOF | Family shift, not saturation | Threshold rule needs adaptive per-day/per-host normalisation; pre-register separately. |
| Cross-fit mean F1 @5% > oracle 0.310 | Impossible unless leakage | Stop, audit inner-CV grouping, fix before reporting. |

Intermediate outcomes (partial gap closure) are reported
as such against the table, not forced into a branch.

## After this run

Whatever the outcome, the calibration branch closes after
this one iteration and model work stops; remaining effort
goes to deliverables (demo interface, explainability panel,
logistic-regression baseline, stage-head reframe scored by
monotonicity violations, packet-pipeline doc, architecture
doc/README/weights/video/slides). Scientific conclusion
stands: dynamics PASS, readout ranking-limited on DoS
onset (AUC 0.513) and marginal on DDoS (ROC 0.545, 2 days
unresolved), brute-force transfers well (ROC 0.878, onset
AUC 0.636). Sustained-risk language only; no early-warning
claim; no promotion.
