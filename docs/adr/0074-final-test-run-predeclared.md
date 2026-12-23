# ADR-0074: Final test run — predeclared before touching test

Date: 2026-12-23
Status: Accepted (pre-registration; written before any test data
was loaded for this run; results in ADR-0075)

## Why

The gap-closure programme W0/W2/W3/W4/W5 (ADR-0064 to 0073) is
complete. Every workstream recorded a bound, not a promotion:
W0 precursor existence negative and placebo-invalidated, so W1
was not run (G1); W2 stage progression forecast negative,
consistency-only retained (G2); W3 external DDoS ranking
transfers weakly, ROC 0.660 [0.577, 0.821], with a dead
zero-shot operating point and a bounded-negative DANN (G3);
W4 cross-dataset asymmetry with a fine-tune curve (G4); W5
adaptive calibration FAIL, not transferable without local
labels (G5). The champion is unchanged and nothing is promoted.

This ADR locks the one final test run that closes the
programme. It is a reporting run of the serving recipe exactly
as shipped, not a selection run. Nothing branches on its
outcome: no model, threshold, seed, claim, or promotion decision
changes whatever the numbers are. If the run is interrupted
before its report is written, the identical pre-registered run
is rerun to completion and the interruption disclosed in
ADR-0075; once the report exists it is not rerun.

## Locked claims (independent of outcome)

These statements are fixed now and will be carried into
ADR-0075, the architecture document, the deck, the video
script, and the README without softening or strengthening
based on the result:

1. Sustained-risk forecasting is the claim. Early warning of
   attack onset is not demonstrated (ADR-0055 onset chance
   test; ADR-0065 precursor bound). A favourable onset count
   in this run does not change that, and an unfavourable one
   is not new evidence against a claim never made.
2. No generalisation claim beyond the bounded results:
   weak external DDoS ranking transfer with a dead zero-shot
   operating point (ADR-0069/0071), asymmetric cross-dataset
   transfer (ADR-0071), calibration not transferable without
   local labels (ADR-0073). A new network needs labelled
   local data for threshold and calibration.
3. Stage progression is a consistency diagnostic only
   (ADR-0063/0067); MITRE output is candidate plus abstention.
4. Champion `sentinelnet-ens5-v1` keeps serving; no challenger
   is promoted on this run. Promotion remains a separate
   owner decision through the registry gate.
5. Test-set reuse disclosure stands (ADR-0055): this test set
   has been evaluated many times during development, so these
   numbers are a final locked reporting of the serving recipe,
   not a fresh-holdout confirmation.

## Exactly what runs

Script: `scripts/final_test_run.py`. Report:
`reports/final_test_run.json`, written atomically at the end;
the script refuses to overwrite an existing report (run-once
guard). Tests: `tests/test_final_test_run.py` (pure metric
functions and the guard only; tests never load test data).

Model, serving recipe only, no retraining, no other model
scored on test:

- Champion `sentinelnet-ens5-v1`: the five manifest members
  (seeds 42, 1, 7, 123, 2024), `SentinelNet(49, 24)`, eval
  mode, CPU, no gradients, batch 1024.
- Normalisation exactly as serving (`src/pipeline/champion.py`):
  `nan_to_num((x - feature_mean) / feature_std)` with the
  manifest statistics.
- Ensemble score per horizon: mean of member sigmoid outputs.
  Horizons 30/60/120/300 s (steps 1/2/4/10).
- Serving thresholds exactly as in the manifest
  (30 s: 0.3877556324005127, 60 s: 0.4030405580997467,
  120 s: 0.43342962861061096, 300 s: 0.4524751603603363;
  per-horizon validation FPR at most 5% rule, ADR-0031).
  Thresholds are read, never recomputed from test.
- Integrity gate before scoring: sha256 of every member file
  and the manifest must match `models/registry.json`, and the
  registry champion id must be `sentinelnet-ens5-v1`. A
  mismatch aborts the run; it is not an outcome branch.

Data, identical construction to champion training/evaluation
(`scripts/programme_gru_host_own.py` helpers):

- Test days only for scoring: Wednesday-28-02-2018,
  Thursday-01-03-2018, Friday-02-03-2018, from
  `data/states_unified/` 30 s states.
- Features per state: 24 flow-aggregate plus 24 host features
  plus coverage mask (49). All three test days are host-covered,
  so the host block is observed and the mask is 1; no degraded
  imputation occurs on test.
- Windows: 10 consecutive states, stride 1, no filtering, no
  sampling. Label per horizon: any attack state at end+horizon.
  Onset: attack at end+1 and no attack at end.
- Validation days (22/23 Feb 2018) are scored with the same
  recipe for one purpose only: operating-curve thresholds
  below. No validation number is selected on.

## Exactly what is reported

All of the following, whatever the values:

1. Window counts and attack prevalence, pooled and per day,
   per horizon.
2. At serving thresholds, per horizon: F1, precision, recall,
   FPR, realised alarm rate, ROC-AUC, PR-AUC, ECE (10-bin,
   programme definition), Brier score. Means over the four
   horizons for F1, FPR, ROC-AUC, PR-AUC, ECE, Brier.
3. Per-day h1 (30 s) at the serving threshold: F1, ROC-AUC,
   alarm rate, prevalence, n. Quiet-day h1 F1 mean over
   28 Feb and 1 Mar (the historical first-two-test-days
   definition).
4. Onsets at h1: total, caught at the serving threshold
   (alert on the onset window), onset AUC (h1 score against
   the onset indicator), mean risk trajectory at offsets
   -60/-30/0/+30/+60/+120 s around onsets.
5. Alert episodes and false alert episodes at h1 under the
   serving threshold (contiguous alert runs; false = no attack
   target in the run or the 10 steps after it).
6. Operating curve: for each horizon, thresholds at the
   99th/95th/90th percentiles of that horizon's validation
   ensemble scores (1/5/10% validation alarm budgets; no test
   data in any threshold). Applied to test: threshold,
   realised alarm rate, F1, precision, recall, FPR, and at
   h1 also onsets caught/total and per-day F1 and alarm rate.
   This is budget reporting in the ADR-0058 sense; realised
   test alarm rates will differ from nominal and are reported
   as realised.
7. Day-cluster bootstrap 95% CIs (3 test days resampled with
   replacement, 10,000 draws, seed 42, percentile interval)
   for: h1 F1 at the serving threshold, h1 ROC-AUC, and h1
   operating-curve F1 at each of 1/5/10%. Three days is a
   coarse cluster count; intervals are reported with that
   bound stated, not hidden.
8. Persistence baseline at h1: predict attack at end+1 iff
   attack at end; F1 and alarm rate. Context only.
9. Provenance: champion id, member and manifest sha256,
   thresholds used, validation operating thresholds, runtime,
   and the statement that nothing branches on the outcome.

## Explicitly not done

No retraining, no challenger scoring, no threshold or seed
selection, no calibration fitting, no per-regime slicing
beyond the per-day rows above, no new claim of any kind.
Deliverable refresh (architecture document, deck, video,
README) quotes this run's numbers only inside the locked
claims above.
