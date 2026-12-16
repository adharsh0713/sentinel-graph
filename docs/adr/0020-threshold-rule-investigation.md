# ADR-0020: Threshold-rule investigation — both failures, no defensible rule yet

Date: 2026-12-16
Status: Accepted (findings; promotion decision still owner's)

Method: `scripts/investigate_threshold_rules.py`, two phases. Phase 1
(train/validation only, committed before any per-rule test evaluation)
predeclared defensibility criteria: computable from train/val only, pooled
val FPR ≤ 0.10, each val day FPR ≤ 0.15, leave-one-val-day-out threshold
range ≤ 0.15, bootstrap 90% interval width ≤ 0.20, val recall ≥ 0.20,
val alert rate 1–50%. Fallback predeclared: if no rule passes, no rule is
defensible for promotion and test results are diagnostic only.
Reports: `reports/threshold_rules_val.json`, `reports/threshold_rules.json`.
Models: shipped LSTM-10, GRU-10, LSTM-30 (best LSTM length, retrained
identically; checkpoint `models/lstm30_challenger/model.pt`).

## Answer: both model failure and threshold failure

Model/representation failure on quiet attacks. Validation days (22/23 Feb,
web attacks) have median 2–3 attack flows per attack state against
~800–1,000 total flows (median attack intensity 0.003), versus train attack
states at intensity 0.11–1.0. The 10×24 aggregate representation drowns
them: h1 val ROC-AUC LSTM-10 0.468, GRU-10 0.447, LSTM-30 0.507
(PR-AUC 0.13–0.15 at prevalence 0.15) — ranking is at or below chance, and
attack scores sit *below* benign scores (LSTM-10 val median 0.395 vs 0.402).
Test quiet days are also weak (28 Feb / 1 Mar ROC 0.72/0.69 LSTM-10,
0.67/0.66 GRU-10, 0.85/0.79 LSTM-30); the botnet day (ROC 0.97–0.98)
carries every aggregate.

Threshold failure amplifies it for LSTM-10 specifically. Its shipped
val-FPR≤5% thresholds (0.56–0.66) sit above the test attack-score 75th
percentile (0.54 at h1), so recall collapses to 0.147. GRU-10 scores are
bimodal (test attack median 0.94), so the same rule (0.52–0.54) is harmless
there; LSTM-30 thresholds (0.43–0.51) are intermediate. Diagnostic proof:
lower-threshold rules recover LSTM-10 to mean test F1 0.57–0.67 — but every
such rule was indefensible ex ante (val FPR 0.11–0.98, or train-only
thresholds with val FPR 0.34). Retro-selecting them from test would be
tuning on test. We do not.

## No rule passes the predeclared criteria (any model)

Bounded-FPR rules (caps 1–10%, shipped, prevalence-matched, pooled) all
fail val recall ≥ 0.20 (best 0.13) because val ranking is anti-correlated;
recall-satisfying rules (max-F1, Youden, train-only) fail FPR bounds by
3–10×. Max-F1/Youden on val degenerate to alert-almost-everything
(thresholds 0.17–0.36, val FPR 0.81–1.00, F1 ≈ prevalence baseline).
Stability within validation does not imply transfer: FPR-cap-5 bootstrap
widths are small (0.03–0.07) but leave-one-day-out threshold ranges are
0.09–0.14 and cross-day recall collapses to 0.00–0.17. Shared-across-horizon
thresholds change little (GRU 0.670, LSTM-30 0.651, LSTM-10 0.311 mean test
F1 under shared FPR-cap-5) and inherit the same regime problem.

Selected test diagnostics (mean F1 / mean FPR across horizons, evaluation
only): shipped rule LSTM-10 0.253/0.007, GRU-10 0.670/0.006,
LSTM-30 0.652/0.007; fixed 0.5: 0.598/0.013, 0.670/0.007, 0.467/0.006;
train+val pooled FPR5: 0.570/0.011, 0.675/0.021, 0.658/0.010.
Per-day at h1 under the shipped rule, GRU-10 and LSTM-30 score F1 0.000 on
both quiet test days; LSTM-10 scores 0.015/0.006. No aggregate here is a
generalisation claim.

## Unsupervised adaptation: not legitimate as tested

Rolling-quantile thresholds (previous 240/480 scores within day, q90/q95,
past scores only, no labels) made every model worse (mean test F1
0.23–0.45 vs 0.25–0.67 shipped). The threshold chases sustained attacks
upward and suppresses exactly the alerts that matter, and a fixed alert
budget is wrong when prevalence shifts 0.15 → 0.39. Do not ship; any future
adaptation needs a benign-reference window and drift safeguards, validated
on a regime it was not tuned on.

## Decision / recommendation

- **Promote neither yet as a "best model" claim.** Under the predeclared
  criteria no threshold rule is defensible for promotion, GRU-10's aggregate
  is one loud day with val ranking below chance, and LSTM-30 (best ranking
  on val and test, best quiet-day ROC) is a single seed with a 15-minute
  history contract change.
- **Shipped threshold stays** the per-horizon validation FPR≤5% rule on
  LSTM-10 until the owner decides; it is an alert-budget policy, honestly
  labelled, not a validated operating point. Do not lower it from test
  evidence.
- If the owner wants the least-bad operational swap now, GRU-10 under the
  existing per-horizon val-FPR≤5% thresholds (0.521–0.539; fixed 0.5 is
  equivalent on test but uncalibrated in general) — labelled botnet-driven,
  quiet-day F1 zero.
- Next evidence to collect before promotion: multi-seed LSTM-30 vs GRU-10,
  threshold selection over pooled regimes (leave-one-day-out across
  train+val days, not web-attack val alone), and quiet-attack features
  (host/packet level, R3) since aggregate states cannot rank web/infiltration
  attacks. Evaluation view unchanged: no rule is clearly defensible, so
  nothing new is presented as settled.
