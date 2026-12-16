# ADR-0028: Calibration regime work — predeclared criteria

Date: 2026-12-16
Status: Accepted (findings; no recalibrator adopted)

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

## Results (reports/calibration_regime.json)

Raw per-regime ECE (mean horizons): validation days 0.064–0.092;
quiet test days 0.107–0.180; loud botnet day 0.145 (GRU+host) /
0.210 (SentinelNet). Models under-predict everywhere on test
(mean predicted 0.07–0.12 vs prevalence 0.24–0.28 quiet;
0.49–0.52 vs 0.67 loud): miscalibration is prevalence/regime shift,
not a monotone score distortion a recalibrator can undo.

| Recalibrator | GRU+host ECE | SentinelNet ECE | F1 change |
|---|---|---|---|
| raw | 0.149 | 0.143 | — |
| temperature, val | 0.129 | 0.149 | 0.000 |
| Platt, val | 0.229 | 0.228 | 0.000 |
| isotonic, val | 0.275 | 0.283 | −0.65 |
| temperature, pooled | 0.167 | 0.169 | 0.000 |
| Platt, pooled | 0.201 | 0.222 | 0.000 |
| isotonic, pooled | 0.226 | 0.259 | −0.04/−0.00 |

No recalibrator met the predeclared criteria (ECE −0.03 both models,
Brier not worse, F1 −≤0.01). Monotone recalibrators leave F1 unchanged
when thresholds are re-chosen (rank-preserving), so the failure is
purely calibration transfer: validation-fitted mappings encode
validation prevalence and hurt under test prevalence. Pooled fitting
is worse than val-only, consistent with in-sample optimism.

## Verdict

**No recalibrator adopted.** Raw probabilities stay, labelled with
per-regime ECE (quiet ~0.14–0.15, loud ~0.15–0.21). Honest
calibration requires labelled data from the deployment regime
(recent-window recalibration in production), not a different attack
mix. Same conclusion as ADR-0013, now for host-arm ensembles.
