# ADR-0061: Cross-fit threshold calibration — results

Date: 2026-12-22
Status: Accepted (results of ADR-0060 predeclared protocol;
DANN not triggered; no promotion; calibration branch closed)
Report: `reports/threshold_crossfit.json`;
script: `scripts/threshold_crossfit.py`.
Inner leave-one-day-out grouped CV inside each LOFO fold,
V6-shrunk same config, seeds 42/1/7, 30 inner trainings,
resumable cache. Held scores: existing ADR-0056 ensemble.

## Step 2 audit: saturation confirmed

Pooled-across-horizons quantiles, in-sample vs OOF:

| Fold | In-sample q50/q90/q99/q99.9 | OOF q50/q90/q99/q99.9 | KS |
|---|---|---|---|
| Brute-force | 0.009/0.981/1.000/1.000 | 0.047/0.576/0.988/0.999 | 0.232, p~0 |
| DoS | 0.012/0.998/1.000/1.000 | 0.005/0.667/0.672/0.963 | 0.195, p~1e-213 |
| DDoS | 0.004/0.995/0.999/0.999 | 0.022/0.686/0.997/0.998 | 0.212, p~1e-222 |

OOF is unsaturated (q90 0.58-0.69 vs in-sample 0.98-1.00);
KS significant in every fold. Saturation hypothesis
stands; OOF ROC h1 0.748/0.779/0.862 vs in-sample
0.999/0.999/1.000. Proceeded to thresholds as predeclared.

## Held-fold results, OOF alarm-rate thresholds

| Fold | ROC | Onset AUC | F1 @1% | F1 @5% | F1 @10% | Realised alarm @5% | Onsets @5% |
|---|---:|---:|---:|---:|---:|---:|---:|
| Brute-force | 0.878 | 0.636 | 0.675 | 0.659 | 0.656 | 20.1% | 1/2 |
| DoS | 0.934 | 0.513 | 0.663 | 0.663 | 0.663 | 6.9% | 0/6 |
| DDoS | 0.545 | 0.841 | 0.000 | 0.000 | 0.145 | 0.0% | 0/11 |

Mean h1 F1: 0.446 @1%, **0.440 @5%**, 0.488 @10%.
Day-bootstrap (governing) 95% CI mean F1 @5%:
[0.340, 0.524]; window-bootstrap (optimistic):
[0.415, 0.464]. OOF thresholds @5%: brute 0.663,
DoS 0.667, DDoS 0.995 (in-sample: 0.997/0.999/0.997).
Conformal alpha=0.05: F1 0.656/0.663/0.110 at realised
alarm 20.4%/6.9%/7.5%.

## Above-oracle branch: leakage audit clean

Mean F1 @5% 0.440 exceeds oracle 0.310 by 0.130, which
triggered the pre-registered leakage audit before
reporting. Audit (in report): every inner split is
day-disjoint, held-family days are disjoint from all
inner train/val days, normalisation/taus inner-train
only, thresholds from OOF fold-train scores only.
**No leakage found.** The above-oracle reading is
explained without leakage: the oracle matched realised
alarm at 5% per fold, while cross-fit realised alarm
@5% target is 20.1%/6.9%/0.0% — thresholds pooled across
horizons plus OOF-to-held score shift make the realised
h1 alarm rate unlike the oracle's matched 5%. The
comparison is not like-for-like; 0.440 is not a claim of
beating a matched-alarm oracle.

## OOF vs held shift: two failure modes separated

KS OOF vs held (pooled): brute 0.175, DoS 0.137,
DDoS 0.247. Median shift (held - OOF): -0.033/-0.002/
-0.017. Brute-force and DoS: saturation fixed, collapse
gone (F1 0.66 both, was 0.668/0.000 with in-sample
thresholds; DoS recovered fully), at the cost of
realised alarm overshoot on brute-force. DDoS: family
score-distribution shift remains — OOF @5% threshold
0.995 still collapses realised alarm to 0.0% and F1 to
0.000; only @10% (threshold 0.686) fires, F1 0.145,
onsets 6/11. Cross-fit cannot fix the DDoS shift.

## Calibration (temperature/Platt fit on OOF)

Temperature 1.72/2.71/1.60. Held ECE before -> temperature
-> Platt: brute 0.175 -> 0.131 -> 0.176; DoS 0.042 ->
0.086 -> 0.076; DDoS 0.169 -> 0.153 -> 0.135. Held Brier:
0.179 -> 0.158 -> 0.170; 0.061 -> 0.068 -> 0.063;
0.150 -> 0.145 -> 0.130. Mixed transfer; no recalibrator
adopted.

## Verdict vs ADR-0060 decision table

No single branch cleanly: saturation fixed for
brute-force/DoS (ranking plus alarm overshoot, not the
oracle-matched operating point), family shift persists
on DDoS. Recorded as partial, per ADR-0060. DANN not
triggered under any outcome and remains parked until
DDoS ROC day-bootstrap CI excludes 0.5 (more DDoS days,
not a threshold rule). Calibration branch closes after
this one iteration; model work stops; remaining effort
to deliverables. Adaptive per-day/per-host normalisation
is the named next threshold iteration only if reopened
by pre-registration. Sustained-risk language only; no
early-warning claim; no promotion; champion unchanged.
