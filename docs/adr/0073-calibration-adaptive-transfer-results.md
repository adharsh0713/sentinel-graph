# ADR-0073: W5 calibration transfer, per-day adaptive threshold — results

Date: 2026-12-23
Status: Accepted (results of ADR-0072 predeclared protocol;
FAIL, calibration-transfer branch closed; no promotion;
test sealed throughout, LOFO only)
Report: `reports/calibration_adaptive.json`;
script: `scripts/calibration_adaptive.py`;
tests: `tests/test_calibration_adaptive.py` (7 passed).

## Step 1: shift diagnostic first (OOF vs held)

Pooled rows reproduce ADR-0061 exactly (KS 0.175/0.137/0.247,
median shift -0.032/-0.002/-0.017), confirming the same
scores. The shift lives in the upper tail, not the median:
h1 median shifts are -0.008/-0.003/-0.004 while h1 q90
shifts are +0.463 (brute-force) / -0.274 (DoS) / -0.238
(DDoS) — exactly the region a 5% alarm threshold sits in.

| Fold | KS pooled | KS h1 | Median shift h1 | q90 shift h1 |
|---|---:|---:|---:|---:|
| Brute-force | 0.175 | 0.175 | -0.008 | +0.463 |
| DoS | 0.137 | 0.187 | -0.003 | -0.274 |
| DDoS | 0.247 | 0.417 | -0.004 | -0.238 |

Per held day (h1): DoS days disagree in sign (Thu-15 q90
shift -0.413, Fri-16 +0.285); DDoS Wed-21 is extreme
(KS 0.788, q90 shift -0.620, n=703) vs Tue-20 (KS 0.237,
-0.063, n=1421). Shift is day-level, not only family-level,
which is the premise the adaptive rule was testing.

## Step 2: adaptive vs matched-alarm oracle, primary alpha 5%

Oracle recomputed from held quantiles reproduces ADR-0059
(F1 @5% 0.249/0.555/0.126, mean 0.310). Quantile variant,
60-window warm-up abstention counted as no-alarm:

| Fold (ROC, onset AUC) | Oracle F1 | N=120 F1 (alarm, onsets) | N=240 F1 (alarm, onsets) | N=480 F1 (alarm, onsets) |
|---|---:|---|---|---|
| Brute-force (0.878, 0.636) | 0.249 | 0.245 (8.1%, 1/2) | 0.335 (9.7%, 1/2) | 0.229 (6.9%, 1/2) |
| DoS (0.934, 0.513) | 0.555 | 0.352 (12.3%, 1/6) | 0.433 (10.1%, 1/6) | 0.484 (9.7%, 1/6) |
| DDoS (0.545, 0.841) | 0.126 | 0.127 (19.2%, 2/11) | 0.209 (13.2%, 3/11) | 0.350 (4.0%, 7/11) |

Oracle-minus-adaptive F1 gaps: N=120: +0.004/+0.203/-0.000;
N=240: -0.087/+0.122/-0.082; N=480: +0.020/+0.071/-0.223.
Day-clustered 95% CIs @5% (governing; brute-force single
day, degenerate point CI, unresolved at day level): DoS
N=120 [0.300, 0.415], N=240 [0.303, 0.588], N=480
[0.363, 0.625]; DDoS N=120 [0.116, 0.132], N=240
[0.177, 0.230], N=480 [0.242, 0.484]. Mean-over-folds F1
@5%: N=120 0.241 [0.220, 0.264], N=240 0.326
[0.272, 0.384], N=480 0.354 [0.278, 0.446] (oracle mean
0.310; not budget-matched, see below).

Budget honesty: realised alarm overshoots the 5% target
in 8 of 9 cells (6.9-19.2%, i.e. 1.4-3.8x), because scores
rise into attack episodes against a trailing mostly-benign
window. F1 cells above the oracle (brute-force N=240, DDoS
N=120/240) are therefore not like-for-like wins, the same
trap as ADR-0061. The one budget-clean strong cell is DDoS
N=480: F1 0.350 at 4.0% realised alarm, onsets 7/11 —
adaptive adaptation does rescue the fold that collapsed
under fixed OOF thresholds (ADR-0061 F1 0.000 @5%).

Descriptive alphas (quantile variant, F1 / realised alarm):
@1% oracle 0.056/0.157/0.108 vs adaptive ranges
0.078-0.146 / 0.227-0.305 / 0.059-0.177 at alarm
2.8-4.2% / 3.7-5.6% / 1.7-15.2%; @10% oracle
0.439/0.703/0.098 vs 0.350-0.484 / 0.383-0.572 /
0.162-0.384 at alarm 12.1-16.3% / 14.5-17.8% /
6.8-22.7%. Full grid in the JSON report. Onset recall
stays low except DDoS N=480 (7/11 @5%); no early-warning
claim (ADR-0055 chance caveat stands).

Conformal variant (within-day exchangeability stated in
ADR-0072, expected violated, no coverage claimed): @5%
F1 brute 0.231/0.322/0.218, DoS 0.341/0.436/0.472, DDoS
0.108/0.204/0.349 at N=120/240/480, realised alarm
slightly below the quantile variant everywhere. Same
verdict pattern; the finite-sample correction does not
change the conclusion.

## Verdict vs ADR-0072 pre-registered rule

**FAIL: not transferable without local labels.** No single
predeclared N is within 0.03 of the matched-alarm oracle
on all folds at 5%: DoS misses at every N (best gap
+0.071 at N=480, despite ~2x alarm-budget overshoot), so
the bounded claim "requires a local unlabeled adaptation
window N" is not earned. Per ADR-0072 there is no further
iteration: no new N, warm-up, or variant is tried, and
sensitivity cells cannot rescue the verdict.

Bound recorded: a 480-window (4h) unlabeled trailing
window lifts the collapsed DDoS fold to F1 0.350 at 4.0%
alarm (day CI [0.242, 0.484], 2 days), but the same rule
does not transfer uniformly across families/days and does
not control realised alarm rate under within-day
nonstationarity. Calibration-transfer branch closes.
Sustained-risk language only; no promotion; champion
unchanged.
