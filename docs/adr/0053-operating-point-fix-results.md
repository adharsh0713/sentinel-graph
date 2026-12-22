# ADR-0053: Operating-point fix results — blend passes all bars, v5 alone still fails F1

Date: 2026-12-22
Status: Accepted (results of ADR-0052 predeclared fix; no promotion)

## Context

ADR-0052 diagnosed the v5/blend failure as inverted validation
regime transfer: validation benign scores higher and validation
attack scores lower than test, so validation-selected thresholds
landed far too high (precision 0.95-0.97, recall strangled).
Predeclared fix, committed before evaluation: fixed threshold 0.5
all horizons/models, equal blend weights, episode merging gap
<= 3 windows (raw reported), same rule for all comparators,
old-protocol numbers alongside. Cached ensemble scores only, no
retraining. Full numbers: `reports/operating_point_fix.json`.

## Results (fixed threshold 0.5; old protocol in brackets)

| Model | F1 | ROC | Quiet | Episodes merged (raw) | Onsets |
|---|---|---|---|---|---|
| GRU+host full | 0.766 [0.757] | 0.903 | 0.699 | 47 (59) [39] | 2/5 |
| SentinelNet full | 0.768 [0.739] | 0.913 | 0.681 | 51 (74) [42] | 2/5 |
| World model v2 | 0.770 [0.732] | 0.884 | 0.673 | 61 (92) [61] | 1/5 |
| World model v4 | 0.690 [0.566] | 0.843 | 0.623 | 40 (73) [69] | 1/5 |
| World model v5 | 0.554 [0.482] | 0.873 | 0.626 | 40 (150) [171] | 1/5 |
| **Blend equal (GRU+SentinelNet+v5)** | **0.794 [0.682]** | **0.914** | **0.706** | **39 (67) [95]** | 1/5 |
| Blend equal v2 (exploratory) | 0.777 [0.750] | 0.911 | 0.703 | 44 (73) [35] | 2/5 |

Per-day h1 F1, primary blend: 28 Feb 0.780, 1 Mar 0.631,
2 Mar 0.883. Per-seed fixed-threshold F1: v5 mean 0.557 sd 0.074,
v4 0.628 sd 0.064, v2 0.741 sd 0.031 (ensemble-mean scores are
the reported unit for GRU/SentinelNet; per-seed scores were not
cached for those arms).

## Judgement against predeclared bars (ADR-0052)

- Primary blend F1 >= 0.757: **PASS** (0.794, also above every
  member under the same fixed rule: best member v2 0.770).
- Primary blend merged episodes <= 42: **PASS** (39; raw 67).
- Primary blend onsets >= 1/5: **PASS** (1/5).
- V5 alone F1 >= 0.707: **FAIL** (0.554). Episodes <= 61: PASS
  (40 merged). V5's score scale sits below 0.5 (test pos median
  0.664, val pos median 0.123); a single fixed threshold cannot
  rescue a readout whose scale is regime-shifted, even though
  averaging with GRU/SentinelNet rescales it into a working blend.
  Readout recovery as a standalone model remains failed; the
  blend is where v5's ranking diversity pays.
- Dynamics: unchanged by construction; v5 dynamics PASS retained.

Diagnosis confirmed: removing the inverted validation signal from
operating-point selection recovered F1 for every model
(+0.01 to +0.12) and the blend now beats its best member, which
validation weighting and validation thresholds prevented.

## Caveats

- Fixed 0.5 is a new operating-point protocol, declared in
  ADR-0052 before evaluation; old-protocol numbers remain the
  record for ADR-0037/0049/0051 comparisons. Episode counts under
  the new rule are merged counts; raw counts are in the report
  and are higher (blend 67 raw vs 39 merged).
- Onsets remain 1/5 for the blend: sustained-risk forecasting,
  not proven early warning. No generalisation claim changes.
- Serving the blend would require serving three models and
  adopting the fixed-threshold protocol in production; that is
  part of the owner's promotion decision, not made here.

## Consequences

- No promotion. Champion untouched. Rows served in Evaluation
  via /metrics (`operating_point_fix`).
- Updated promotion table in the run report. Remaining:
  owner's promotion decision, PS deliverables.
