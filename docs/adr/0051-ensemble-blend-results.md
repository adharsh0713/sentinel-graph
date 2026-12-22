# ADR-0051: Ensemble blend results — validation weighting degenerates, blend does not beat best member

Date: 2026-12-22
Status: Accepted (results of ADR-0050 predeclared design; no promotion)

## Context

ADR-0050 predeclared the blend before evaluation: GRU+host
full-coverage + SentinelNet full-coverage + world model v5
(best world model by validation ROC), simplex weights chosen
on validation mean PR-AUC, equal weights as control, locked
thresholds. Member scores for GRU/SentinelNet were regenerated
by identical recipe/seeds and reproduced ADR-0037 exactly
(GRU+host ensemble F1 0.757, SentinelNet 0.739). Full numbers:
`reports/ensemble_blend.json`.

## Results

| Model | F1 | ROC | PR | Val ROC | Quiet | ECE | Episodes | Onsets |
|---|---|---|---|---|---|---|---|---|
| GRU+host full | 0.757 | 0.903 | 0.869 | 0.582 | 0.674 | 0.126 | 39 | 1/5 |
| SentinelNet full | 0.739 | 0.913 | 0.876 | 0.589 | 0.623 | 0.163 | 42 | 1/5 |
| World model v5 | 0.482 | 0.873 | 0.835 | 0.657 | 0.520 | 0.193 | 171 | 0/5 |
| Blend, validation-weighted | 0.482 | 0.873 | 0.835 | 0.657 | 0.520 | 0.193 | 171 | 0/5 |
| Blend, equal weights (control) | 0.682 | 0.914 | 0.883 | 0.604 | 0.637 | 0.086 | 95 | 1/5 |

Validation-chosen weights degenerated to (0, 0, 1): v5 alone.
On validation days v5 ranks best (val ROC 0.657 vs 0.582/
0.589), so PR-maximising simplex search puts all weight on
the member that transfers worst to test. This is the same
validation regime shift that broke threshold transfer in
ADR-0020 and readout selection in v4/v5, now breaking weight
selection. It was not overridden: choosing weights by test,
or capping v5's weight after seeing this, would be test
tuning.

The equal-weight control shows real ranking diversity value:
ROC 0.914 and PR 0.883 are the best of any row, ECE 0.086
the best calibration. But thresholded F1 0.682 is below the
best member (0.757) and episodes 95 far exceed the 42 bar.
Ranking gains do not survive validation-chosen thresholds.

## Judgement against predeclared bars (ADR-0050)

- Blend beats best member: **FAIL** (validation-weighted
  0.482 and equal-weight 0.682, both below GRU+host 0.757).
- Challenger consideration: **not earned** (episodes).
- No retro-selection of weights, members, or thresholds.

## Consequences

- No promotion. Champion untouched. Blend rows served in
  Evaluation via /metrics decision rows.
- All predeclared model tests in the current programme are
  now complete: full-coverage host arms, GNN, packet arms,
  world models v1-v5, ensemble blend. The promotion decision
  is the owner's, with the decision table in the run report.
- Evidenced open problem, unchanged across ADRs 0020/0047/
  0049/0051: validation days do not resemble test days, so
  every validation-selected operating point (threshold,
  checkpoint, readout, blend weight) transfers poorly.
  Ranking metrics transfer; operating points do not.
