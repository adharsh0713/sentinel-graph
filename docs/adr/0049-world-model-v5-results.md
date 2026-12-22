# ADR-0049: World model v5 results — dynamics retained, readout recovery failed

Date: 2026-12-22
Status: Accepted (results of ADR-0048 predeclared design; no promotion)

## Context

ADR-0048 predeclared v5 before training: v4 dynamics frozen
bit-identical per seed, richer readout MLP on rollout features
[h, z, last observed 49, anchor, predicted, delta], 40 epochs
selected on validation mean PR-AUC, quiet-step delta shrinkage
alphas validation-chosen. Bars: dynamics PASS retained (beat
persistence AND damped persistence on transitions 1/2/4);
forecasting recovery F1 >= 0.707 with episodes <= 61.
Sanity gate passed (loss falling, val PR/ROC improving past
epoch 0, dynamics hash identical, val transition MAE below
damped at all steps). Full numbers:
`reports/world_model_v5.json`; readouts in
`models/world_model_v5/`.

## Dynamics verdict: PASS retained

Shrinkage alphas (validation ensemble): 0.9 at steps 1-8 and
10, 0.8 at step 9. Transition subset:

| Step | World model | Persistence | Damped | Overall vs persistence |
|---|---|---|---|---|
| 1 | 0.469 | 0.544 | 0.531 | 0.321 vs 0.323 (now beats) |
| 2 | 0.494 | 0.589 | 0.569 | 0.354 vs 0.357 (now beats) |
| 4 | 0.514 | 0.613 | 0.600 | 0.387 vs 0.371 (fails) |
| 10 | 0.575 | 0.688 | 0.661 | 0.440 vs 0.413 (fails) |

Dynamics PASS retained at every step, and shrinkage closed
the overall-MAE gap at steps 1/2 (v4 failed overall at all
steps). Overall at 4/10, full-48 at 4/10, and label-change
still fail. Unshrunk dynamics are in the report for comparison.

## Forecasting: recovery FAILED, plainly

Ensemble F1 **0.482** (bar 0.707; v4 0.566, v2 0.732,
champion 0.707), ROC 0.873, PR 0.835, val ROC 0.657,
quiet h1 0.520, ECE 0.193, **171 episodes** (9 false),
onsets **0/5**. Per-seed F1 mean 0.490, sd 0.059 (more stable
than v4's 0.193, uniformly mediocre). Readout best epochs
6/4/6/5/4 on validation PR — selection no longer peaks at
epoch 0-1, and validation ROC improved (0.640 -> 0.657), yet
test F1 fell and episodes exploded. Per-horizon F1 decays
0.594/0.555/0.450/0.329.

Diagnosis: ranking improved (ROC 0.843 -> 0.873, PR
0.798 -> 0.835) but threshold transfer got worse. The wider
readout fits train-regime risk cues (including the raw last
observed state) that do not transfer across the validation
regime shift; validation-chosen thresholds land far from
test operating points, producing many short alert episodes.
Readout capacity was not the binding constraint; regime
transfer is. The frozen dynamics latent plus any readout
trained on train days has now failed twice (v4, v5) to
recover v2's jointly-trained F1 0.732, while v2/v3 joint
training failed dynamics. The tension is real in this
architecture and dataset; v5 resolved it in favour of
dynamics, as predeclared, and paid for it.

## Judgement against predeclared criteria (ADR-0048)

- Dynamics retained: **PASS**, with overall-MAE improvement
  at steps 1/2 from shrinkage.
- Forecasting recovery (F1 >= 0.707, episodes <= 61):
  **FAIL** on both (0.482, 171).
- Challenger consideration: **not earned**.
- No test tuning or retro-selection. No silent v6.

## Consequences

- No promotion. Champion untouched. V5 labelled
  research/challenger in Evaluation with dynamics PASS and
  forecasting failure on-panel.
- Best world model by validation ROC for the ensemble blend
  (next predeclared ADR) is v5 (val ROC 0.657 vs v4 0.640,
  v2 0.603) — member choice by validation only, as specified
  before blend evaluation, despite v5's poor test F1.
