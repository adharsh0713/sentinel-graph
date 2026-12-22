# ADR-0047: World model v4 results — dynamics PASS on transitions, forecasting regressed

Date: 2026-12-22
Status: Accepted (results of ADR-0046 predeclared design; no promotion)

## Context

ADR-0046 predeclared v4 before any v4 training, owner-directed
"Fix it" after the v3 dynamics FAIL (ADR-0045). Fixes: two-stage
training (dynamics-only stage A, 40 epochs; frozen risk-head
stage B, 20 epochs), checkpoint selection on validation
transition rollout MAE (stage A) and validation mean-horizon ROC
(stage B) instead of the risk-dominated composite that selected
epochs 1-3 in v3, free-bits KL floor removed, and an
anchor-conditioned decoder (prev_compact is now a decoder input,
so mean reversion delta = -k*prev is directly expressible).
Dynamics bar was raised, not lowered: beat BOTH persistence and
damped persistence on the transition subset at steps 1/2/4.
Locked protocol unchanged. Full numbers:
`reports/world_model_v4.json`; checkpoints in
`models/world_model_v4/`.

Sanity gate (ADR-0046) passed before full training: state loss
fell monotonically, best validation epoch 11 of 12 gate epochs,
KL moved (0.186 -> 0.010 -> 0.023), validation transition MAE
below validation damped persistence at every step from epoch 1.

## Dynamics verdict: PASS (predeclared criterion)

Transition subset (compact 23-dim state, standardised space):

| Step | n | World model | Persistence | Damped persistence (val k) | Gap to damped |
|---|---|---|---|---|---|
| 1 (30s) | 743 | 0.466 | 0.544 | 0.531 (k=0.3) | -0.064 |
| 2 (60s) | 798 | 0.494 | 0.589 | 0.569 (k=0.4) | -0.075 |
| 4 (120s) | 842 | 0.518 | 0.613 | 0.600 (k=0.5) | -0.083 |
| 10 (300s) | 768 | 0.583 | 0.688 | 0.661 (k=0.5) | -0.078 |

The model beats persistence by 14-16% and damped persistence by
12-14% on transition steps, at every step including step 10.
This is the first version (v1/v2/v3 all failed) that demonstrably
learned transition dynamics beyond copying and beyond
one-parameter mean reversion, where the state actually changes.

Honest limits, reported regardless:

- **Overall compact MAE still fails** at every step (step 1:
  0.326 vs persistence 0.323; step 10: 0.461 vs 0.413), as do
  the full-48 persistence-filled diagnostic and the label-change
  subset. On quiet steps the learned deltas are still a net
  noise tax; the dynamics win is concentrated exactly where
  ADR-0044 hypothesised it would be, and nowhere else.
- The transition criterion was predeclared in ADR-0044 and kept
  (harder) in ADR-0046, so this is not goalpost movement; but
  "dynamics learned" means transition dynamics, not uniform
  state prediction superiority.

Mechanism evidence that the fixes, not luck, did it:

- Stage-A selected epochs: 37/24/14/28/30 (v3: 1-3). The decoder
  actually trained.
- KL was live: per-seed train KL fell from 0.16-0.23 to a
  0.009-0.010 minimum and settled ~0.016-0.018, never pinned at
  a floor. Note KL magnitude is small: prior and posterior are
  close, so the latent carries limited per-step surprise; the
  anchor-conditioned decoder and GRU state do much of the work.
- Validation transition MAE at selection: 0.442-0.447 per seed,
  far below validation damped persistence (~0.53 step-1), and
  the test transition result confirmed it out of sample.

## Risk metrics (ensemble, mean over horizons unless noted)

- F1 0.566, ROC 0.843, PR 0.798, val ROC 0.640, ECE 0.165
- Per-horizon F1: 30s 0.571, 60s 0.564, 120s 0.579, 300s 0.548
- Per-day h1 F1: 28 Feb 0.714, 1 Mar (infiltration) 0.414,
  2 Mar (botnet) 0.573; quiet h1 0.564
- Alert episodes (h1): 69 total, 7 false; onsets 1/5
- Onset risk trajectory (mean): -60s 0.402, -30s 0.396, +0s
  0.374, +30s 0.390, +60s 0.406, +120s 0.415. Sustained-risk
  signal, not early warning (1/5 below the predeclared 3/5 bar).
- Per-seed F1: mean 0.482, sd 0.193, range 0.184-0.673
  (42: 0.429, 1: 0.673, 7: 0.184, 123: 0.501, 2024: 0.625);
  per-seed ROC mean 0.817, val ROC mean 0.629, quiet h1 mean
  0.392, episodes mean 66.2, onsets 0/5, 0/5, 0/5, 1/5, 1/5.

Forecasting regressed against v3 (F1 0.685 -> 0.566, ROC
0.905 -> 0.843) even though val ROC improved (0.614 -> 0.640).
Diagnosis: stage B selects the risk head on validation ROC,
which peaks at epochs 0-1 for 4 of 5 seeds, so the risk head is
barely trained and per-seed operating points are unstable (seed
7 collapses to F1 0.184). Dynamics-first training bought real
dynamics at a real forecasting cost: the latent is now shaped
for state content, and a 20-epoch frozen-head readout selected
on a regime-shifted validation set does not recover v3's risk
ranking. The two objectives are in genuine tension in this
architecture; v4 resolved it in favour of dynamics, as directed.

## Comparators

| Model | F1 | Quiet h1 | Onsets | Episodes | Dynamics |
|---|---|---|---|---|---|
| GRU+host full-coverage | 0.757 | 0.674 | 1/5 | 39 | n/a |
| SentinelNet full-coverage | 0.739 | 0.623 | 1/5 | 42 | n/a |
| World model v2 | 0.732 | 0.656 | 1/5 | 61 | FAIL |
| Champion sentinelnet-ens5-v1 | 0.707 | 0.213 | 0/5 | 16 | n/a |
| World model v3 | 0.685 | 0.659 | 1/5 | 80 | FAIL |
| World model v1 | 0.685 | 0.620 | 1/5 | 54 | FAIL |
| **World model v4 (this ADR)** | **0.566** | **0.564** | **1/5** | **69** | **PASS (transitions)** |

## Judgement against predeclared criteria (ADR-0046)

- Dynamics learned (transition subset vs persistence AND damped
  persistence, steps 1/2/4): **PASS**, by wide margins, also at
  step 10. Overall/full-48/label-change diagnostics fail and
  are reported above.
- Earns challenger consideration (dynamics PASS and F1 >= 0.707
  and quiet >= 0.40 and episodes <= 42 and onsets >= 1/5):
  **not earned** — F1 0.566 < 0.707 and episodes 69 > 42,
  despite dynamics PASS, quiet and onsets clearing their bars.
- No test tuning, no seed/threshold/architecture
  retro-selection. No silent v5 iteration in this run. The
  evidenced next question, for a future predeclared design, is
  whether risk readout can be recovered without re-strangling
  dynamics (e.g. longer stage B with dynamics-checkpoint
  anchoring, or risk head on decoder deltas), and whether
  quiet-step delta shrinkage can close the overall-MAE gap.

## Consequences

- No promotion. Final champion decision is the owner's, after
  all model tests; the ensemble blend test remains separate and
  was not run here. Champion serving untouched; v4 labelled
  research/challenger in the Evaluation view with the dynamics
  PASS (transitions) and overall-MAE failure on-panel.
- Training ran foreground, resumable per-seed cache, no
  interruptions; 5 seeds completed and cached.
