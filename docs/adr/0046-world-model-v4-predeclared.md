# ADR-0046: World model v4 — fix checkpoint strangling, inert KL, anchor-blind decoder, predeclared

Date: 2026-12-22
Status: Accepted (predeclared before any v4 training/results; no promotion)

## Context

Owner directed 2026-12-22: "Fix it", after the v3 dynamics FAIL
(ADR-0045). V3 transition MAE vs persistence: step 1 0.545 vs
0.544, step 2 0.590 vs 0.589, step 4 0.614 vs 0.613, step 10
0.691 vs 0.688; overall/full-48/label-change also failed.
Damped persistence (one-parameter mean reversion, k chosen on
validation) beat both at every step: 0.531/0.569/0.600/0.661.
Learnable dynamics exist in this representation; v3 did not
learn even mean reversion. V3 forecasting: F1 0.685, ROC 0.905,
onsets 1/5, 80 episodes. Comparators unchanged: GRU+host 0.757,
SentinelNet 0.739, v2 0.732, champion 0.707, v1 0.685.

## Evidenced blockers (ADR-0045 diagnosis, plus one code-level)

1. **Checkpoint selection starves the decoder.** Best-validation
   composite checkpoints landed at epochs 1-3 of 60 because the
   composite is dominated by risk BCE under the validation
   regime shift (val loss ~4.8 -> ~13-15). The selected model
   is a barely-trained dynamics model.
2. **KL inert at free-bits floor** (0.64 nats = 0.01 x 64):
   clamped KL has zero gradient, so the rollout prior is barely
   trained toward the posterior.
3. **Risk gradients dominate** state gradients early; the latent
   is shaped for risk, not state content.
4. **Anchor-blind decoder (found in v4 design review of
   `world_model_v3.py`).** The residual decoder outputs
   `prev_compact + decoder(h, z)` but never receives
   `prev_compact` as input. Mean reversion (delta = -k * prev)
   is exactly the dynamics damped persistence proves exists,
   yet the decoder can only express it if (h, z) faithfully
   encodes the anchor value — the thing blockers 1-3 prevent
   it learning. The fix is a direct anchor skip into the
   decoder so delta can be a learned function of the state
   being reverted from.

## Decision: v4 changes, each tied to a blocker

Kept from v3: aggregate24+host24+mask 49 input (packet excluded,
W1 evidence), compact 23-dim moving predicted state (same
selection), transition-weighted rollout state loss (weight 4.0
above validation q75 taus), deterministic prior-mean rollout,
near-persistence decoder init, h=192, z=64, seeds
42/1/7/123/2024, 60 epochs total, AdamW lr 1e-3, batch 256,
grad-clip 1.0, locked protocol (5/2/3, val FPR<=5% thresholds).

1. **Two-stage training (blockers 1, 3).** Stage A (epochs
   0-39): dynamics objective only — reconstruction Huber 2.0,
   transition-weighted rollout state Huber 5.0, KL 0.1. No risk
   or intensity gradients touch the latent. Stage B (epochs
   40-59): freeze everything except the risk head; train risk
   BCE + intensity L1 (observed + rollout horizons, as v3) on
   the frozen dynamics. Risk can no longer strangle or reshape
   dynamics; dynamics can no longer be selected by risk loss.
2. **Dynamics checkpoint selection (blocker 1).** Stage A
   checkpoint = lowest validation transition-subset rollout
   MAE (mean over steps 1/2/4, transition = validation tau
   rule, deterministic prior-mean rollout, ensemble-of-one per
   seed). Stage B checkpoint = highest validation mean-horizon
   ROC. Both criteria are validation-only and stated here
   before training. Checkpoint epochs and the full validation
   dynamics curve are recorded per seed.
3. **Live KL (blocker 2).** Free-bits floor removed: KL term is
   0.1 * balanced KL with no clamp, so its gradient is live at
   every magnitude. Raw KL (nats, per step) is logged per epoch
   on train and validation and reported; a KL pinned at a
   constant would be reported as inert again, not hidden.
4. **Anchor-conditioned decoder (blocker 4).** Decoder input
   becomes (h, z, prev_compact); output layer still
   near-persistence initialised (std 0.01), so training starts
   at persistence and any mean-reversion coefficient must be
   earned from the state loss. During rollout prev_compact is
   the model's own previous prediction, matching evaluation.

## Sanity gate before full training

A smoke/short run (1 seed, reduced epochs, clearly labelled
not-a-result) must show: state loss decreasing, selected
stage-A checkpoint epoch > trivial (> 3), KL moving (not pinned),
and validation transition rollout MAE moving toward or below
validation damped persistence. If the gate shows the same
strangling, diagnose and fix before burning 5 seeds; any recipe
change after the gate requires amending this ADR before full
training, with the reason recorded.

## Predeclared evaluation (locked protocol, unchanged)

Forecasting: ensemble mean-over-horizons F1, ROC, PR, val ROC,
per-day h1, quiet h1, ECE, episodes total/false, onsets x/5,
per-seed spread, per-horizon degradation.

Dynamics (compact 23-dim, standardised, steps 1/2/4/10):
transition subset vs persistence AND damped persistence
(k per step validation-chosen from {0,0.1,...,0.5}, same
protocol as v3), plus overall compact, full-48
persistence-filled, and label-change diagnostics, with subset
sizes. Damped-persistence gap closure is reported per step
whether or not the criterion passes.

## Success / failure criteria (predeclared, not weakened)

- Dynamics learned: transition-subset rollout MAE below BOTH
  persistence and damped persistence at steps 1, 2 and 4.
  This is strictly harder than the v3 bar. If not met, v4 has
  still not demonstrably learned dynamics beyond mean
  reversion, whatever F1 says; report plainly with diagnosis
  and gap closure. No silent iteration to v5 in this run.
- Earns challenger consideration: dynamics PASS and F1 >= 0.707
  and quiet h1 >= 0.40 and episodes <= 42 and onsets >= 1/5.
- No test tuning, no seed/threshold/architecture
  retro-selection. Sustained-risk language; early-warning claim
  requires onsets >= 3/5.

## Consequences

- No promotion; final champion decision is the owner's after
  all model tests. Ensemble blend test remains separate and is
  not run here. Champion serving untouched; v4 labelled
  research/challenger in Evaluation with dynamics verdict
  on-panel.
- Foreground, resumable per-seed cache; interruptions are
  diagnosed, fixed and rerun.
