# ADR-0048: World model v5 — recover risk readout, keep v4 dynamics, predeclared

Date: 2026-12-22
Status: Accepted (predeclared before any v5 training/results; no promotion)

## Context

Owner directed 2026-12-22: "Do next", after v4 dynamics PASS
(ADR-0047). V4 transition MAE beat persistence and damped
persistence at steps 1/2/4/10 (0.466/0.494/0.518/0.583 vs
damped 0.531/0.569/0.600/0.661), but forecasting regressed:
ensemble F1 0.566 (v2 0.732, v3 0.685, champion 0.707),
ROC 0.843, quiet 0.564, ECE 0.165, 69 episodes, onsets 1/5,
per-seed F1 sd 0.193 with seed 7 at 0.184. Diagnosis
(ADR-0047): stage B trained only the small risk head
(h+z -> 128 -> 2) on frozen dynamics and selected it on
validation mean ROC, which peaked at epochs 0-1 for 4/5 seeds,
so the readout was barely trained and operating points were
unstable. Overall compact MAE still failed (quiet-step deltas
are a net noise tax).

## Decision: v5 changes, each tied to the diagnosis

1. **Dynamics frozen bit-identical to v4.** V5 loads each seed's
   v4 checkpoint (`models/world_model_v4/seed_*.pt`; stage B
   never altered dynamics parameters) and freezes every
   dynamics parameter. No partial unfreezing: the evidenced
   failure was readout capacity/selection, not dynamics, and
   unfreezing risks re-strangling the one proven result.
   Dynamics are re-evaluated and must re-pass; they are not
   assumed.
2. **Richer readout.** A new MLP readout replaces the v4 risk
   head. Per horizon step its input is [h, z, last observed
   full 49-dim state, anchor compact state, predicted compact
   state, predicted delta] (374 dims), hidden 128 -> 64,
   dropout 0.1, outputs risk logit + intensity. The v4 head
   saw only (h, z); the readout now sees what the world model
   predicts will change, plus the observed state directly.
   Trained on train-split rollout features at horizons
   1/2/4/10 (shared MLP, horizon as samples), BCE with the
   locked pos_weight + intensity L1, AdamW lr 1e-3,
   weight decay 1e-2, batch 512, 40 epochs, cosine decay.
3. **Selection on validation PR, not ROC.** Checkpoint =
   highest validation mean-horizon PR-AUC. Validation ROC
   peaked at epoch 0-1 in v4 and is regime-shifted; PR is
   more sensitive to the rare positive class the threshold
   rule operates on. Validation ROC curve is recorded too.
   Fixed 40-epoch budget; no test-based selection.
4. **Quiet-step delta shrinkage (dynamics calibration).**
   Predicted compact states are shrunk toward the anchor:
   pred' = anchor + alpha_step * (pred - anchor), alpha per
   step from {1.0, 0.9, 0.8, 0.7, 0.6, 0.5} chosen on
   validation to minimise overall compact MAE subject to
   validation transition MAE worsening by at most 0.01 vs
   alpha=1. Chosen alphas recorded before test evaluation.
   Risk readout features use unshrunk predictions; shrinkage
   affects only reported predicted states/dynamics.

Kept: agg24+host24+mask input, compact 23-dim state, taus and
damped k from validation (same protocol), seeds
42/1/7/123/2024, locked protocol (5/2/3, val FPR<=5%
thresholds), deterministic prior-mean rollout.

## Sanity gate before full training

1 seed, 10 readout epochs, labelled not-a-result: readout
training loss decreasing, validation PR improving over epoch 0,
dynamics parameters hash-identical to the v4 checkpoint, and
validation transition MAE (with shrinkage alphas chosen on
validation) below validation damped persistence. If the gate
fails, diagnose and amend this ADR before full training.

## Predeclared evaluation and bars

Forecasting: ensemble mean-over-horizons F1, ROC, PR, val ROC,
per-day h1, quiet h1, ECE, episodes total/false, onsets x/5,
per-seed spread. Dynamics: same report as v4 (transition vs
persistence AND damped at 1/2/4/10, overall, full-48,
label-change), with shrinkage alphas stated.

- Dynamics retained: transition MAE below BOTH persistence and
  damped persistence at steps 1, 2, 4 (same bar as v4).
- Forecasting recovery (primary bar): ensemble F1 >= 0.707
  (champion level) with episodes <= 61 (v2 level). Stretch:
  F1 >= 0.732 (v2 level). Below 0.707 is a plain failure to
  recover, reported as such.
- Earns challenger consideration: dynamics PASS and
  F1 >= 0.707 and quiet >= 0.40 and episodes <= 42 and
  onsets >= 1/5 (unchanged from ADR-0046).
- No test tuning, no seed/threshold/architecture
  retro-selection. Sustained-risk language; early-warning
  claim requires onsets >= 3/5.

## Consequences

- No promotion; owner's decision after all model tests.
  Ensemble blend test follows as its own predeclared ADR.
  Champion serving untouched; v5 labelled research/challenger
  in Evaluation with dynamics verdict and forecasting on-panel.
- Foreground, resumable per-seed cache; interruptions are
  diagnosed, fixed and rerun.
