# ADR-0081: Stages 4+5 predeclared — ridge-anchored residual transition model and generated-state risk

Date: 2026-12-26. Status: Accepted (protocol frozen before any
Stage 4/5 training or evaluation; champion `sentinelnet-ens5-v1`
untouched, no promotion, no live change). Programme 2 continuation
after Stage 2 packet ablations (ADR-0079) and Stage 3 no-packet-stream
decision (ADR-0080, **not reopened** by anything here), and after the
probabilistic GRU challenger assessment (ADR-0078, INCONCLUSIVE).

## Context / established evidence this builds on

- Packet block B−A negative in every model class on both validation
  days; retransmission = volume proxy; elastic-A regularised LR
  0.234 > elastic-B 0.226 on the covered surface, so future matched
  LR baselines must be regularised or justify otherwise (ADR-0080).
  C 5 s-subwindow content lead at ~1% coverage, ordering ~nothing,
  A+C below A. Packet stream closed; reopening criteria frozen in
  `docs/research/packet_aware_architecture.md`.
- Probabilistic GRU dynamics dev −1.5% vs ridge AR pooled
  (validation transition MAE 0.434 vs ridge 0.405, −7.3%), quiet-state
  penalty, validation risk PR-AUC 0.160 vs LR490 0.187. Its promotion
  assessment named the untested successor direction: residual/delta
  parameterisation anchored to the ridge-AR prediction so the learned
  component only models what linear dynamics miss, plus quiet-step
  awareness. Stages 4+5 test exactly that, on dev, exploratory.
- Exposed test days 28 Feb–2 Mar 2018 are never loaded (hard guard).
  No sealed partition exists; no gate here is a promotion gate and
  passing a dev gate promotes nothing. No early-warning, MITRE, or
  calibration claim will be made from these stages.

## Surfaces (frozen)

- **Primary surface** (dynamics + risk, comparable to probGRU):
  train 14/15/16/20/21 Feb 2018 (4,942 windows; 20/21 host block
  train-mean imputed, mask 0), validation 22/23 Feb (2,171 windows,
  web-attack regime, inverted vs train, ADR-0052). Windows 10×30 s
  history + 10 future states; horizons steps 1/2/4/10.
  Validation is the primary out-of-sample surface; per-day values are
  the honest unit (2 days ⇒ day-clustered CIs degenerate, reported
  labelled as such). Pooled dev (train+val, 7 days) is secondary,
  in-sample-dominated, reported only with that label and a 7-day
  day-clustered CI.
- **Packet/C diagnostic surface** (exploratory only): covered train
  14/15/16 Feb, validation 22/23 Feb, as Stage 2. This diagnostic
  cannot reopen the packet stream; only the ADR-0080 sealed criteria
  can. Its role is to bound any packet contribution to the residual.

## Hypotheses

- **H-D1 (anchoring)**: a learned residual on top of the ridge-AR
  anchor beats the anchor alone on transition states, because the
  anchor already captures linear persistence and the residual only
  needs the nonlinear remainder — the failure mode of probGRU
  (relearning linear dynamics at higher variance) is removed by
  construction (zero-init residual head ⇒ model starts exactly at
  the anchor).
- **H-D2 (quiet tax)**: a change-gate/hurdle (learned gate scaling
  the residual, residual-magnitude shrinkage penalty, zero-change
  mixture component in the probabilistic variant) reduces the
  quiet-state penalty relative to an ungated residual, without
  giving back transition gains. All thresholds/statistics train-only.
- **H-D3 (rollout training)**: multi-step free-running rollout loss
  (generated states fed back, steps 1/2/4) improves free-running
  stability at steps 2/4/10 vs one-step-only training, at no or
  small step-1 cost. Small hypothesis-driven variant set only; no
  sweep.
- **H-R1 (generated-state risk)**: risk readout trained on generated
  states from the residual transition model ranks sustained attack
  presence on validation at least at matched-LR level; the hybrid
  (matched LR features + trajectory-residual features, labelled
  baseline-plus-world-model, never "world model alone") is the
  variant with a plausible mechanism to exceed it, because LR sees
  observed history and trajectory features add simulated-future
  information LR cannot express.
- **H-P (packet bound, expected fail)**: packet24 / C-pooled features
  add ≥ +0.02 PR-AUC (risk) or ≥5% transition-MAE improvement
  (residual diagnostic) conditional on flow+host. Expected to fail
  given Stage 2/3; the deliverable is the bound, stated numerically.

## Stage 4 design (frozen)

State: 48 generated features (aggregate24 + host24) standardised with
train mean/std (clipped ±8), mask conditioned on, never generated.
Compact-23 subset (world-model v3 `COMPACT_IDX`) is the primary
dynamics surface for continuity with ADR-0077; full-48 secondary.

Anchor: ridge AR, alpha=1.0 fixed a priori (ADR-0054), unpenalised
intercept, fit train-only. Two anchor forms, both reported:
**direct** per-step ridge from last observed state (the strongest
simple baseline / gate comparator, identical recipe to probGRU
evaluation) and **iterated** one-step ridge rolled free-running
(the anchor inside the transition model). Persistence also reported.
ProbGRU numbers cited from its report (not rerun): validation
transition MAE 0.434, pooled dev −1.5% vs ridge.

Residual model: GRU (1 layer, hidden 96) over history inputs
[state, mask, Δstate] (97 dims, as probGRU), projection 97→96,
head zero-initialised. One-step transition
`S' = ridge1(S) + g · r(history)`, free-running rollout feeds
generated states back (mask carried from last observed / scenario).
Variants (5 seeds each, 42/1/7/123/2024, ensemble mean; fixed
40 epochs, AdamW lr 1e-3, wd 1e-4, batch 256, grad-clip 1.0, cosine;
final-epoch weights, **no validation checkpoint selection**):

- **V1 det-1step**: deterministic residual, smooth-L1 one-step loss.
- **V2 det-rollout**: V1 + free-running rollout loss at steps 1/2/4
  (weights 1/0.5/0.5; generated feedback = scheduled-sampling
  estimator, stop-gradient on sampled/generated inputs as probGRU).
- **V3 det-hurdle (primary dynamics variant, named in advance)**:
  V2 + change-gate `g∈[0,1]` (scalar per window-step, sigmoid head)
  scaling the residual + residual-magnitude shrinkage penalty
  λ=1e-3·mean|r|². Gate has no hand threshold; quiet/transition
  split for reporting uses train-q75 τ per step (train-only).
- **V4 prob-hurdle**: V3 form with Gaussian residual distribution
  (per-feature σ, clamped) + zero-change mixture component
  (π0 head; component centred at persistence, i.e. residual
  `S − ridge1(S)`, σ0 = train residual σ floor) trained by mixture
  NLL on one-step + rollout steps 1/2/4. Sampling M=32/member for
  uncertainty/coverage; predictive mean for MAE.

Metrics per variant + baselines, steps 1/2/4/10, validation per-day
and pooled, pooled-dev secondary: MAE/RMSE normalised (train-std
units), overall / transition-subset / quiet-subset (τ train q75),
per feature group (probGRU A/B/C/D + aggregate/host), compact-23 and
full-48; free-running stability (error growth step10/step1, fraction
of rollouts diverging beyond train q99.9 state norm); V4 NLL
(standardised space), interval coverage 50/80/95, predictive spread
growth step10/step1, ensemble vs trajectory spread separately.
Per-seed spread reported for every neural number.

Packet/C residual diagnostic (covered surface, exploratory): linear
ridge residual regression (alpha=10 fixed) from (a) packet24 last
state + history mean, (b) C pooled mean+max (48), (c) both, to the
direct-ridge residual at steps 1/2/4, compact-23; val transition-MAE
delta vs anchor per day. No neural packet arm; no stream reopening.

## Stage 5 design (frozen)

Primary dynamics feeder named in advance: **V3** generated
trajectories (deterministic ensemble-mean rollout); V4 sampled
trajectories secondary. Readout trained on train histories only
(generated states, stop-gradient into dynamics by construction —
dynamics frozen before readout training):

- **Standalone**: MLP readout on [generated state, Δ vs last
  observed, residual norm + gate + per-group generated-change norms,
  horizon embedding] → sustained-risk per horizon. 5 seeds matched
  to dynamics seeds, ensemble mean. Fixed 20 epochs, class-weighted
  BCE (train pos-weight), no validation selection.
- **Hybrid (baseline-plus-world-model)**: logistic regression
  (C=1.0, balanced, scaler train-only, per horizon) on flattened
  490 observed-history features **plus** trajectory-residual
  features at that horizon (generated state 48, Δ 48→ group norms
  and gate/residual summaries; exact feature list in code, frozen
  before training). Labelled accurately wherever reported.
- **Matched LR baselines, both reported**: LR490 (C=1.0 balanced,
  ADR-0054 recipe) and **elastic-A** (saga, l1_ratio 0.5, C by
  leave-one-train-day-out CV over {0.01,0.03,0.1,0.3,1.0}, never
  validation; Stage 2 recipe). **Primary comparator predeclared:
  elastic-A** (ADR-0080 baseline hygiene; the stronger baseline).
  Covered-surface elastic-A 0.234 cited for continuity; primary-
  surface elastic-A computed in-run.
- Sustained risk primary; onset exploratory and separate (onset
  labels, PR-AUC + prevalence, descriptive only, no lead-time claim).
- Metrics per horizon/day/family (validation family = web both days;
  stated, not padded): PR-AUC, ROC-AUC, precision/recall/F1/FPR at
  fixed 0.5, false alarms per benign-hour at 0.5, Brier, ECE-10bin.
  No threshold selection anywhere.
- Packet delta: assessed against Stage 2 evidence (elastic-B −
  elastic-A = −0.008 covered; B−A negative all classes) plus the
  Stage 4 residual diagnostic; bound stated numerically. No new
  packet risk arm is run (Stage 2 already ran it matched); running
  another would be repetition, not evidence.

## Gates (dev-exploratory; passing promotes nothing)

- **Dynamics gate**: primary variant V3 relative transition-subset
  compact-23 MAE improvement (mean steps 1/2/4, validation pooled)
  ≥ **5%** vs strongest baseline (direct ridge AR), with per-day
  deltas reported and day-clustered CI (2 val days, degenerate;
  7-day pooled-dev CI secondary) excluding 0 where meaningful.
  Also reported vs iterated ridge and persistence so anchoring value
  and rollout cost are separable.
- **Risk gate**: standalone and hybrid each vs primary comparator
  elastic-A: mean PR-AUC over horizons ≥ elastic-A **+ 0.02**
  (validation pooled), per-day deltas reported; vs LR490 also
  reported. Hybrid passing while standalone fails is a
  baseline-plus-world-model result and will be labelled exactly that.
- **Packet gate**: delta ≥ **+0.02** PR-AUC (risk, from Stage 2
  matched evidence) / ≥5% transition-MAE (residual diagnostic).
  Expected fail; bound reported.
- Quiet-tax check (reported, not gated): V3 quiet MAE vs persistence
  and vs V1/V2 — H-D2 verdict from this + transition retention.

## Stop rules / discipline

- Variant set is closed: V1–V4 as above. No architecture/epoch/lr
  sweep on validation. A bug fix (diagnose → fix → rerun identical
  protocol) is allowed and disclosed; a design change after seeing
  validation numbers requires a new ADR and is labelled post-hoc.
- If V3 dynamics gate fails by a wide margin on validation, Stage 5
  still runs as predeclared (risk-from-generated-states is a
  separate hypothesis; probGRU precedent), but no extra dynamics
  variants are added to chase it.
- Foreground, checkpointed per variant/seed, resumable; long runs
  checkpointed. Tests added for residual-model invariants (zero-init
  = anchor, feedback/no-future, gate bounds, mixture NLL finite,
  forbidden-day guard). Logical commits, authored as owner, push main.
- Status vocabulary in all reporting: packet/C features **exist**,
  were **extracted** and **consumed** in diagnostics; **incremental**
  and **validated** are claims that must be earned per gate above.
