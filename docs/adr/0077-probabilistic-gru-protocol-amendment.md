# ADR-0077: Probabilistic GRU protocol amendment — frozen before sealed access

Date: 2026-12-26
Status: Accepted (**protocol amendment**, pre-registration for the
ADR-0076 challenger; written before any challenger training and
before any sealed data was accessed, downloaded, or designated;
results in a future ADR, whatever they are)

## Amendment statement

The probabilistic GRU challenger (ADR-0076,
`docs/research/probabilistic_gru_design.md`) was **not in the
original preregistration** — not in the gap-closure programme
ADR-0064–0075, not in the world-model predeclares ADR-0039–0056.
This ADR is a dated amendment that freezes its architecture, schema,
training config, risk objective, baseline comparator, primary
metrics, and promotion gates **before any sealed access**. Nothing
in this amendment retroactively makes exposed-data numbers into
holdout evidence, and the ADR-0055 multiple-testing disclosure
(~69 configurations on 28 Feb–2 Mar 2018) stands and extends to this
challenger.

## Partitions (honest labels)

- **Dev**: CSE-CIC-IDS2018 train days 14/15/16/20/21 Feb 2018
  (gradient updates, transform/standardisation statistics,
  pos-weight, transition τ, baseline fitting) + validation days
  22/23 Feb 2018 (Stage A checkpoint selection on free-running
  dynamics NLL only; nothing else selects on validation — ADR-0052).
  LOFO inside train (ADR-0056 folds) may be reported as a dev
  diagnostic; it selects nothing that ships.
- **Exposed / exploratory**: test days 28 Feb / 1 Mar / 2 Mar 2018.
  May be scored for descriptive comparison against historical arms,
  labelled exposed in every table. No gate reads these days. No
  decision branches on them.
- **Sealed**: data not yet accessed at the date of this ADR. To
  qualify, a sealed partition must be designated in a dated addendum
  to this ADR **before first load**, recording: source, day list
  (≥ 5 chronological days, so day-clustered CIs are meaningful),
  file hashes, label definition, internal CIDRs for feature
  building, and the state-builder revision. Features are built with
  the existing 30 s / 49-schema pipeline (timestamp correction
  ADR-0019 where applicable; CIDR-parameterised host builder per
  ADR-0076). Until such an addendum exists, the sealed evaluation
  cannot run and no promotion-grade claim can be made — that is a
  stated blocker, not a detail to improvise later. Sealed data is
  loaded **once**, by the frozen evaluation script, after rollout
  tests pass; the script refuses to overwrite its report
  (run-once guard, `test_final_test_run.py` pattern). An interrupted
  run before report write is rerun identically and disclosed;
  after the report exists it is not rerun, retuned, or re-sliced
  beyond the metrics below.

## Frozen architecture and schema

Exactly `docs/research/probabilistic_gru_design.md` at this ADR's
commit: L=10 history of 30 s states; 49 schema in champion manifest
order (24 aggregate + 24 host generated, coverage mask conditioned,
never generated); packet block excluded; per-group families
(A: zero-inflated Student-t on log1p, 15 features; B: zero-and-one-
inflated Beta, 17; C: zero-inflated Student-t on stored log-counts,
13; D: scaled zero-inflated Beta on [0,2], 1; group weights
1/1/1/0.25); input `[phi(x); m; Δphi(x)]` 97 → linear 128 → 1-layer
GRU hidden 192 → MLP 256/256 distribution head; readout MLP
128/64 on `[h, phi(x_hat), phi(x_hat)-phi(x_t), spread, emb(k)]`.
Schema version 1; `schema_sha256` over feature names + groups +
transforms recorded in the checkpoint manifest. Any change to
architecture, schema, families, or transforms after this ADR
requires a new amendment **and** a new sealed partition.

## Frozen training config and risk objective

- Sequences: 20 states (10 history + 10 future), within-day,
  stride 1, train days only for updates. Tue-20/Wed-21 host block
  train-mean imputed + mask 0, as all prior arms. Labels never inputs.
- Stage A (dynamics): loss `L_1step + 1.0 * L_roll` (teacher-forced
  NLL + sampled free-running rollout NLL, stop-gradient on sampled
  states), scheduled sampling p 0→0.5 over epochs 0–30, AdamW
  lr 1e-3, weight decay 1e-4, batch 256, grad-clip 1.0, cosine
  decay, max 60 epochs, checkpoint = minimum validation
  free-running NLL. Dropout 0.1 as specified in the design.
- Stage B (risk readout): dynamics frozen, stop-gradient verified
  by test; readout trained on generated trajectories over train
  histories; loss class-weighted BCE (train pos-weight) + 2·L1
  intensity; AdamW lr 1e-3, weight decay 1e-2, batch 512, fixed
  20 epochs, final-epoch weights, no validation selection.
- Seeds 42/1/7/123/2024; ensemble = mean risk over members and
  trajectories; inference M=32 trajectories/member, seeded,
  deterministic on CPU.
- No threshold selection anywhere. F1 reported at fixed 0.5 only.

## Frozen comparators

- **Risk comparator (matched LR)**: logistic regression on flattened
  10×49 = 490 features, StandardScaler fit on the same train days,
  C=1.0, `class_weight=balanced`, lbfgs, max_iter=1000, one model
  per horizon — the ADR-0054/0055 recipe, refit under this protocol
  and scored on sealed by the same script. The aggregate-only
  F1 0.012 arm (ADR-0022) is not a comparator for anything.
- **Dynamics baselines (simple set)**: persistence, damped
  persistence (k per step chosen on dev), train-mean, time-of-day
  (30-min bins, dev-fit), ridge AR (alpha=1.0 fixed, dev-fit) —
  the ADR-0054 control set, on the compact 23-dim state
  (`COMPACT_IDX`, `src/pipeline/world_model_v3.py`) for continuity
  with v4–v6, plus full-48 reporting. The **strongest simple
  baseline** is whichever of these has lowest dev transition-subset
  MAE averaged over steps 1/2/4; it is named in the training report
  before sealed access, never chosen on sealed.
- Transition subset: mean |actual compact change from last observed|
  > τ_step, τ = dev-train q75 per step (train-only, the v6
  surface), frozen in the training report before sealed access.
- Champion `sentinelnet-ens5-v1` is scored on sealed descriptively
  (serving recipe, manifest thresholds) for context. It is not a
  gate: beating or losing to the champion on one sealed partition
  does not by itself promote or kill the challenger.

## Primary metrics (predeclared, exhaustive for gates)

Computed once on sealed, pooled and per day, horizons steps
1/2/4/10, with day-clustered bootstrap 95% CIs (days resampled with
replacement, 10,000 draws, seed 42, percentile interval) and
episode-cluster sensitivity where episodes are the unit:

1. **Dynamics (primary)**: transition-subset compact-23 MAE,
   mean over steps 1/2/4, challenger predictive-mean rollout vs
   strongest simple baseline; relative improvement
   `(baseline − challenger) / baseline`. Also reported: per-step
   transition/quiet/overall MAE, full-48 MAE, per-group NLL,
   interval coverage 50/80/95%, clipping rate.
2. **Risk (primary)**: mean PR-AUC over horizons 30/60/120/300 s,
   challenger mean risk vs matched LR, difference in PR-AUC.
   Also reported: per-horizon PR-AUC/ROC-AUC, F1@0.5, precision,
   recall, FPR, realised alarm rate, alert episodes (raw + merged
   gap ≤ 3), ECE (10-bin), Brier, per-day h1 rows, quiet/loud
   split if definable from sealed labels without new slicing rules
   (prevalence tercile of days, stated in the addendum).
3. **Onsets (descriptive only)**: total, caught at fixed 0.5,
   onset AUC, risk trajectory −60…+120 s. Not gated, not claimed
   (ADR-0055/0065).

## Promotion gates (all must pass; owner decision still required)

1. **Dynamics**: relative transition-MAE improvement ≥ 5% over the
   strongest simple baseline (point estimate), **and** the
   day-clustered 95% CI for the relative improvement excludes 0.
2. **Risk**: mean PR-AUC ≥ matched LR + 0.02 (point estimate);
   day-clustered CI for the difference reported alongside.
3. **Sealed once**: exactly one sealed run under the run-once
   guard; any prior sealed access, designation-after-load, or
   report overwrite voids the evaluation.
4. **Rollout tests**: design-doc Section 8 tests all pass at the
   evaluated checkpoint revision.
5. **No critical regressions**, defined as all of: F1@0.5 not more
   than 0.02 below matched LR; ECE ≤ 0.20; realised alarm rate at
   0.5 ≤ 2× matched LR alarm rate; no NaN/inf in any sealed output;
   degraded (mask-0) histories produce labelled degraded output,
   never silent full-confidence output; p95 rollout latency ≤ 1 s
   CPU per window at M=32/member.
6. Registry gate (ADR-0033, extended per ADR-0076: host contract +
   schema hash + dynamics evidence present) passes, shadow period
   completed, rollback tested. Promotion is then an explicit owner
   decision; passing gates never auto-promotes.

Failure of any gate = no promotion, result recorded as a bound in
the results ADR with the same prominence as a pass. Partial passes
are reported as partial; gates are not renegotiated after sealed
access. A successor challenger needs a new amendment and a new
sealed partition.

## Explicitly not done under this amendment

No training before this ADR is committed; no sealed designation,
download, or load before the addendum; no exposed-test-driven
selection of architecture, config, seeds, or gates; no threshold,
calibration, or blend-weight fitting on validation or sealed; no
onset/MITRE-stage claims; no champion modification; no live
deployment of the challenger. Dev/exposed numbers may be reported
during development, labelled as such, and branch nothing that this
ADR froze.
