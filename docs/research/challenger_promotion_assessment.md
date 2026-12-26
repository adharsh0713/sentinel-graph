# Probabilistic GRU challenger — promotion assessment (Stage 7, 2026-12-26)

## Verdict: INCONCLUSIVE

No promotion. Champion `sentinelnet-ens5-v1` is untouched and keeps
serving. Challenger `probgru-ens5-v1` /
`probabilistic_gru_transition` remains candidate/research only,
explicit-selection only, never default.

This verdict applies the ADR-0077 promotion gates exactly as written.
The gates are defined on a sealed partition; no sealed partition
exists, so the gates cannot pass and have not been evaluated on their
gate surface. Dev evidence against the two primary gates is adverse
(see below), which is recorded plainly — but converting dev numbers
into a formal FAIL would rewrite the frozen protocol just as surely as
converting them into a PASS, so the honest verdict under the criteria
as written is INCONCLUSIVE, with the burden of proof unmet.
INCONCLUSIVE is not promotable: failure to demonstrate the gates is
sufficient for no promotion (ADR-0077: "Failure of any gate = no
promotion"; a gate that cannot be run has not passed). Criteria were
not lowered, reweighted, or substituted with dev surfaces at any point
in this assessment. A PASS, if a future sealed run ever produced one,
would be a recommendation only: promotion would still require the
extended registry gate, a completed shadow period, tested rollback,
and an explicit owner decision (ADR-0077 gate 6). Passing gates never
auto-promotes.

Evidence base: `reports/probabilistic_gru_dev_evaluation.json` +
`docs/research/probabilistic_gru_dev_evaluation.md` (Stage 4 frozen dev
evaluation), `docs/research/probabilistic_gru_dev_report.md` (Stages
1–3, validation), `docs/research/probabilistic_gru_stages_4_6_report.md`,
`docs/research/live_pipeline_stage5.md`,
`docs/research/probabilistic_gru_experiment_report.md` (Stage 7).
Partitions: dev = train 14/15/16/20/21 Feb 2018 (in-sample for every
arm) + validation 22/23 Feb 2018 (Stage A checkpoint selection);
exposed test days 28 Feb–2 Mar 2018 were never loaded for this
challenger and no gate reads them; sealed = not-yet-accessed data,
none designated.

## Gate-by-gate evidence vs ADR-0077

### Gate 1 — Dynamics: FAILING ON DEV, NOT EVALUATED ON SEALED

Criterion as written: relative transition-subset compact-23 MAE
improvement ≥5% over the strongest simple baseline (point estimate,
mean steps 1/2/4), and day-clustered 95% CI excludes 0 — on sealed.

- Strongest simple baseline named on dev before any sealed access:
  ridge AR (transition MAE mean steps 1/2/4 pooled dev 0.418 vs
  persistence 0.468, damped 0.463, train-mean 0.631, time-of-day
  0.603; challenger 0.425).
- Pooled dev relative improvement: **−1.5%**, day-clustered 95% CI
  **[−5.9%, +3.8%]** (10,000 draws, 7 days). Point estimate is 6.5
  points below the gate value; CI includes 0 and excludes +5%.
- Validation only: challenger 0.434 vs ridge AR 0.405, **−7.3%**
  relative. Per-day, the challenger beats ridge AR on 4 of 5 train
  days and loses on both validation days.
- Assessment: the gate has not been run on sealed data, so it is
  formally unevaluated; on every dev surface available it fails by a
  wide margin. There is no reading of the dev evidence under which
  this checkpoint is expected to clear ≥+5% with CI excluding 0 on a
  fresh partition. Recorded as preliminary fail on dev, exactly as the
  Stage 4 artifact labels it.

### Gate 2 — Risk: NOT EVALUATED ON SEALED; DEV EVIDENCE SPLIT, OUT-OF-SAMPLE PART FAILS

Criterion as written: mean PR-AUC over 30/60/120/300 s ≥ matched
490-feature LR + 0.02 (point estimate) — on sealed; day-clustered CI
reported alongside.

- Pooled dev: challenger mean PR-AUC 0.825 vs LR 0.747, diff
  **+0.078**, CI [+0.006, +0.148]. This surface is in-sample-train
  dominated for every arm (per-day step-1 PR-AUC 0.98–1.00 both arms on
  train days vs 0.14–0.19 on validation days); the Stage 4 artifact
  itself states the pooled diff "is therefore not evidence the risk
  gate would pass on sealed data." It is not credited here.
- Validation only (the only out-of-sample risk surface inside dev):
  challenger mean PR-AUC **0.160** vs LR **0.187**, diff **−0.027**,
  trailing at every horizon (0.162/0.161/0.160/0.158 vs
  0.178/0.183/0.191/0.195). That is 0.047 below the gate value.
  Validation is regime-inverted (ADR-0052) and does not by itself
  decide sealed performance — but it is the only non-in-sample
  evidence, and it points against the gate.
- Assessment: formally unevaluated on sealed; the creditable dev
  evidence fails the criterion. The pooled-dev preliminary pass in the
  Stage 4 artifact is not a gate pass and is not treated as one.

### Gate 3 — Sealed once: BLOCKED, NO SEALED DATA EXISTS

Criterion as written: exactly one sealed run under the run-once guard,
after a dated ADR-0077 addendum designating ≥5 not-yet-accessed
chronological days with source, file hashes, label definition,
internal CIDRs, and state-builder revision, recorded before first
load.

- No addendum exists; no sealed partition has been designated,
  downloaded, or loaded. There is no untouched in-domain data: the
  28 Feb–2 Mar days are exposed (~69 configurations, ADR-0055; spent
  in ADR-0074/0075) and are not a substitute. No new dataset was
  downloaded to manufacture a sealed partition.
- Assessment: this gate is the binding blocker. Until it can run,
  gates 1, 2 and 5 cannot be evaluated on their gate surface and no
  promotion-grade claim can be made. This is the stated ADR-0077
  blocker, not a detail to improvise around.

### Gate 4 — Rollout tests: PASS

Criterion as written: design-doc Section 8 tests all pass at the
evaluated checkpoint revision.

- `tests/test_probabilistic_gru.py` (26 synthetic tests, no evaluation
  data): shape/horizons, seed determinism, support and finiteness over
  extreme/all-zero/saturated histories, mask handling (all-zero
  degraded, mixed per-state, future-mask scenario), feedback proof,
  no-true-future proof, stop-gradient, uncertainty-growth sanity,
  checkpoint round-trip + schema/member hash refusal. Plus Stage 4
  evaluation tests (6), Stage 5 live-pipeline tests (14), Stage 6
  integration tests (7). Full suite re-verified at Stage 7 (count in
  ADR-0078).
- Assessment: pass. This gate concerns implementation correctness, not
  predictive quality; passing it carries no promotion weight beyond
  eligibility to run the sealed evaluation.

### Gate 5 — No critical regressions: PASS ON DEV, NOT EVALUATED ON SEALED

Criterion as written (all of, on sealed): F1@0.5 not more than 0.02
below matched LR; ECE ≤0.20; realised alarm rate at 0.5 ≤2× LR; no
NaN/inf in any sealed output; degraded (mask-0) histories produce
labelled degraded output; p95 rollout latency ≤1 s CPU per window at
M=32/member.

- Pooled dev values (Stage 4 artifact): mean F1@0.5 challenger 0.746
  vs LR 0.684; max ECE 0.078; mean alarm rate 0.163 vs LR 0.239; no
  NaN/inf; degraded labelled (2,124 degraded windows); p95 rollout
  0.283 s. All six sub-checks pass on dev. Validation ECE 0.17–0.20
  is inside the bound but close to it, in the regime where calibration
  transfers worst.
- Assessment: preliminary pass on dev, formally unevaluated on sealed.
  Note the dev pass is partly in-sample; the ECE margin on validation
  is thin.

### Gate 6 — Registry gate, shadow, rollback, owner decision: NOT DONE

Criterion as written: extended registry gate (ADR-0033 + host contract
+ schema hash + dynamics evidence) passes, shadow period completed,
rollback tested; promotion then an explicit owner decision.

- Stage 6 registered the candidate entry `probabilistic_gru_transition`
  with host contract (24+24), schema hash, config hash, and dynamics
  evidence from the Stage 4 report, deliberately with no
  `mean_test_f1`. The extended gate additionally checks sealed
  evidence; it fails today (no sealed evidence, no test metrics) and
  `promote()` refuses — verified by integration tests, including
  broken host/schema/dynamics rejections. Existing registry entries and
  the champion default were verified unchanged when the candidate was
  appended, and are re-verified at Stage 7.
- No shadow period has been run for this challenger; challenger
  rollback is untested (nothing to roll back — never promoted, never
  default). No owner promotion decision has been sought or given.
- Assessment: not done, and correctly blocked behind gate 3. The gate
  machinery refusing promotion today is the system working as designed.

## Summary

| Gate | Criterion surface | Status |
|---|---|---|
| 1 Dynamics ≥+5% vs ridge AR, CI excl. 0 | sealed | Unevaluated; dev −1.5% CI [−5.9%, +3.8%], validation −7.3% — failing |
| 2 Risk ≥ LR +0.02 PR-AUC | sealed | Unevaluated; pooled dev +0.078 in-sample dominated (not credited), validation −0.027 — failing out-of-sample |
| 3 Sealed once | sealed | Blocked: no sealed partition exists |
| 4 Rollout tests | checkpoint revision | Pass |
| 5 No critical regressions | sealed | Unevaluated; pass on dev |
| 6 Registry + shadow + rollback + owner | process | Not done; gate refuses promotion |

Verdict **INCONCLUSIVE**, no promotion, champion unchanged. The two
primary gates fail on the only out-of-sample dev evidence available
and cannot be run on their gate surface; gates 4 and 5 (dev) passing
does not compensate, because ADR-0077 requires all gates to pass.

## What would be needed to resolve this (no new work started here)

Two distinct paths; neither is started, scheduled, or authorised by
this assessment.

**Path A — resolve this checkpoint as-is.** Designate a sealed
partition by dated ADR-0077 addendum before first load: source, ≥5
chronological not-yet-accessed days (so day-clustered CIs are
meaningful), file hashes, label definition, internal CIDRs for feature
building (the offline builder is now CIDR-parameterised, Stage 1), and
state-builder revision. Build features with the existing 30 s /
49-schema pipeline, confirm rollout tests pass at the evaluated
checkpoint revision, then run the frozen evaluation script exactly
once under the run-once guard (interrupted-before-report rerun
identically and disclosed; after the report exists, no rerun, retune,
or re-slice beyond the predeclared metrics). Score gates 1/2/5 on that
run, gate 6 after it. Given the dev evidence, the expected outcome is
FAIL on gates 1 and 2; running it anyway is what would convert this
INCONCLUSIVE into a recorded bound with the same prominence as a pass.
The exposed 28 Feb–2 Mar days can never serve as this partition.

**Path B — a successor challenger with a dynamics improvement.**
Any change to architecture, schema, distribution families, transforms,
or the frozen training config is a successor, not a fix to this
checkpoint: it requires a new amendment ADR frozen before training
and a new sealed partition (a partition designated or spent for this
checkpoint cannot be reused for a model tuned with knowledge of it).
The improvement would have to close a measured gap: from −1.5% pooled
dev / −7.3% validation to ≥+5% vs ridge AR with CI excluding 0 — a
swing of roughly 7–12 points of relative transition MAE — while also
moving validation-regime risk from −0.027 to ≥+0.02 vs matched LR,
without reintroducing the quiet-step tax. Untested directions a future
amendment could predeclare (hypotheses, not findings): residual/delta
parameterisation anchored to persistence or to the ridge-AR prediction
so the learned component only models what linear dynamics miss;
quiet-step-aware loss weighting so sampled trajectories stop paying
variance into quiet states; training-data scale or augmentation
addressing the 4,942-window in-sample/out-of-sample reversal;
exposure-bias treatment beyond scheduled sampling p=0.5, given spread
does not accumulate with horizon (ratio 0.97). Each would need its own
predeclared criteria and ablation discipline; none is evidence until
run under a frozen protocol on data that can decide it.

Explicitly not resolution paths: lowering or reweighting the gates,
crediting pooled-dev or exposed-day numbers as gate evidence, tuning
against validation risk or any future sealed partition, or promoting
on engineering completeness (gates 4–5) while gates 1–3 are unmet.
