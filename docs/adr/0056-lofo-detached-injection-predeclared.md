# ADR-0056: Kill validation as selection surface; detached latent
# injection (world model v6) — predeclared protocol

Date: 2026-12-22
Status: Accepted (predeclared before any LOFO/test run below;
promotion deferred by owner until best model built; no promotion)

## Context

Operating-point diagnosis (ADR-0052/0053): validation days
(22/23 Feb, quiet web attacks) are regime-inverted vs test;
every quantity selected on validation (thresholds, checkpoints,
blend weights) transferred worst. Fixed 0.5 + equal weights,
chosen without test, gave blend F1 0.794. External-review
controls (ADR-0054/0055): dynamics claim stands vs persistence,
damped persistence, train mean, time-of-day, ridge AR on
transition steps, with quantified quiet-step cost; onset counts
consistent with chance; ~69 configurations evaluated on the
same test days, winner scores optimistic.

Owner-pasted resolution (2026-12-22): two protocol changes
(leave-one-family-out selection inside train; train-only
threshold rule) plus one training-topology change (detached
latent injection). This ADR predeclares the implementation,
adapted to actual data/code, deviations stated. Test days are
already spent historically; one final run below does not
un-spend them, and that will be stated wherever its number is
reported.

## 1. LOFO folds (selection surface)

Train families by day (verified in data): brute force =
14 Feb; DoS = 15+16 Feb; DDoS = 20+21 Feb. Three folds hold
out one family's days entirely, fit on the other two.
Leakage limits, stated plainly: benign traffic in held-out
days is also held out, so folds conflate unseen-family with
unseen-day benign shift (that is also the test condition);
windows never cross days, so no window leakage. Normalisation
statistics are recomputed on fold-train only. Transition taus
and damped k, previously validation-chosen (ADR-0044), are
recomputed on fold-train/full-train only here: validation
selects nothing that ships. Validation days are a sanity print
only.

Selection metric: mean LOFO h1 (30s) F1 across folds, worst
fold always reported alongside. Mean-over-horizons secondary.

Comparators retrained per fold (existing checkpoints saw all
train families, so re-scoring them would not be LOFO):
SentinelNet (champion architecture), world model v2
architecture (joint training), GRU+host. Deviation: 3 seeds
(42/1/7) per fold for LOFO comparators and candidate, compute
bound; final candidate uses 5 seeds. Fixed epochs, final-epoch
weights, no checkpoint selection anywhere (selection surface
removed, not moved): SentinelNet/GRU 20 epochs (programme
recipe), WM v2 60, v6 40. Cosine schedules as in prior scripts.

## 2. Train-only threshold rules, evaluated on LOFO

Candidates, threshold computed from fold-train scores only
(in-sample for the fold model; bias documented, LOFO is where
it is exposed), single pooled threshold across horizons:
(a) fixed 0.5; (b) alarm-rate: fold-train score quantile at
alarm rate r in {5,10,15,20,25,30}%; (c) conformal: 95th
percentile of fold-train benign scores (alpha=0.05; exchange-
ability broken at test, stated). Rule and any r chosen by
worst-fold LOFO F1, tie-break mean LOFO F1, before test.
Train-CV (LOFO pooled) calibration curve reported.

## 3. Detached latent injection (v6)

E_dyn: v4 RSSM dynamics (deviation from pasted sketch: no
graph encoder; temporal GNN scored F1 0.134 full coverage,
ADR-0037, so graph E_dyn is evidenced dead). Transition-
weighted rollout + reconstruction + live-KL dynamics loss,
family-agnostic, no labels.
E_read: small supervised GRU encoder on raw agg+host history
(49->48 proj, GRU hidden 64, dropout 0.2, weight decay 1e-2).
Head: concat(E_read(x), proj(stopgrad(E_dyn h,z)),
rollout_divergence_summary per horizon step: mean|delta|,
max|delta|, L2, mean signed delta of predicted compact vs
anchor) -> MLP -> risk/intensity. Readout loss gradients into
E_dyn are exactly zero by construction; unit test asserts it.
Dynamics loss gradients into E_read/head are exactly zero;
unit test asserts that too. Gradient norms of both losses
logged per epoch.
Shrink rule, predeclared: if candidate LOFO mean h1 F1 < 0.70,
one shrink iteration (E_read hidden 32, dropout 0.3) evaluated
on LOFO only; keep whichever has better worst-fold F1.
E_read dominance diagnostic: head-input ablation on LOFO
(zero E_read / zero dynamics features) reported.

Go/no-go bars, predeclared: LOFO mean h1 F1 >= 0.73 AND
dynamics PASS (beat persistence and damped persistence on
transition steps 1/2/4; control baselines train-mean,
time-of-day, ridge AR also reported per ADR-0055, losing to
any downgrades claim). F1 < 0.70 triggers shrink rule above
and E_read-overfit diagnosis. Dynamics FAIL despite detach
triggers rollout-health check (KL vs step k). PCGrad/GradNorm
only if detached fails with evidenced gradient conflict;
detached topology has no shared parameters between losses, so
conflict is structurally absent and PCGrad is expected moot.

## 4. Single final test run

After LOFO selection freezes architecture variant and threshold
rule: train v6 on full train, 5 seeds, fixed 40 epochs,
ensemble scores, threshold from full-train scores under chosen
rule, evaluate test ONCE. No branching after seeing test.
Report per-day h1 F1, aggregate F1/ROC/PR/quiet/ECE/episodes
(merged gap<=3 and raw), onsets (chance caveat ADR-0055),
dynamics vs all controls, quiet-step cost. Day-level bootstrap
CI (resample 3 test days, 10k) for candidate F1 and for
candidate-minus-blend F1 (blend scores cached, ADR-0053);
state whether historical gaps (0.732 vs 0.707) sit inside
such CIs. Sidak correction over ~69 historical configurations
reported next to any significance claim. Honesty: test was
used many times before; this run is one more measurement of a
pre-registered pipeline, not a fresh holdout.

## 5. Scope reframes (documented, not built here)

MITRE: stage classification not achieved (family-disjoint
split, ADR-0014/0055). Future family-agnostic reframing:
stage-progression monotonicity over rollout (CORAL ordinal
head + monotonicity constraint), not built in this round.
Onset: pre-onset lead time not demonstrated and counts are
chance-consistent; reframing is detection within 1 window of
onset plus post-onset progression forecast via rollout
divergence. Sustained-risk language stands.

## Deliverables

src/pipeline/world_model_v6.py, scripts/lofo_detached_v6.py,
tests incl. stopgrad gradient tests, reports/lofo_detached_v6.json,
results ADR-0057, Evaluation /metrics wiring, frontend build +
API smoke, issue comment, commit+push as owner. No promotion.

## Amendment 2026-12-22 (compute, before wm_v2/v6 LOFO results)

WM v2 LOFO epochs 60 -> 20. Rationale: historical v2 best
validation epoch was 1-2 for all 5 seeds, so final-epoch-60 was
never the historical model; 20 fixed epochs exceeds that by
10x while keeping LOFO compute feasible (~12 min/run at 60).
Candidate v6 epochs unchanged at 40 (v4 stage-A best 14-37).
