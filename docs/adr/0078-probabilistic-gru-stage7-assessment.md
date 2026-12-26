# ADR-0078: Probabilistic GRU Stage 7 assessment — INCONCLUSIVE, no promotion

Date: 2026-12-26
Status: Accepted (results/assessment ADR for the ADR-0076 challenger
under the ADR-0077 frozen protocol; champion `sentinelnet-ens5-v1`
untouched and still serving; no promotion)

## Context

ADR-0076 decided to build one probabilistic-GRU challenger as an
explicit amendment; ADR-0077 froze architecture, schema, training
config, comparators, primary metrics, and six promotion gates before
any training and before any sealed access. Stages 1–6 built and
integrated it: observation-space transition distributions over the
existing 49 schema (48 generated + mask conditioned), NLL + sampled
free-running rollout loss with scheduled sampling, risk readout trained
on generated states under stop-gradient, 5-seed ensemble
(`probgru-ens5-v1`), frozen dev evaluation (Stage 4), live
provisional/revision/sensor-health pipeline (Stage 5), and registry
candidate identity `probabilistic_gru_transition` with extended gate,
explicit-selection CLI, and gradient×input trajectory attribution
(Stage 6, not SHAP). Full record:
`docs/research/probabilistic_gru_experiment_report.md` and
`docs/research/challenger_promotion_assessment.md` (Stage 7).

No sealed partition was ever designated: there is no untouched
in-domain data (28 Feb–2 Mar 2018 exposed, ~69 configurations,
ADR-0055, spent in ADR-0074/0075; never loaded for this challenger),
and no not-yet-accessed data was designated under the ADR-0077
addendum procedure (≥5 chronological days, hashes before first load).

## Decision / verdict

**INCONCLUSIVE. No promotion.** Gates applied exactly as written in
ADR-0077, never lowered:

1. **Dynamics** (≥+5% relative transition-MAE vs strongest simple
   baseline, CI excludes 0, on sealed): unevaluated on sealed;
   failing on dev — pooled dev −1.5% vs ridge AR (strongest baseline,
   named on dev), day-clustered 95% CI [−5.9%, +3.8%]; validation
   −7.3%.
2. **Risk** (mean PR-AUC ≥ matched 490-feature LR + 0.02, on sealed):
   unevaluated on sealed; pooled dev +0.078 is in-sample-train
   dominated and not credited; validation 0.160 vs LR 0.187 (−0.027),
   trailing at every horizon.
3. **Sealed once**: blocked — no sealed data exists. This is the
   binding blocker; gates 1/2/5 cannot be evaluated on their gate
   surface.
4. **Rollout tests**: pass (design Section 8 synthetic tests at the
   evaluated checkpoint revision; full suite 209 passed at Stage 7).
5. **No critical regressions**: pass on dev (mean F1@0.5 0.746 vs LR
   0.684, max ECE 0.078, alarm 0.163 vs 0.239, no NaN/inf, degraded
   labelled, p95 rollout 0.283 s); unevaluated on sealed.
6. **Registry/shadow/rollback/owner**: not done. Candidate registered
   with host contract + schema hash + dynamics evidence; extended gate
   fails (no sealed evidence) and `promote()` refuses; no shadow
   period, challenger rollback untested, no owner decision sought.

INCONCLUSIVE rather than FAIL because the gates are defined on sealed
data that was never run; converting adverse dev evidence into a formal
FAIL would rewrite the frozen protocol. INCONCLUSIVE is not
promotable: unmet burden of proof means no promotion. A future sealed
PASS would be a recommendation only — promotion would still require
gate 6 including an explicit owner decision; passing gates never
auto-promotes.

No early-warning claim (onsets descriptive only, chance-pattern,
ADR-0055/0065), no MITRE stage-accuracy claim (candidate + abstention,
ADR-0014/0067), no SHAP claim (attribution is gradient×input with
perturbation check), no calibration claim (dev coverage diagnostics
only). One artifact defect disclosed in the experiment report: Stage 4
JSON weighted NLL double-divides; per-group values are primary
(recomputed pooled-dev weighted NLL 1.288–1.335 by step).

## Consequences

- Champion `sentinelnet-ens5-v1`, its checkpoint, registry entry,
  champion default, and CLI default (`sentinelnet`) are unchanged —
  verified empty diff at Stage 7. Challenger remains
  candidate/research only, explicit selection only, never default, no
  live deployment.
- Resolution paths, neither started or authorised here: (A) designate
  a sealed partition (≥5 not-yet-accessed chronological days, hashes
  before first load, dated ADR-0077 addendum) and run the frozen
  evaluation once under the run-once guard — expected FAIL on gates
  1–2 given dev evidence, converting INCONCLUSIVE to a recorded bound;
  (B) a successor challenger with a dynamics improvement, which
  requires a new amendment frozen before training and a new sealed
  partition. The exposed test days can never serve as the sealed
  partition, and gates are not renegotiated.
- The result is recorded with the same prominence as a pass, per
  ADR-0077. The mechanism (proper hurdle NLL, sampled rollout,
  generated-state readout, mixed-mask degradation, registry gate
  refusal) is working engineering substrate; the predictive hypothesis
  is unproven and, on dev evidence, adverse.
