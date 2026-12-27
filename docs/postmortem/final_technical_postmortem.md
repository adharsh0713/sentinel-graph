# SentinelGraph final technical postmortem

Independent diagnostic, read-only. No models trained, no data downloaded, no
records altered for this report. Companion evidence:
`system_dataflow_reconstruction.md`, `packet_failure_analysis.md`,
`dynamics_risk_gap_analysis.md`, `label_target_audit.md`,
`dataset_and_generalisation_analysis.md`, `baseline_dominance_analysis.md`,
`research_decision_history.md`, `siH_requirement_gap_assessment.md`,
`root_cause_and_remediation_matrix.md`. Confidence grades throughout:
CONFIRMED / STRONGLY SUPPORTED / PLAUSIBLE / UNKNOWN.

## Headline diagnosis

We built good traffic forecasting and weak attack forecasting, and the
evidence now shows those were never the same task. Four jointly sufficient
facts explain the central discrepancy (STRONGLY SUPPORTED as a set, each
component CONFIRMED):

1. **Generated states contain no information the history did not.**
   Ŝ = f(H, ε), so I(Y; Ŝ | H) = 0. A generated-state risk readout can only
   win through representation, and a standalone readout additionally pays a
   bottleneck loss. The hybrid's dev tie (+0.0002 PR-AUC) and fresh loss
   (−0.0414) are what this argument predicts when the representation is not
   better than a matched linear filter over observed history.
2. **"Transition" is not "attack".** The dynamics gate scores large realised
   state change; benign churn qualifies, 1–10-flow web onsets mostly do not.
   Transition-MAE gains (+9.3% dev, +8.0% fresh CI [+6.4, +8.8]) are fully
   compatible with zero ranking gain, and that is what occurred.
3. **The risk target is continuation, not forecasting.** Train h1 positives
   are 97.8% continuation, 1.4% clean onset; persistence scores h1 F1 0.996
   on test. Sustained-risk metrics reward copying an already-visible attack.
   The genuinely predictive part, onset, sits at prevalence for every arm
   ever measured, and the precursor test was placebo-invalidated at n=17
   strict episodes.
4. **Dynamics protection and discrimination trade off in every architecture
   tried.** Joint RSSM: F1 0.732/0.685, dynamics FAIL. Protected RSSM:
   dynamics PASS, F1 0.566/0.482. ProbGRU: honest rollout, loses to ridge
   and LR. Residual: dynamics PASS on two surfaces, risk tie/loss on both.
   This is not one model's defect; it is the formulation.

## The fifteen questions

**1. What exactly have we built?** Three pipelines sharing one collapsed
49-vector/30s state (24 flow + 24 host + coverage): a serving champion
(SentinelNet dual-stream delta-GRU attention, 5-seed ensemble, direct horizon
heads, no transition/rollout), an excluded packet path, and unpromoted world
models (RSSM v1–6, probGRU, ridge-anchored residual). Plus a real application:
console, offline CLI, live provisional ingestion with sensor health and
abstention, registry/shadow/gated promotion, 219 tests, 85 ADRs, frozen SIH
package. Identity, order, direction, and host semantics are aggregated away
before modelling (23-entry information-loss ledger in the dataflow report).

**2. What did each model attempt to learn?** SentinelNet: P(presence at t+k |
history), directly. RSSM: latent transition dynamics with varying protection
from the risk loss. ProbGRU: distributional P(S_t+1 | history) with recursive
rollout and risk from generated states. Residual: nonlinear correction to
ridge-AR state prediction. Hybrid: LR risk plus trajectory correction. Only
the residual demonstrably learned something a strong baseline had not, and
what it learned was traffic dynamics on changing-state subsets.

**3. Why did models perform as they did?** Because the state is smooth,
autocorrelated, and partly linear by construction (ridge AR is therefore
strong), sustained presence is linearly separable given ten observed states
(LR490 is therefore strong), and the hard parts (onset, stage, unseen-family
operating point) are either absent from the labels or destroyed by global
aggregation. Seed/threshold/regime instability did the rest: validation is a
web-flicker regime (persistence F1 0.406) selecting thresholds for a test
regime where persistence is 0.996.

**4. Why did packet features fail?** The tested packet block was a second
globally-pooled 30s summary stacked on flow features plus host24, which is
itself packet-derived. Payload/window/TTL re-encode host features at |ρ| up
to 0.90, retransmission is a volume proxy, one feature is saturated 99.5%,
two of five train days were constant-imputed. I(Y;P) > 0; I(Y;P|F,H) ≤ 0 for
every representation tested, including 5s subwindows and event sequences at
the coverage achieved. Whether direction/host/flow-conditioned packet
telemetry at full coverage helps is UNKNOWN, and for lateral movement/C2 it
is untestable in current data. Packet information is not proven useless;
pooled packet moments are proven subtractive.

**5. Why did dynamics improve while risk did not?** Headline diagnosis above.
Add: quiet-state penalty (fresh quiet MAE 0.4844 vs persistence 0.2737)
means the dynamics win is concentrated exactly where benign churn lives;
hybrid regularisation asymmetry and seed instability further taxed the risk
side; generated-state smoothing and family shift are contributing, not core.
Two popular explanations are explicitly not supported: "normal-traffic model
treats attacks as noise" and "stochastic rollout variance" (see dynamics
report Q2/Q6).

**6. What is fundamentally insufficient in the formulation?** Three things.
The target (point-bin presence, continuation-dominated) does not represent
forecasting new malicious activity or progression. The state (global
49-vector, 30s, identity-free) cannot represent who is talking to whom, so
lateral movement and per-host progression are unrepresentable, not merely
unlearned. The generated-state bottleneck cannot add information beyond
history, so "world model therefore better risk" was never a valid inference;
dynamics must enter as deviation/representation features alongside observed
history, with matched controls.

**7. Are dataset and labels sufficient for the PS?** No (CONFIRMED). Ten days,
one testbed, three training family groups, zero benign days, five test
onsets, 17 strict train+val episodes, no stage annotation anywhere, biased
packet coverage, family-disjoint validation unrepresentative for thresholds
and calibration. Effective sample size is days/campaigns/families. CIDDS-001
validated dynamics form in a second environment; it had no PCAP and adapted
schema, so it cannot validate packet value or zero-shot serving transfer.

**8. Architectural failures.** Generated-state risk bottleneck; joint
dynamics+risk training without detached control; pooled packet summary design;
alert level from h1 risk only; attribution that destroys sign/timing/host;
flow-start binning with whole-flow totals creating train/serve skew against
live partial flows. Also one plain defect: `DDOS attack-LOIC-UDP` missing
from `LABEL_TO_FAMILY`, silently benign in the family target (bounded impact,
serving abstains; fix not applied under read-only scope, should be first
commit of any future programme).

**9. Data failures.** Campaign/family/day scarcity; no stage ground truth;
onset annotation fragmentation (four definitions); 12-hour timestamp flaw
(found and fixed, the programme's best catch); constant-imputed packet days;
capture-observed double counting; empty-bin-equals-zero ambiguity.

**10. Evaluation failures.** Exposed test reused across ~69 configs before
sealing discipline; selection-surface winners (blend 0.794, coverage ablation
0.733) initially read as results; incompatible LR numbers (0.012/0.675/0.742)
coexisting without protocol labels; transition-subset dynamics read as state
prediction; monotonicity read near stage accuracy. Every one was eventually
fenced by controls, placebos, chance tests, or fresh confirmation. The
evaluation system ended strong; it started as the weakest part.

**11. Requirements technically unmet.** Packet+flow integration with proven
increment; generated-trajectory risk value; onset lead time; MITRE stage
prediction; full-system independent generalisation (weights+schema+operating
point); real-capture operational validation. See gap assessment table.

**12. Retain.** Sustained-risk framing and honest language; day-level splits
and day-clustered CIs; 49-dim contract as baseline surface; host features;
matched LR/ridge controls; detached/separated training principle;
ridge-anchored residual dynamics as candidate; live provisional ingestion,
sensor health, abstention; registry/gated promotion; ADR discipline; frozen
submission.

**13. Discard/fence.** Packet24 stream; RSSM/probGRU promotion claims;
generated-state serving risk; early-warning, MITRE-stage, calibrated-
probability, and zero-shot operating-point language; joint dynamics+risk
training; pooled-moment feature design as a method.

**14. Redesign.** Task formulation first (event/deviation targets alongside
presence), state representation second (per-host/conditioned summaries before
any graph), data third (annotated multi-campaign capture). Architecture last,
and only against matched controls.

**15. Smallest justified next programme.** Below.

## Recommendations, prioritised by research value

**R1. Fix the family-label defect and freeze one onset definition.**
Rationale: confirmed silent label corruption; four onset definitions make
results incomparable. Evidence: label audit §3/§7. Benefit: every future
family/onset number becomes interpretable. Risk: none. Cost: hours. Data:
existing. Validation: reconciliation of family vs presence bins all days.
Acceptance: exact reconciliation, single definition in ADR.

**R2. Reformulate risk: observed history + dynamics-deviation features.**
Rationale: information argument; generated bottleneck cannot win, deviation
from predicted normal dynamics is the classic, testable signal the programme
never isolated. Evidence: dynamics PASS + risk FAIL on two surfaces; v6
dynamics worth +0.034 atop history encoder. Benefit: first formulation where
world-model value is measurable. Risk: deviation may also be
continuation-dominated. Cost: weeks, existing artifacts. Data: existing dev +
fresh protocol. Validation: matched LR, matched regularisation, day CI, seed
stability, label-change slice reported. Acceptance: ΔPR-AUC ≥ +0.02 fresh,
CI excluding 0, or bound recorded and line closed.

**R3. Per-host conditioned state before any GNN.**
Rationale: global aggregation destroys few-host signal (STRONGLY SUPPORTED);
host24 already proved per-host packet summaries carry the value packet24
lacked. Evidence: full-coverage host tripled quiet F1 0.213→0.62–0.67.
Benefit: representable lateral/progression signal. Risk: schema change breaks
serving contract; needs new freeze. Cost: weeks. Data: existing full-coverage
host artifacts first. Validation: increment over 49-dim, shuffle/identity
controls. Acceptance: predeclared increment gate or bound.

**R4. Dataset-first for onset/stage/packet-conditioned claims.**
Rationale: these are untestable, not negative; no architecture fixes absent
ground truth. Evidence: 17 episodes, zero stage labels, no lateral/C2 dev
family. Benefit: makes three PS requirements falsifiable. Risk: collection
effort, synthetic-range realism. Cost: highest; smaller annotated capture
beats another large flow dump. Data: cyber-range with orchestration logs,
stage timeline, full PCAP, ≥5 days, ≥2 environments or disclosed single.
Validation: freeze-before-access, placebo-clean onset protocol. Acceptance:
event-level lead time and stage macro-F1 vs persistence, or proven bounds.

**R5. Local-adaptation protocol as product claim.**
Rationale: operating point never transfers; pretending otherwise is the
recurring failure. Evidence: DDoS2019, 2017, calibration programme.
Benefit: honest deployability statement with measured label budget. Cost:
days. Validation: adaptation curve on fresh environment. Acceptance: stated
days-of-local-labels to operating point, with CI.

Explicitly not recommended: another GRU/TCN/Transformer/GNN sweep, scaling
probGRU, packet stream without conditioned representation and coverage,
joint dynamics+risk training, threshold/calibration re-litigation on exposed
data.

## Direction decision

**Option E, combination: B (research formulation redesign) + C (dataset-first
for onset/stage/conditioned-packet), with R1/R5 targeted fixes.** Not A:
the defects are real but fixing them does not touch the information argument,
the continuation target, or absent ground truth. Not B alone: reformulation
cannot manufacture stage labels or onset episodes. Not C alone: perfect data
fed through a generated-state bottleneck against a continuation target still
cannot demonstrate forecasting value. Not D: the 49-dim contract, host
features, residual dynamics, application, and evaluation discipline are
validated assets; wholesale rebuild would discard the programme's actual
wins. E is the smallest combination that addresses every CONFIRMED cause.

## Smallest scientifically justified next programme

Phase 1 (days): R1 + R5, no new data, no new model. Phase 2 (weeks): R2 + R3
on existing artifacts under frozen protocol, matched controls, fresh
confirmation surface designated before access; stop rule: if deviation
features and per-host state both fail their increment gates, the forecasting
claim closes as sustained-risk only and architecture work stops. Phase 3
(only if Phase 2 passes or owner funds data): R4 annotated capture, then
onset/stage/conditioned-packet tests. Promotion of anything requires the
existing gates plus owner approval. Nothing in this programme is implemented
by this postmortem.

## Closing assessment

SentinelGraph's research value is not the champion's F1. It is a complete,
honest map of where network-attack forecasting breaks: pooled packet moments
subtract, generated states cannot inform beyond history, transition dynamics
are not attack dynamics, continuation targets reward copying, and stage/onset
claims die on absent ground truth long before they die on architecture. The
one validated modelling advance, ridge-anchored residual transition dynamics
(+8.0% fresh, CI [+6.4, +8.8]), is real and narrow. A future programme that
respects those bounds has a chance; one that re-runs architectures against
the same target, state, and data will reproduce this postmortem.
