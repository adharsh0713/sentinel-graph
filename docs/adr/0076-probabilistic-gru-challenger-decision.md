# ADR-0076: Probabilistic GRU challenger — decision to build one, as an amendment

Date: 2026-12-26
Status: Accepted (decision recorded before any challenger training
and before any sealed access; protocol frozen in ADR-0077;
champion `sentinelnet-ens5-v1` untouched, no promotion implied)

## Context

Stage 0 audit (`docs/research/scoped_gap_audit.md`, base `bb79642`)
reconciled the settled evidence. The programme's dynamics claim rests
on latent RSSMs: v1–v3 failed free-running dynamics outright;
v4–v6 passed on the transition subset of a compact 23-dim state
against persistence, damped persistence, train-mean, time-of-day and
ridge-AR controls, at a quantified quiet-step cost, and paid for
protected dynamics with risk quality (v4 F1 0.566, v5 0.482) except
v6's detached topology (0.708 at 59.5% alarm rate, LOFO-best but far
below its bar). No model has modelled the transition distribution in
observation space, rolled out sampled trajectories with propagated
uncertainty, or trained a risk readout on generated states. The
matched simple comparator is the 490-feature logistic regression
(PR-AUC 0.811 on exposed test, ADR-0055), not the aggregate-only
0.012 artefact. There is no untouched in-domain data left: the
28 Feb–2 Mar test days are exposed (~69 configurations, ADR-0055;
locked final reporting ADR-0074/0075).

## Decision

Build exactly one challenger: the probabilistic GRU specified in
`docs/research/probabilistic_gru_design.md` — observation-space
`P(S_{t+1} | S_{t-L+1:t})`, L=10, existing 49 schema (48 generated +
mask conditioned), per-group distribution families, NLL +
sampled free-running rollout loss with scheduled sampling,
Monte-Carlo uncertainty propagation, risk readout trained on
generated states with stop-gradient into dynamics, 5-seed ensemble.

This challenger was **not in the original preregistration** of the
gap-closure programme (ADR-0064–0075) or any earlier predeclared
protocol. It enters as an explicit amendment (ADR-0077), dated
2026-12-26, frozen before any sealed access. The multiple-testing
disclosure of ADR-0055 carries forward and is not reset by this
amendment: this is configuration ~70 on exposed data, and no number
on exposed days will be presented as holdout evidence for it.

## Alternatives considered and rejected

- **Another RSSM iteration (v7)**: six versions mapped this space;
  the dynamics↔risk tension is empirical and repeated. A seventh
  latent variant without a new mechanism is multiple testing, not
  research.
- **Direct-head GRU/LSTM/TCN variant**: the champion already is this;
  ranking gains there do not address the dynamics gap and cannot be
  distinguished from winner's-curse noise on exposed data.
- **Packet-block revival**: ADR-0042 negative at full coverage.
- **Stage/onset machinery on a new latent**: ADR-0065/0067 bounds;
  a new backbone does not reopen settled negatives.
- **Doing nothing**: defensible, and remains the outcome if the
  ADR-0077 gates fail. The gap (observation-space probabilistic
  dynamics with sampled rollouts) is real, scoped, and falsifiable
  under the frozen protocol, which is why one challenger is worth
  building — once, under gates, with a recorded negative as an
  acceptable result.

## Consequences

- Champion keeps serving; challenger is research/candidate only,
  shadow at most, promotion only through ADR-0077 gates + registry
  gate + explicit owner decision.
- Required supporting fixes before sealed feature building (audit
  Sections 6–7): offline host-graph builder takes internal CIDRs as
  a parameter (today `src/pipeline/host_graph.py:is_internal`
  hardcodes the `172.31.` prefix); registry gate checks host-feature
  contract and schema hash; rollout tests in the design doc pass.
  Sensor-death detection and mixed-mask serving are required before
  any live claim, not before offline sealed evaluation.
- If gates fail, the result is recorded as a bound in a results ADR,
  the design is not silently iterated against sealed data, and any
  successor needs a new amendment with a new sealed partition.
