# ADR-0041: World model v2 — revised design predeclared, train when W1 lands

Date: 2026-12-21
Status: Accepted (predeclared before any v2 training/results; no promotion)

## Context

Owner directed 2026-12-21: "Design world model v2 now, train when
W1 lands." V1 (ADR-0039/0040) was a real RSSM latent-dynamics
model with K-step prior rollout, but failed its own predeclared
dynamics criterion: decoded rollout state MAE ~0.56 at steps
1/2/4/10 vs persistence 0.32-0.40, nearly constant across steps.
F1 0.685, quiet h1 0.620, ECE 0.263, 54 episodes, onsets 1/5.
The latent carried risk-relevant signal but not faithful state
content. W1 packet features (ADR-0038) are still streaming
(86% by bytes at design time); v2 final training waits for the
merged packet block at coverage 1.0 on all 8 covered days.
Design and code land now; a labelled smoke run on
aggregate+host (packet imputed/masked) proves the code path and
is never quoted as a result.

## Diagnosis of the v1 failure

1. **State content was underweighted.** Reconstruction MSE weight
   1.0 competed against risk BCE + 2x intensity L1 on posterior
   states plus the same again on rollout states. The cheapest
   way to cut total loss was a risk-carrying latent; faithful
   state decoding was optional, and the flat ~0.56 MAE across
   rollout steps is the signature of a decoder emitting a
   generic state rather than tracking the trajectory.
2. **No rollout state loss.** Rollout training supervised only
   risk/intensity at steps 1/2/4/10. Nothing ever penalised the
   imagined states themselves, so prior drift in state space
   was free. The dynamics criterion then measured exactly the
   quantity training ignored.
3. **KL term was effectively inert.** Free-bits floor was
   0.1 nats/dim aggregated over 32 dims = 3.2 nats, clamped
   before the 0.1 weight: whenever KL(q||p) < 3.2 the term was
   a constant 0.32 with zero gradient, so the prior was barely
   trained to match the posterior — the transition distribution
   the rollout depends on.
4. **Decoder had to beat persistence from scratch.** Traffic
   states are highly autocorrelated (persistence MAE 0.32 at
   step 1); an absolute-state decoder must first relearn
   "tomorrow looks like today" through a 32-dim stochastic
   bottleneck before it can add anything.
5. **Training was short and inputs incomplete.** 20 epochs
   matched the classifier arms, but dynamics learning is the
   harder objective (per-seed F1 spread 0.395-0.742). And the
   packet-level sequencing signals the problem statement
   centres on (TTL/window/scan/retransmission patterns) were
   absent; aggregate+host states describe volume and host
   behaviour, not packet sequencing.

## Decision: v2 changes, each tied to a diagnosed cause

Input contract: 73-feature state = aggregate 24 + host 24
(full-coverage) + packet 24 (W1 full-coverage) + coverage mask 1
(mask last; 0 only for Tue-20/Wed-21, whose host+packet blocks
are train-mean imputed exactly as ADR-0023/0038). Labels are
never inputs.

1. **Per-block encoders.** Each 24-feature block gets its own
   MLP 24 -> 64; concatenated with the mask and projected to
   128. Prevents the loudest block from dominating the shared
   encoder and keeps packet sequencing features from being
   averaged away against volume features. (Cause 5.)
2. **Larger latent/deterministic state.** Deterministic h 192
   (was 128), stochastic z 64 (was 32). A 73-feature state
   cannot be carried faithfully through 32 stochastic dims
   alongside risk signal. (Cause 1.)
3. **Residual (delta) decoder anchored on persistence.**
   Decoder predicts the change from the previous state:
   x_hat_t = x_{t-1} + delta(h_t, z_t), where x_{t-1} is the
   previous observed state while observing and the previous
   predicted state while rolling out. The model starts at
   persistence and must learn corrections; beating persistence
   becomes the trained objective rather than an accident.
   Decoder widened to 256 hidden. (Cause 4.)
4. **Heavier state loss, lighter intensity loss.** Observed
   reconstruction (Huber) weight 2.0; risk BCE weight 1.0;
   intensity L1 weight 1.0 (was 2.0). State content is now the
   dominant term. (Cause 1.)
5. **Multi-step rollout state loss.** From the step-10
   posterior, roll the prior 10 steps and penalise Huber
   distance between imagined and true future states at every
   rollout step, weight 5.0, alongside rollout risk BCE +
   intensity L1 (weight 1.0) at steps 1/2/4/10. This directly
   trains the quantity the dynamics criterion measures.
   (Cause 2.)
6. **KL balancing with a real gradient.** Dreamer-style:
   0.8 * KL(sg[q] || p) + 0.2 * KL(q || sg[p]), free-bits
   0.01 nats/dim, weight 0.1. The prior is explicitly trained
   toward the posterior instead of sitting under a dead floor.
   (Cause 3.)
7. **Longer schedule.** 60 epochs (was 20), AdamW lr 1e-3
   cosine-decayed to 1e-4, weight decay 1e-4, batch 256,
   grad-clip 1.0. Checkpoint = best validation composite loss
   (same composite, deterministic validation seeding as v1).
   Seeds 42, 1, 7, 123, 2024; ensemble = mean risk across
   seeds. (Cause 5.)

Unchanged from v1: RSSM form (posterior while observing, prior
rollout for forecast, means at evaluation), 20-state training
sequences (10 history + 10 future), horizons 30/60/120/300s =
rollout steps 1/2/4/10, risk read off simulated states (no
direct horizon head), gradient x input attribution (not SHAP).

No predeclared ablation arm: v1 is the attribution baseline,
and extra arms invite post-hoc selection. Per-block dynamics
MAE (aggregate/host/packet) is reported for diagnosis.

## Training trigger

Final training starts only when W1 merge is complete:
`reports/pcap_packet_coverage.json` exists with coverage 1.0 on
all 8 covered days and merged packet arrays exist for each.
`scripts/world_model_v2.py` asserts this and refuses to train
otherwise (smoke mode excepted, labelled). A separate hourly
keeper (`sentinelgraph-world-model-v2`) checks the trigger,
waits until the W1 packet arms have also finished (so CPU and
the repo are not contended), then runs training in the
foreground, writes the results ADR + Evaluation rows, and
removes itself. The W1 keeper is untouched.

## Predeclared evaluation (locked protocol, unchanged)

Chronological 5/2/3, corrected 30s grid, 10-state history,
per-horizon thresholds on validation at FPR<=5% (alert-budget
policy, ADR-0020), horizons 30/60/120/300s. Report ensemble
mean-over-horizons F1, ROC, PR, val ROC, per-day h1 (28 Feb /
1 Mar infiltration / 2 Mar botnet), quiet h1, ECE, alert
episodes (total/false), onsets x/5, onset risk trajectory,
per-seed spread, per-horizon degradation.

Dynamics evidence (PASS/FAIL, reported regardless of F1):
decoded rollout state MAE (standardised space) vs persistence
at steps 1/2/4/10, overall and per feature block.

Comparators: GRU+host full-coverage F1 0.757 / quiet 0.674 /
onsets 1/5 / 39 episodes; SentinelNet full-coverage 0.739 /
0.623 / 1/5 / 42; champion 0.707 / 0.213 / 0/5 / 16; world
model v1 0.685 / 0.620 / 1/5 / 54; W1 packet arms
(GRU+host+packet, SentinelNet+packet) when available.

## Success / failure criteria (predeclared)

- Dynamics learned: rollout state MAE below persistence at
  steps 1, 2 and 4. If not, v2 has still not demonstrably
  learned transition dynamics beyond copying, whatever F1 says.
- Earns challenger consideration: dynamics PASS and ensemble
  F1 >= 0.707 (champion) and quiet h1 >= 0.40 and
  episodes <= 42 and onsets >= 1/5.
- Stretch: F1 >= best W1 packet arm (or 0.757 if packet arms
  are somehow unavailable).
- Anything else is a recorded negative/partial result. No test
  tuning, no seed/threshold/architecture retro-selection; a
  v3 is a new predeclared ADR.
- Sustained-risk language only. Onsets 1/5 is not early
  warning; an early-warning claim requires onsets >= 3/5 at
  the predeclared alert budget.

## Consequences

- No promotion from this ADR or its results ADR: per owner rule
  (2026-12-19) the final champion decision happens only after
  all model tests complete (packet arms, world model, GNN, RNN
  variants, others). Champion serving untouched meanwhile.
- W3 (MITRE stage progression from rollout states) builds on
  the v2 latent only if the dynamics criterion passes.
- Smoke runs before W1 completion are code-path proof only and
  must be labelled as such wherever recorded.
