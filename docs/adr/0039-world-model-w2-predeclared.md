# ADR-0039: Phase W2 world model — architecture and evaluation predeclared

Date: 2026-12-19
Status: Accepted (predeclared before any W2 training/results; no promotion)

## Context

Owner directed Phase W2 on 2026-12-19 ("Start W2 now on
aggregate+host") against the originating problem statement
(AI-based network attack forecasting): the core deliverable is a
learned model of network state-transition dynamics
P(S_t+1 | S_t) with K-step forward simulation, not a static
classifier or direct multi-horizon head. Existing models
(GRU+host, SentinelNet, champion) map history directly to
per-horizon risk; none learns or rolls out state dynamics
(issue #3). W1 packet-level features (ADR-0038) are still
streaming; W2 trains now on the full-coverage aggregate (24) +
host (24) + coverage-mask (1) = 49-feature state (ADR-0023/0037),
and the packet block joins as a third stream later without
architecture change. Tue-20/Wed-21 host block remains train-mean
imputed + mask 0, exactly as ADR-0023/0037. Labels are never
model inputs.

## Decision: architecture (one predeclared design)

RSSM-style latent dynamics (Dreamer-family), sized for CPU:

- Per-state encoder: MLP 49 -> 128 (ReLU), shared across time.
- Deterministic recurrent state h_t (128): GRU cell over
  [z_{t-1}, enc(x_t)] during observation; over [z_{t-1}, 0]
  during prior rollout (no observation).
- Stochastic latent z_t (32): Gaussian. Posterior
  q(z_t | h_t, enc(x_t)) used while observing; prior
  p(z_t | h_t) is the learned transition distribution
  P(z_t | z_{t-1}, h_{t-1}) — the world-model dynamics.
  Reparameterised sampling in training; prior/posterior means
  at evaluation (deterministic rollout given history).
- Decoder: MLP [h_t, z_t] -> reconstructed standardised state
  x_hat_t (49). This forces the latent to carry state content,
  not only label signal.
- Risk readout: MLP [h_t, z_t] -> attack logit + intensity
  (sigmoid) for that state. Forecast risk at horizon k is the
  readout of the k-th rolled-out latent state — risk is read
  off the simulated trajectory, never from a direct horizon head.

Justification: RSSM separates deterministic memory from
stochastic transition uncertainty, gives an explicit prior to
roll forward without observations, and the decoder + KL terms
make "learned dynamics" measurable (next-state prediction vs
persistence, below). A plain GRU next-state regressor would
collapse toward persistence on sustained traffic and has no
transition distribution; a full Dreamer agent stack (actor/
critic, reward) is out of scope — there is no action space.

## Training objective (supervised dynamics)

Sequences of 20 consecutive 30s states (10 history + 10 future)
from train days only; standardisation from train split only.
Loss per sequence:

- Reconstruction MSE on standardised states, all 20 steps,
  weight 1.0.
- KL(q(z_t|.) || p(z_t|.)) per step, weight 0.1, free-bits
  floor 0.1 nats/dim aggregated (prevents posterior collapse
  without letting KL dominate).
- Risk BCE (class pos-weight as in prior arms) + 2 * intensity
  L1 on posterior states, all 20 steps, weight 1.0 — supervised
  dynamics from the attack timeline.
- Rollout risk loss, weight 1.0: from the step-10 posterior
  state, roll the prior 10 steps (sampled z), risk BCE +
  2 * intensity L1 at steps 1/2/4/10 against true future
  labels. This trains the prior trajectory itself, so forecast
  quality is a property of the dynamics, not of teacher forcing.

AdamW lr 1e-3, weight decay 1e-4, batch 256, 20 epochs,
grad-clip 1.0 — matched to prior arms. Checkpoint selection:
best validation loss (same composite, validation sequences),
as in prior arms. Seeds 42, 1, 7, 123, 2024; ensemble = mean
risk probability across seeds.

Predeclared ablation (secondary, same seeds/protocol):
no-rollout-loss variant (rollout weight 0). Reported for
attribution only; it cannot replace the primary arm post hoc.

## Forecast procedure

Encode 10 observed states (posterior means), then roll the
prior mean 10 steps. Infiltration/attack probability timeline =
risk readout at rollout steps 1..10; horizons 30/60/120/300s =
steps 1/2/4/10. Explainability: gradient x input attribution of
each horizon's rollout risk w.r.t. the 49x10 observed inputs
(same family as champion attribution; not SHAP, labelled as
such), plus decoded predicted-state evolution x_hat at each
rollout step for the console trajectory view.

## Predeclared evaluation (locked protocol, unchanged)

Chronological 5/2/3, corrected 30s grid, 10-state history,
per-horizon thresholds on validation at FPR<=5% (alert-budget
policy, ADR-0020), horizons 30/60/120/300s. Report ensemble
mean-over-horizons F1, ROC, PR, val ROC, per-day h1
(28 Feb / 1 Mar infiltration / 2 Mar botnet), quiet h1, ECE,
alert episodes (total/false), onsets x/5, onset risk
trajectory, per-seed spread. Comparators: GRU+host
full-coverage F1 0.757 / quiet 0.674 / onsets 1/5 / 39 episodes;
SentinelNet full-coverage 0.739 / 0.623 / 1/5 / 42; champion
0.707 / 0.213 / 0/5 / 16; logistic baseline 0.012 (ADR-0037/0022).

Dynamics evidence (reported regardless of F1): decoded rollout
state MAE (standardised feature space) at steps 1/2/4/10 on
test vs persistence baseline (last observed state repeated),
and per-horizon F1/ROC degradation across rollout steps.

## Success / failure criteria (predeclared)

- Dynamics learned: rollout state MAE below persistence at
  steps 1, 2 and 4. If not, the model has not demonstrably
  learned transition dynamics beyond copying, whatever F1 says.
- Earns challenger consideration (registry -> shadow -> gate,
  owner decision): ensemble F1 >= 0.707 (champion) AND quiet
  h1 >= 0.40 AND episodes <= 42 AND onsets >= 1/5.
- Stretch: F1 >= 0.757 (best comparator).
- Anything else is a recorded negative/partial result. No
  test tuning, no seed/threshold/architecture retro-selection;
  a revised design is a new predeclared ADR.
- Sustained-risk language only. Onsets 1/5 is not early
  warning; an early-warning claim requires onsets >= 3/5 at
  the predeclared alert budget, which no model has approached.

## Consequences

- Champion serving untouched; world model is research/
  challenger evidence until owner promotion via registry gate
  (ADR-0033), including serving-contract work.
- Console/API rollout view only if the model is presentable
  (trajectory timeline + predicted-state evolution), labelled
  research/challenger, earth palette per frontend spec.
- W3 (MITRE stage progression from rollout states) builds on
  this latent trajectory if W2 dynamics evidence supports it.
