# Probabilistic GRU challenger — design (Stage 0, 2026-12-26)

Status: design frozen by ADR-0076/0077 before any training and before
any sealed access. This document is the mathematical specification;
ADR-0077 is the binding protocol (data partitions, comparators,
gates). Where they differ, ADR-0077 wins and the difference is a bug
to fix in this document, not a degree of freedom to exploit.

Motivation, from `docs/research/scoped_gap_audit.md`: latent RSSMs
(v1–v6) proved free-running transition dynamics only on a compact
23-dim subset, only where state changes, and paid for protected
dynamics with risk quality every time (v4 F1 0.566, v5 0.482 vs v2
joint 0.732). No model in the programme has (a) modelled the
transition distribution in observation space, (b) rolled out *sampled*
trajectories with propagated uncertainty (all RSSM evaluation rolled
prior means), or (c) trained its risk readout on generated states.
This challenger does exactly those three things and nothing else new:
same schema, same splits, same horizons, same comparator set.

## 1. Formulation

State `S_t ∈ R^49` is the existing 30 s state: 24 aggregate +
24 host features + coverage mask `m_t ∈ {0,1}`
(`models/champion/manifest.json:feature_contract`). Write
`S_t = (x_t, m_t)` with `x_t ∈ R^48` the generated part. The mask is
sensor availability, not traffic: it is **conditioned on, never
generated** (Section 5).

History length `L = 10` (5 minutes, champion contract). The model is

```
p_theta(x_{t+1} | S_{t-L+1:t})                       (one step)
p_theta(x_{t+1:t+K} | S_{t-L+1:t})
  = prod_{k=1..K} p_theta(x_{t+k} | S_{t-L+k : t+k-1})   (K = 10)
```

with generated states fed back as history during rollout
(free-running). Horizons of interest are steps k ∈ {1, 2, 4, 10}
(30/60/120/300 s), matching every prior arm. Labels are never inputs.
Risk at horizon k is a readout of the generated trajectory
(Section 6), never a direct head on the observed history — that is
the champion's formulation and repeating it would not be a challenger.

Factorisation across features, given the recurrent state `h`:

```
p_theta(x_{t+1} | h_t) = prod_{j=1..48} p_theta,j(x_{t+1,j} | h_t)
```

Conditional independence given `h_t` is a stated limitation:
cross-feature constraints (max ≥ mean, sum vs mean×count, ratios
summing near 1) are encouraged only through `h_t`, not enforced.
Generated states are projected back into the valid range per feature
(Section 3) before being fed back; constraint-violation rate on
generated states is a reported rollout diagnostic (Section 8), not
hidden.

## 2. Encoder

Per observed or generated state, build the input vector

```
u_t = [ phi(x_t) ; m_t ; phi(x_t) - phi(x_{t-1}) ]   in R^{97}
```

where `phi` is the fixed per-feature transform of Section 3
(standardised transformed space; Δ term zero at the first history
step, as in the champion). Then

```
e_t = W_e u_t + b_e                       (linear, 97 -> 128, ReLU, dropout 0.1)
h_t = GRU(e_t, h_{t-1})                   (1 layer, hidden 192)
```

One GRU, not dual-stream: the champion's dual-stream split is a
classification inductive bias; a transition model must represent
aggregate↔host coupling in one state. Hidden 192 matches the RSSM
v2–v6 recurrent width so capacity is comparable to the arms it is
judged against. `h_{t-L}` initialises at zero; the 10-step history is
the burn-in, exactly as in prior arms. No attention pooling: the
distribution head reads the final recurrent state at each step,
because rollout needs a state at every step, not a pooled summary.

Distribution head (per step):

```
g_t = MLP(h_t)      192 -> 256 -> 256, ReLU, dropout 0.1
params_{t+1,j} = A_j g_t + c_j    for each feature j, group-specific
                                  parameterisation (Section 3)
```

## 3. Feature-type classification and distribution families

Transforms `phi_j` and families are fixed here, before training.
Rationale per group: support and tail behaviour of the feature as
defined in `src/pipeline/m2_inference.py` (aggregate) and
`src/pipeline/host_packet_features.py` (host), not fitted
distributional tests on any evaluation data. All location/scale
parameters are predicted per step; all transform constants
(standardisation mean/std in transformed space) are fit on the
training split only and stored in the checkpoint manifest.

### Group A — non-negative heavy-tailed volume/rate/duration (15 aggregate)

`total_packets_{mean,sum,max}`, `total_bytes_{mean,sum,max}`,
`avg_packet_size_{mean,max}`, `byte_rate_{mean,max}`,
`packet_rate_{mean,max}`, `flow_duration_{mean,max}`,
`dst_port_entropy` (host; ≥ 0, effectively unbounded above at this
scale), `burstiness_cv` (host; ≥ 0).

- Transform: `phi(x) = log1p(x)`, standardised.
- Family: **zero-inflated Student-t in log space**:
  `P(x=0) = pi_j(h)` (Bernoulli head); given x > 0,
  `log1p(x) ~ StudentT(nu_j, mu_j(h), sigma_j(h))` with `nu_j`
  learned per feature, clamped to [2.5, 30].
- Justification: these are sums/maxima/rates over flows — zero in
  empty bins (a real point mass, since empty bins are zero states),
  otherwise multiplicative and heavy-tailed (DDoS days shift them by
  orders of magnitude; champion `feature_std` exceeds `feature_mean`
  several-fold on sums). A Gaussian in raw space (the implicit RSSM
  decoder loss) is dominated by the loudest states; log-space
  Student-t gives proper NLL under heavy tails without letting
  extreme states own the gradient. The zero hurdle prevents the
  continuous part from wasting mass near zero.

### Group B — bounded fractions/ratios in [0,1] (17)

Aggregate: `fwd_ratio_{mean,max}`, `bwd_ratio_{mean,max}`,
`syn_rate_{mean,max}`, `ack_rate_{mean,max}`, `rst_rate_{mean,max}`.
Host: `new_src_rate`, `new_edge_rate`, `max_host_packet_share`,
`syn_ratio_host_max`, `rst_ratio_host_max`, `rare_port_packet_frac`,
`small_packet_frac`, `syn_noack_frac`.

- Transform: `phi(x) = logit(clip(x, eps, 1-eps))`, eps = 1e-3,
  standardised (encoder input only).
- Family: **zero-and-one-inflated Beta**: masses `pi0_j(h)`,
  `pi1_j(h)` at exactly 0 and 1 (softmax over {0, interior, 1});
  interior `~ Beta(alpha_j(h), beta_j(h))`, parameterised by mean
  `mu = sigmoid(a_j(h))` and concentration
  `kappa = softplus(b_j(h)) + 2`.
- Justification: flag rates and shares pile up at 0 (no SYN/RST in a
  quiet bin; shrinkage denominators in host ratios still produce
  exact 0) and occasionally saturate at 1 (single-flow bins,
  single-host dominance). A plain Beta cannot put mass on the
  endpoints; a Gaussian on logit space smears both piles. ZOIB is
  the minimal family that respects the support.

### Group C — log-counts (13 host)

`log_active_src_hosts`, `log_active_dst_hosts`,
`log_distinct_src_all`, `log_distinct_dst_all`, `log_new_src_hosts`,
`log_edge_count`, `log_new_edges`, `log_fan_out_max`,
`log_fan_in_max`, `log_external_peers_max`,
`log_distinct_dst_ports`, `log_rare_port_hosts`,
`log_coverage_packets`.

- Transform: identity (already `log1p(count)` by construction),
  standardised.
- Family: **zero-inflated Student-t** as in Group A but without the
  extra log: mass at exactly 0 (log1p(0), i.e. count 0 — common for
  new-host/new-edge features), continuous Student-t above.
- Justification: counts of hosts/edges/ports are overdispersed
  relative to Poisson and the schema already log-transforms them;
  modelling the stored quantity directly keeps generated states in
  schema space with no inverse-transform mismatch. A discrete
  count family on `expm1(x)` was considered and rejected: the stored
  features are float32 log values, several are maxima over hosts
  (fan-in/out) rather than counts of events, and exact-integer
  generation buys nothing the readout can use.

### Group D — coverage ratio in [0,2] (1 host)

`coverage_ratio` (clipped ratio of capture-observed packets to
flow-CSV packet total; an indicator, not a rate — see
`host_packet_features.py` comment).

- Family: **scaled zero-inflated Beta on [0,2]** (Group B machinery
  with support scaled by 2, mass at 0 only; the clip at 2 is a
  censoring point, treated as interior mass near the boundary, and
  generated values are clipped to [0,2] on feedback).
- Justification: bounded, zero-inflated, and semantically a
  data-quality indicator; it must be generated (it is part of the
  host block the readout sees) but must never be interpreted as
  traffic dynamics. Its NLL is reported separately so a dynamics
  win cannot be manufactured from coverage prediction.

### Not generated

- `host_coverage_mask` (m_t): carried forward from the last observed
  value during rollout unless a missingness scenario is explicitly
  supplied to the rollout interface. When m=0 in history, the host
  block input is the train-mean imputation exactly as serving does
  today, and the mask tells the encoder so. Mixed-mask histories
  (some states observed, some not) are consumed per-state — fixing
  the all-or-nothing degradation in current serving
  (audit Section 7.4) for this challenger.
- Packet block (24, `src/pipeline/packet_features.py`): excluded.
  ADR-0042 is a settled negative; adding it would need a new
  amendment, not a silent schema change. If ever added, its groups
  classify as: TTL/window/payload moments → Group A; fragment/scan/
  retransmission/protocol fractions → Group B; log-counts → Group C.

Generated-state projection on feedback: Group A/C samples below 0
after inverse transform clip to 0; Group B to [0,1]; Group D to
[0,2]; all features clip to the training-split [min, max] range
expanded by 10% of range, per feature. Clipping rates are logged;
a model that needs heavy clipping is miscalibrated and the rollout
tests (Section 8) bound it.

## 4. Training objective: NLL + free-running rollout loss

Training sequences: 20 consecutive states (10 history + 10 future)
within a single day, stride 1, training split only for gradient
updates (validation used only as ADR-0077 specifies). Standardisation
and transform constants from the training split only.

Stage A — dynamics (the only stage that touches encoder/GRU/head):

```
L_dyn = L_1step + lambda_roll * L_roll,     lambda_roll = 1.0

L_1step = mean over t in history+future of
          -log p_theta(x_{t+1} | S_{t-L+1:t})        (teacher-forced)

L_roll  = mean over k=1..10 of
          -log p_theta(x_{t+k} | generated history to t+k-1)
```

`L_roll` is computed on **sampled** free-running trajectories:
starting from the observed 10-state history, sample
`x_hat_{t+1} ~ p_theta(. | history)`, feed it back (with mask
carried), sample `x_hat_{t+2}`, and so on; at each step score the
*true* `x_{t+k}` under the predictive distribution produced from
the generated history. This is a proper scoring rule for the
multi-step predictive distribution and directly optimises the
quantity the dynamics gate measures, unlike RSSM v1 (rollout
supervised only through risk) and v2/v3 (rollout state loss on
means/Huber, not likelihood). One sampled trajectory per sequence
per update (gradient through the sample is not required: the NLL
term at step k depends on parameters through the predictive
distribution given generated inputs; generated inputs are treated
as constants, i.e. stop-gradient on sampled states — the standard
scheduled-sampling estimator, avoiding high-variance score-function
gradients).

Scheduled sampling inside the teacher-forced term: with probability
`p_ss` per step, the input state `x_t` is replaced by a sample from
`p_theta(. | history before t)` (stop-gradient), so the encoder sees
its own generated states during one-step training too.
`p_ss` anneals linearly 0 → 0.5 over Stage A epochs 0–30 and holds
at 0.5. This targets exposure bias, the recorded failure mode of
mean-rollout evaluation hiding sampled-rollout drift.

Group weighting: NLL is averaged per feature within group, then
groups are weighted A 1.0 / B 1.0 / C 1.0 / D 0.25, so the single
coverage feature cannot dominate and bounded fractions are not
drowned by volume features. Per-feature NLL is logged for diagnosis;
no per-feature weight is tuned on validation or sealed data.

Optimiser/config (frozen in ADR-0077): AdamW lr 1e-3, weight decay
1e-4, batch 256, grad-clip 1.0, cosine decay, max 60 epochs,
checkpoint = minimum validation free-running NLL (`L_roll` on
validation sequences; dynamics-only selection, the v4 lesson —
risk-dominated composite selection starved every RSSM decoder).
Seeds 42/1/7/123/2024, ensemble throughout. No early stopping on
risk, no threshold selection anywhere in training.

## 5. Uncertainty propagation

Inference rolls out `M = 32` sampled trajectories per ensemble
member (5 members → 160 trajectories), each feeding its own sampled
states back through the GRU. Reported per horizon k:

- predictive mean/median and 10/90% quantiles per feature
  (from trajectory samples, inverse-transformed);
- risk distribution (Section 6 readout applied per trajectory):
  mean risk (the headline score), median, 10/90% quantiles;
- trajectory spread diagnostics: mean per-feature predictive
  std in transformed space, by group.

Ensemble spread (across seeds) and trajectory spread (within seed)
are reported separately; conflating them overstates or understates
uncertainty depending on regime. Calibration of the predictive
distribution is checked on dev only: probability-integral-transform
histograms per group and empirical coverage of 50/80/95% intervals
per horizon. These are diagnostics with predeclared reporting, not
selection criteria — no recalibration layer is fitted in this
challenger (ADR-0028/0073: recalibrators fitted on one regime do not
transfer; pretending otherwise is how ECE 0.14 became a surprise).

Mask scenarios: default rollout carries the last observed mask
forward. The interface also accepts an explicit future mask vector
(e.g. "host stream dies at step 3") so degraded-mode behaviour is
testable; when a future mask is 0, the generated host block is
replaced by train-mean imputation before feedback, matching serving
semantics, and the trajectory is labelled degraded.

## 6. Risk readout from generated states

Stage B — readout only, dynamics frozen, stop-gradient everywhere
into Stage A parameters (the v6 detached lesson; joint training is
the v2/v3 failure, frozen-latent-only readout is the v4/v5 failure —
this readout sees generated *observation* states, which neither had):

```
r_k = MLP_read([ h_{t+k}, phi(x_hat_{t+k}), phi(x_hat_{t+k}) - phi(x_t),
                 spread_k, emb(k) ])   -> risk logit, intensity
```

- `h_{t+k}`: recurrent state after consuming generated states to k.
- `phi(x_hat_{t+k})`: generated state in transformed space — the
  readout judges the simulated network state, not a latent summary.
- delta vs last observed state: change is the signal persistence
  cannot express.
- `spread_k`: per-group predictive std at step k (4 numbers) — the
  readout may discount risk when the dynamics are uncertain.
- `emb(k)`: learned horizon embedding, k ∈ {1,2,4,10} as training
  samples (shared MLP, as in v5), so one readout serves all horizons.
- MLP  (192+48+48+4+8) -> 128 -> 64, dropout 0.1.

Training data for Stage B: generated trajectories from the frozen
Stage A ensemble members over training-split histories (each member
reads its own generated states; readout is per-member, ensemble =
mean risk). Loss: class-weighted BCE (pos-weight from training
split, as prior arms) + 2·L1 intensity, labels = attack/intensity of
the true state at t+k. Fixed 20 epochs, final-epoch weights, **no
checkpoint selection on validation risk** (ADR-0052/0056: validation
risk selection is regime-poisoned; v4's val-ROC selection peaked at
epoch 0–1). Readout training on generated states is the point:
at inference the readout only ever sees generated states, so
training it on observed states (v4/v5 partially did, via last-observed
features) is a train/serve mismatch this design removes. The
last-observed state enters only through the delta term.

Operating point: headline risk comparison is threshold-free
(PR-AUC). F1 is reported at fixed 0.5 (ADR-0052 lesson) with alarm
rate and episode counts; no validation-FPR threshold is selected for
this challenger, and no threshold is fitted on sealed data, ever.

## 7. Rollout interface

Internal Python interface (new module, e.g.
`src/pipeline/probabilistic_gru.py`), champion serving untouched:

```python
class ProbabilisticGRUEnsemble:
    @classmethod
    def load(cls, checkpoint_dir) -> "ProbabilisticGRUEnsemble"
    def rollout(self, history, masks, horizon_steps=10,
                trajectories=32, seed=0, future_masks=None) -> RolloutResult
```

- `history`: float array `(10, 48)` raw schema values (aggregate 24
  + host 24, manifest order); `masks`: `(10,)` in {0,1}. Mixed masks
  allowed. NaN/inf rejected with the same error discipline as
  `ChampionEngine._build_input`.
- `RolloutResult`: per step k=1..10 — sampled states
  `(members, trajectories, 48)` raw space, predictive quantiles,
  per-group spread, risk samples `(members, trajectories)` at
  k ∈ {1,2,4,10}, mean risk, intensity mean, degraded flag +
  reason, clipping rate, model version, schema hash, seed.
- Deterministic given `(history, masks, seed, checkpoint)`:
  sampling uses a seeded generator per member; same inputs → same
  outputs, bit-for-bit on CPU. This is a test, not a hope
  (Section 8).
- Latency budget: 160 trajectories × 10 steps through a 192-wide GRU
  is small next to the champion's attribution cost, but it is
  measured and reported against the live emit lag (185 s, audit
  Section 6) rather than asserted. If p95 rollout latency exceeds
  1 s on CPU, trajectories drop to 16/member by amendment, not by
  silent config drift.

## 8. Rollout tests (required before any sealed run)

In `tests/test_probabilistic_gru.py`, synthetic data only (the
`test_final_test_run.py` pattern — tests never load evaluation data):

1. Shape/contract: history (10,48) + masks → steps 1..10, horizons
   {1,2,4,10} present, risk in [0,1], intensity in [0,1].
2. Seed determinism: identical inputs+seed → identical samples;
   different seed → different samples, same schema.
3. No NaN/inf in samples, quantiles, or risk over 1,000 synthetic
   histories including all-zero, saturated-fraction, and
   extreme-volume states.
4. Support: Group B samples in [0,1], Group D in [0,2], Group A/C
   ≥ 0 after projection; clipping rate reported and < 5% on
   synthetic in-distribution histories.
5. Mask handling: all-zero masks → degraded labelled, host block
   imputed; mixed masks consumed per-state; future-mask scenario
   honoured.
6. Stop-gradient: Stage B loss produces zero gradient in Stage A
   parameters (the v6 unit-test pattern).
7. Uncertainty sanity: predictive spread at step 10 ≥ step 1 on
   synthetic histories (median over histories); interval coverage
   function correct on known distributions.
8. Checkpoint round-trip: save/load reproduces rollout outputs;
   schema-hash mismatch refuses to load.

## 9. Checkpoint and schema versioning

Checkpoint directory `models/probabilistic_gru/` (created only when
training runs under ADR-0077), mirroring the champion manifest
discipline:

- `manifest.json`: `version` (`probgru-ens5-v1`), `schema_version`
  (1), ordered feature names (48 + mask), `schema_sha256` over the
  canonical JSON of feature names + group assignment + transforms,
  per-feature transform constants and training-split standardisation
  statistics, group weights, architecture hyperparameters, training
  config hash, git revision, data-split manifest (days per partition,
  window counts), seeds, per-member file + SHA-256, Stage A selected
  epochs, caveats. No thresholds (none are selected).
- Members `member_seed{42,1,7,123,2024}.pt`, `weights_only=True`
  loading, hash-verified on load like the registry.
- Registry entry (candidate status only, via ADR-0033 machinery)
  must carry the schema hash and dynamics evidence fields the
  current gate lacks (audit Section 2); registering without them is
  out of protocol. Promotion remains an owner decision through the
  gate plus ADR-0077 gates; nothing in this design auto-promotes.
- Schema changes (feature added/removed/reordered, transform or
  family changed) bump `schema_version` and require a new amendment
  ADR before training. Silent schema drift is the failure this
  section exists to prevent.

## 10. What this design does not claim

- No early warning: onset evidence is settled negative
  (ADR-0055/0065); onsets are reported, never gated, never claimed.
- No MITRE stage progression (ADR-0067 negative); candidate +
  abstention stands.
- No cross-network generalisation: sealed evaluation measures it,
  the design does not assume it (ADR-0029/0069/0071 bounds).
- No calibrated probabilities by construction: NLL training plus
  trajectory spread is a better starting point than a direct head,
  and dev coverage checks will say how far off it is. Local labelled
  data remains required for thresholds/calibration on any new
  network.
- Dynamics success is defined by ADR-0077's gate against the
  strongest simple baseline, not by this document's plausibility.
  If the gate fails, this is recorded as another bound, like v1–v3,
  and the champion keeps serving.
