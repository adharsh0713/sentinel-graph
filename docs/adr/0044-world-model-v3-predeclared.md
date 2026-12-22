# ADR-0044: World model v3 — compact moving state, transition-scored dynamics, predeclared

Date: 2026-12-22
Status: Accepted (predeclared before any v3 training/results; no promotion)

## Context

Owner directed 2026-12-22: "Plan and build v3", after asking how
the world model can prove dynamics, the core claim. V1
(ADR-0039/0040) failed dynamics outright (rollout MAE ~0.56 vs
persistence 0.32-0.40). V2 (ADR-0041/0043) closed almost all of
that gap with a residual delta decoder, rollout state loss and
KL balancing, but its learned corrections were still net-negative
at every step (step 1: 0.394 vs persistence 0.393; step 10:
0.523 vs 0.502), while forecasting improved to F1 0.732,
onsets 1/5, 61 episodes. States are 30s aggregates on the
corrected grid; horizons 30/60/120/300s = rollout steps 1/2/4/10.

## Diagnosis carried into v3

1. **Overall MAE is dominated by quiet steps.** Most 30s states
   barely move, so persistence is near-optimal there and any
   learned delta is mostly noise tax. Dynamics, if learned at
   all, must show where the state actually changes. V2 trained
   and was scored uniformly, so capacity and the criterion both
   spent themselves on steps where copying already wins.
2. **The predicted state was too broad and too noisy.** V2
   decoded all 72 features. On train/validation only, the packet
   block has the lowest lag-1 autocorrelation (mean 0.549 vs
   aggregate 0.699, host 0.798), the lowest attack relevance
   (|standardised attack-vs-benign mean gap| 0.141 vs 0.384 /
   0.281) and the highest step-1 persistence MAE (0.339 vs
   0.261 / 0.210); W1 (ADR-0042) independently showed the packet
   block does not help forecasting. Several aggregate/host dims
   are near-static (step-1 persistence MAE < 0.10) or
   attack-irrelevant; decoding them dilutes the state loss.
3. **Train/eval rollout mismatch.** V2's rollout state loss used
   sampled prior latents; evaluation rolls prior means. The
   decoder was trained to correct sampling noise that evaluation
   never presents, which biases deltas toward shrinkage/noise
   rather than the mean trajectory actually scored.

## Decision: v3 changes, each tied to a diagnosed cause

Input contract: 49-feature state = aggregate 24 + host 24
(full-coverage) + coverage mask 1. Packet block excluded
(cause 2; W1 evidence). Labels are never inputs.

1. **Compact moving predicted state (23 dims).** The decoder
   predicts deltas only for dims selected from train/validation
   statistics alone by predeclared criteria: step-1 persistence
   MAE >= 0.10 (it moves), lag-1 autocorrelation >= 0.50 (it has
   learnable structure), attack relevance >= 0.15 (it matters).
   Selected: total_packets_max, total_bytes_sum, total_bytes_max,
   fwd_ratio_mean, fwd_ratio_max, bwd_ratio_mean, bwd_ratio_max,
   packet_rate_mean, packet_rate_max, syn_rate_max,
   ack_rate_mean, rst_rate_mean, flow_duration_max,
   host_new_src_rate, host_log_fan_out_max, host_log_fan_in_max,
   host_max_host_packet_share, host_rst_ratio_host_max,
   host_dst_port_entropy, host_log_distinct_dst_ports,
   host_rare_port_packet_frac, host_burstiness_cv,
   host_log_coverage_packets. The encoder still observes all 49
   inputs; reconstruction and rollout state losses apply to the
   23 predicted dims only. (Cause 2.)
2. **Transition-weighted rollout state loss.** For each rollout
   step s in 1..10, a training window-step is a transition if
   mean |actual compact-state change from last observed state|
   exceeds tau_s, the 75th percentile of that quantity on
   validation windows. Transition window-steps get state-loss
   weight 4.0, others 1.0 (weights from training targets only,
   thresholds from validation only; tau values recorded in the
   report). (Cause 1.)
3. **Deterministic mean rollout in the state loss.** Rollout
   state/risk/intensity losses use prior-mean rollout, matching
   evaluation. Posterior sampling and KL balancing are unchanged
   during observation. (Cause 3.)
4. **Near-persistence decoder init.** Decoder output layer
   initialised with small gain (0.01) so training starts at
   persistence and deltas must earn their magnitude.

Kept from v2: per-block encoders (now 2 blocks + mask), h=192,
z=64, residual delta decoder anchored on persistence (compact
dims), reconstruction Huber weight 2.0, rollout state weight
5.0, risk BCE 1.0, intensity L1 1.0, KL balancing 0.8/0.2 with
free-bits 0.01/dim weight 0.1, 60 epochs, AdamW lr 1e-3 cosine
to 1e-4, batch 256, grad-clip 1.0, best-validation-composite
checkpoint, seeds 42/1/7/123/2024, ensemble = mean risk.
20-state training sequences (10 history + 10 future).

## Predeclared evaluation (locked protocol, unchanged)

Chronological 5/2/3, corrected 30s grid, 10-state history,
per-horizon thresholds on validation at FPR<=5% (ADR-0020),
horizons 30/60/120/300s. Report ensemble mean-over-horizons F1,
ROC, PR, val ROC, per-day h1 (28 Feb / 1 Mar / 2 Mar), quiet
h1, ECE, alert episodes (total/false), onsets x/5, onset risk
trajectory, per-seed spread, per-horizon degradation.

Dynamics evidence (PASS/FAIL, reported regardless of F1),
compact 23-dim state, standardised space, steps 1/2/4/10:
- **Transition subset (criterion):** test window-steps whose
  mean |actual compact change from last observed| exceeds the
  validation tau_s above. Rollout MAE vs persistence MAE, with
  subset sizes.
- **Overall compact MAE** vs persistence (honest context; the
  v2-style criterion, reported but not the v3 pass bar).
- **Full 48-dim MAE** with non-predicted dims persistence-filled
  (diagnostic against compact-state gaming).
- **Label-change subset:** window-steps where attack presence
  differs from last observed state (diagnostic).
- **Baselines on the transition subset:** persistence,
  train-mean state, and damped persistence
  (last + k*(train_mean - last), k per step chosen on validation
  from {0, 0.1, ..., 0.5}) so a trivial mean-reversion win
  cannot masquerade as learned dynamics.

Comparators: GRU+host full-coverage F1 0.757 / quiet 0.674 /
onsets 1/5 / 39 episodes; SentinelNet full-coverage 0.739 /
0.623 / 1/5 / 42; world model v2 0.732 / 0.656 / 1/5 / 61;
champion 0.707 / 0.213 / 0/5 / 16; world model v1 0.685 /
0.620 / 1/5 / 54.

## Success / failure criteria (predeclared)

- Dynamics learned: transition-subset rollout MAE below
  persistence at steps 1, 2 and 4. If not, v3 has still not
  demonstrably learned transition dynamics beyond copying,
  whatever F1 says, and the results ADR must say so plainly and
  cost the finer-granularity alternative (15s/10s states:
  rebuild state grid and host features, roughly 2-3x sequences
  and training time) without silently rebuilding it.
- Earns challenger consideration: dynamics PASS and ensemble
  F1 >= 0.707 and quiet h1 >= 0.40 and episodes <= 42 and
  onsets >= 1/5.
- No test tuning, no seed/threshold/architecture
  retro-selection; goalposts above do not move after test
  results are seen.
- Sustained-risk language only; early-warning claim requires
  onsets >= 3/5 at the predeclared alert budget.

## Consequences

- No promotion from this ADR or its results ADR: final champion
  decision is the owner's, after all model tests (ensemble blend
  test still separate and not part of this run). Champion
  serving untouched; v3 labelled research/challenger in the
  Evaluation view with the dynamics verdict on-panel.
- Training is foreground and resumable per-seed (detached
  processes die in this VM); interruptions are diagnosed,
  fixed and rerun.
