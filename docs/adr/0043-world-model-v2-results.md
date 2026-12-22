# ADR-0043: World model v2 results — dynamics criterion failed again, F1 improved

Date: 2026-12-22
Status: Accepted (results of ADR-0041 predeclared design; no promotion)

## Context

ADR-0041 predeclared the v2 RSSM redesign (per-block encoders,
h192/z64, residual delta decoder anchored on persistence,
rollout state loss weight 5.0, KL balancing, 60 epochs,
aggregate24+host24+packet24+mask 73-feature states) and its
success criteria before any v2 training. Training ran after
W1 packet coverage reached 1.0 and the W1 packet arms finished
(ADR-0042). Locked protocol unchanged: chronological 5/2/3,
corrected 30s grid, 10-state history, per-horizon thresholds on
validation at FPR<=5% (alert-budget policy, ADR-0020), horizons
30/60/120/300s = rollout steps 1/2/4/10, seeds 42/1/7/123/2024,
ensemble = mean risk across seeds. Full numbers:
`reports/world_model_v2.json`; checkpoints in
`models/world_model_v2/`.

## Dynamics verdict: FAIL (predeclared criterion)

Criterion: decoded rollout state MAE below persistence at steps
1, 2 and 4. Result: worse than persistence at every step,
overall and in every feature block.

| Step | World model | Persistence | Aggregate | Agg. persist. | Host | Host persist. | Packet | Packet persist. |
|---|---|---|---|---|---|---|---|---|
| 1 (30s) | 0.394 | 0.393 | 0.304 | 0.303 | 0.357 | 0.356 | 0.537 | 0.536 |
| 2 (60s) | 0.422 | 0.419 | 0.315 | 0.312 | 0.389 | 0.386 | 0.579 | 0.577 |
| 4 (120s) | 0.459 | 0.452 | 0.323 | 0.315 | 0.434 | 0.428 | 0.638 | 0.632 |
| 10 (300s) | 0.523 | 0.502 | 0.354 | 0.329 | 0.506 | 0.488 | 0.725 | 0.709 |

The residual decoder closed most of v1's gap (v1 MAE ~0.56 flat
vs persistence 0.32-0.40; v2 now tracks persistence closely and
degrades with step like persistence does), but the learned
corrections are net-negative at every horizon: v2 has still not
demonstrably learned transition dynamics beyond copying,
whatever F1 says. Per ADR-0041, W3 (MITRE stage progression from
rollout states) does not build on this latent.

## Risk metrics (ensemble, mean over horizons unless noted)

- F1 0.732, ROC 0.884, PR 0.855, val ROC 0.603, ECE 0.069
- Per-horizon F1: 30s 0.745, 60s 0.743, 120s 0.735, 300s 0.704
- Per-day h1 F1: 28 Feb 0.780, 1 Mar (infiltration) 0.533,
  2 Mar (botnet) 0.814; quiet h1 0.656
- Alert episodes (h1): 61 total, 14 false; onsets 1/5
- Onset risk trajectory (mean): -60s 0.412, -30s 0.358, +0s
  0.333, +30s 0.327, +60s 0.392, +120s 0.502. Sustained-risk
  signal, not early warning (1/5 is below the predeclared 3/5
  bar for any early-warning claim).
- Per-seed F1: mean 0.712, sd 0.049, range 0.658-0.760
  (42: 0.716, 1: 0.760, 7: 0.668, 123: 0.658, 2024: 0.760);
  per-seed ROC mean 0.880, PR mean 0.851, val ROC mean 0.595,
  ECE mean 0.132, quiet h1 mean 0.655, episodes mean 63.6
  (41-99), false episodes mean 14.0, onsets 1/5 every seed.

## Comparators

| Model | F1 | Quiet h1 | Onsets | Episodes |
|---|---|---|---|---|
| GRU+host full-coverage | 0.757 | 0.674 | 1/5 | 39 |
| SentinelNet full-coverage | 0.739 | 0.623 | 1/5 | 42 |
| **World model v2 (this ADR)** | **0.732** | **0.656** | **1/5** | **61** |
| SentinelNet+packet (W1) | 0.708 | 0.481 | 0/5 | 46 |
| Champion sentinelnet-ens5-v1 | 0.707 | 0.213 | 0/5 | 16 |
| GRU+host+packet (W1) | 0.649 | 0.500 | 0/5 | 40 |
| World model v1 | 0.685 | 0.620 | 1/5 | 54 |

## Judgement against predeclared criteria (ADR-0041)

- Dynamics learned: **FAIL** (above).
- Earns challenger consideration (dynamics PASS and F1 >= 0.707
  and quiet >= 0.40 and episodes <= 42 and onsets >= 1/5):
  **not earned** — dynamics failed and episodes 61 > 42, though
  F1, quiet and onsets individually clear their bars.
- Stretch (F1 >= best W1 packet arm 0.708): met on F1 alone,
  but the stretch does not override the dynamics failure.
- Recorded as a partial/negative result: risk read off the
  rollout improved materially over v1 (F1 0.685 -> 0.732,
  ECE 0.263 -> 0.069, quiet 0.620 -> 0.656) and beats the
  champion and both W1 packet arms on F1, but at 61 episodes
  (vs champion 16, GRU+host 39) and with dynamics unproven.
  No test tuning, no seed/threshold/architecture
  retro-selection; any v3 is a new predeclared ADR.

## Consequences

- No promotion. Per owner rule (2026-12-19) the final champion
  decision happens only after all model tests complete;
  champion serving untouched. V2 is labelled research/challenger
  in the Evaluation view with the dynamics FAIL on-panel.
- W3 does not proceed on this latent (ADR-0041 condition).
- Training note: first run was interrupted (SIGTERM) during
  seed 2024; the per-seed cache resumed cleanly and only that
  seed retrained. Results are from the completed 5-seed run.
