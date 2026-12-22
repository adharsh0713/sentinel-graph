# ADR-0045: World model v3 results — dynamics failed on transitions too, F1 regressed

Date: 2026-12-22
Status: Accepted (results of ADR-0044 predeclared design; no promotion)

## Context

ADR-0044 predeclared v3 before any v3 training: aggregate24 +
host24 + mask input (packet block excluded), compact 23-dim
moving predicted state selected from train/validation statistics,
transition-weighted rollout state loss (weight 4.0 above
validation q75 delta thresholds tau = 0.381/0.418/0.430/0.484 at
steps 1/2/4/10), deterministic prior-mean rollout in the state
loss, near-persistence decoder init. Dynamics criterion: beat
persistence rollout MAE on the transition subset at steps 1, 2
and 4. Locked protocol unchanged: chronological 5/2/3,
corrected 30s grid, 10-state history, per-horizon thresholds on
validation at FPR<=5% (ADR-0020), seeds 42/1/7/123/2024,
ensemble = mean risk. Full numbers: `reports/world_model_v3.json`;
checkpoints in `models/world_model_v3/`.

## Dynamics verdict: FAIL (predeclared criterion)

Transition subset (compact 23-dim state, standardised space):

| Step | n | World model | Persistence | Damped persistence (val k) | Train mean |
|---|---|---|---|---|---|
| 1 (30s) | 743 | 0.545 | 0.544 | 0.531 (k=0.3) | 0.747 |
| 2 (60s) | 798 | 0.590 | 0.589 | 0.569 (k=0.4) | 0.748 |
| 4 (120s) | 842 | 0.614 | 0.613 | 0.600 (k=0.5) | 0.744 |
| 10 (300s) | 768 | 0.691 | 0.688 | 0.661 (k=0.5) | 0.782 |

Overall compact MAE also fails at every step (step 1: 0.323 vs
persistence 0.323; step 10: 0.418 vs 0.413), as do the full
48-dim persistence-filled diagnostic and the label-change
subset. Scoring only where the state moves did not rescue the
claim: the learned deltas are still net-negative, now by a
smaller margin than v2. The decisive diagnostic is damped
persistence: a one-parameter mean-reversion baseline, with k
chosen on validation only, beats persistence by ~2.5% on
transition steps and beats the world model by more. Real,
learnable dynamics exist in this state representation (extreme
states revert), and v3 did not learn even that. V3 has still
not demonstrably learned transition dynamics beyond copying,
whatever F1 says.

Diagnosis, in likely order of importance:

1. **Checkpoint selection starves the decoder.** Best-validation
   composite checkpoints land at epochs 1-3 of 60 (v2: epochs
   1-2). The composite is dominated by risk BCE under the
   validation regime shift (web-attack days), which explodes as
   the risk head fits train; validation loss rises from ~4.8 to
   ~13-15 in both v2 and v3. The selected checkpoint is
   therefore a barely-trained dynamics model. Any v4 must fix
   selection first (e.g. select on validation rollout state
   loss, or a composite with capped risk term), predeclared.
2. **KL sits at its free-bits floor** (0.64 nats = 0.01 x 64),
   so the prior is again barely trained toward the posterior —
   the same inert-KL failure diagnosed in v1, at a smaller
   floor. The rollout prior the criterion measures is close to
   untrained.
3. **Risk gradients dominate.** Decoder/state gradients are an
   order of magnitude below risk-head gradients early in
   training; with selection at epoch ~3 the latent is shaped
   for risk, not state content.

## Risk metrics (ensemble, mean over horizons unless noted)

- F1 0.685, ROC 0.905, PR 0.866, val ROC 0.614, ECE 0.062
- Per-horizon F1: 30s 0.695, 60s 0.695, 120s 0.689, 300s 0.661
- Per-day h1 F1: 28 Feb 0.756, 1 Mar (infiltration) 0.563,
  2 Mar (botnet) 0.726; quiet h1 0.659
- Alert episodes (h1): 80 total, 9 false; onsets 1/5
- Onset risk trajectory (mean): -60s 0.339, -30s 0.343, +0s
  0.251, +30s 0.253, +60s 0.300, +120s 0.416. Sustained-risk
  signal, not early warning (1/5 is below the predeclared 3/5
  bar).
- Per-seed F1: mean 0.691, sd 0.052, range 0.632-0.760
  (42: 0.760, 1: 0.675, 7: 0.660, 123: 0.729, 2024: 0.632);
  per-seed ROC mean 0.894, PR mean 0.858, val ROC mean 0.610,
  ECE mean 0.090, quiet h1 mean 0.655, episodes mean 81.2
  (39-111), onsets 1/5 every seed.

Ranking improved over v2 (ROC 0.884 -> 0.905, PR 0.855 ->
0.866, val ROC 0.603 -> 0.614) but thresholded F1 regressed
(0.732 -> 0.685) with episodes up 61 -> 80: the operating point,
not the ranking, got worse.

## Comparators

| Model | F1 | Quiet h1 | Onsets | Episodes |
|---|---|---|---|---|
| GRU+host full-coverage | 0.757 | 0.674 | 1/5 | 39 |
| SentinelNet full-coverage | 0.739 | 0.623 | 1/5 | 42 |
| World model v2 | 0.732 | 0.656 | 1/5 | 61 |
| Champion sentinelnet-ens5-v1 | 0.707 | 0.213 | 0/5 | 16 |
| **World model v3 (this ADR)** | **0.685** | **0.659** | **1/5** | **80** |
| World model v1 | 0.685 | 0.620 | 1/5 | 54 |

## Judgement against predeclared criteria (ADR-0044)

- Dynamics learned (transition subset, steps 1/2/4): **FAIL**.
- Earns challenger consideration (dynamics PASS and F1 >= 0.707
  and quiet >= 0.40 and episodes <= 42 and onsets >= 1/5):
  **not earned** — dynamics failed, F1 0.685 < 0.707, episodes
  80 > 42; quiet and onsets individually clear their bars.
- Recorded as a negative result. No test tuning, no
  seed/threshold/architecture retro-selection; any v4 is a new
  predeclared ADR and must fix checkpoint selection and the KL
  floor first, since those, not the state definition, are now
  the evidenced blockers.

## Finer-granularity alternative: costed, not built

Per ADR-0044, the 15s/10s-state option was not silently built.
Cost estimate: rebuild the corrected state grid at 15s (2x) or
10s (3x) for all 10 days, re-aggregate host features at the new
grid from stored per-entry aggregates where retained (otherwise
a new PCAP pass), roughly 2-3x sequences and training time per
seed (~1h -> ~2-3h for 5 seeds at current throughput), and a
new locked-protocol comparability break: horizons, thresholds
and every comparator would need re-running at the new grid
before any claim. It also does not fix checkpoint selection or
the KL floor, which the evidence now indicts first. Recommendation:
v4 fixes selection + KL on the current grid before any grid
rebuild is considered.

## Consequences

- No promotion. Final champion decision is the owner's, after
  all model tests; the ensemble blend test remains separate and
  was not run here. Champion serving untouched; v3 labelled
  research/challenger in the Evaluation view with the dynamics
  FAIL on-panel.
- Training note: the first run was stopped mid-training after
  validation loss rose from ~4.8 to ~12; diagnosis showed v2 had
  the identical pattern (best epoch 1-2, val loss to 13-15), so
  no recipe change was made and training reran as predeclared.
  A later runtime restart interrupted final evaluation after all
  5 seed caches completed; rerun hit the per-seed cache and
  wrote the report without retraining.
