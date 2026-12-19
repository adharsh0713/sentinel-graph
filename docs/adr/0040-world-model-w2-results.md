# ADR-0040: Phase W2 world-model results — partial/negative, dynamics criterion failed

Date: 2026-12-19
Status: Accepted (results recorded; no promotion — predeclared
challenger criteria not met, owner decision stands regardless)

## Context

ADR-0039 predeclared the W2 RSSM world model and its success
criteria before training: latent dynamics P(z_t | z_{t-1}, h_{t-1})
over aggregate (24) + host full-coverage (24) + mask (1) states,
K-step prior rollout, risk read off the simulated trajectory,
locked protocol (5/2/3, corrected grid, 5 seeds, val FPR<=5%
thresholds). Training completed 2026-12-19 (1,434 s, resumable
per-seed cache after a runtime restart killed the first run);
packaging was interrupted and finished after owner approval the
same day. Report: `reports/world_model_w2.json`; checkpoints:
`models/world_model_w2/` (5 seeds + normalisation).

## Results (5-seed ensemble, test, mean over horizons)

| Model | F1 | ROC | PR | Val ROC | Quiet h1 | ECE | Episodes | Onsets |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| World model RSSM rollout | 0.685 | 0.869 | 0.808 | 0.581 | 0.620 | 0.263 | 54 (17 false) | 1/5 |
| No-rollout-loss ablation | 0.651 | 0.874 | 0.822 | 0.580 | 0.561 | 0.175 | 83 (11 false) | 0/5 |
| GRU+host full-coverage | 0.757 | 0.903 | 0.869 | 0.582 | 0.674 | 0.126 | 39 | 1/5 |
| SentinelNet full-coverage | 0.739 | 0.913 | 0.876 | 0.589 | 0.623 | 0.163 | 42 | 1/5 |
| Champion (subset recipe) | 0.707 | 0.832 | 0.833 | 0.597 | 0.213 | 0.143 | 16 | 0/5 |
| Logistic baseline | 0.012 | — | — | — | — | — | — | — |

Per-day h1 (28 Feb / 1 Mar infiltration / 2 Mar botnet):
0.740 / 0.500 / 0.750. Per-horizon F1 0.697 / 0.695 / 0.687 /
0.660 at 30/60/120/300 s — rollout degradation is mild.
Per-seed F1 0.395–0.742 (mean 0.598 ± 0.142): high seed
variance. Onset risk trajectory flat ~0.66 from -60 s to
+120 s; onsets 1/5 is not early warning. Rollout loss helps
(+0.034 F1, episodes 83 -> 54, onsets 0 -> 1) but does not
close the gap.

## Dynamics evidence — predeclared criterion FAILED

Decoded rollout state MAE (standardised space) vs persistence:
step 1: 0.558 vs 0.323; step 2: 0.556 vs 0.342; step 4:
0.556 vs 0.364; step 10: 0.565 vs 0.400. The decoder's
imagined states are worse than copying the last observed state
at every step, and MAE is nearly constant across steps. The
latent carries risk-relevant signal (quiet h1 0.620, near
SentinelNet-full) but not faithful state content.

Against ADR-0039 criteria: dynamics-learned FAILS (MAE not
below persistence at steps 1/2/4); challenger consideration
FAILS (F1 0.685 < 0.707 champion, episodes 54 > 42; quiet
0.620 >= 0.40 and onsets 1/5 pass); stretch not met. This is
a recorded partial/negative result. No test tuning, no
seed/threshold/architecture retro-selection was done to
rescue it.

Attribution (gradient x input, not SHAP) works on rollout
risk: top driver `host_syn_ratio_host_max` on a 1 Mar
infiltration window, risk timeline decaying 0.579 -> 0.450
over 10 rollout steps (report `attribution_example`).

## Decision

- No promotion, no registry entry as challenger: criteria
  not met. Champion serving untouched.
- Evaluation view serves `world_model_w2` rows plus a rollout
  trajectory panel, labelled research/challenger with the
  failed dynamics criterion stated on the panel.
- W3 (MITRE stage progression from rollout states) does not
  build on this latent. A revised design — e.g. heavier
  decoder/state-prediction weight, longer training, W1 packet
  block as third stream — requires a new predeclared ADR.

## Caveats

- Sustained-risk forecasting only; onsets 1/5, flat onset
  trajectory, ECE 0.263 (poor calibration, raw probabilities).
- Tue-20/Wed-21 host block train-mean imputed + mask 0, as
  in ADR-0023/0037. Cross-dataset transfer not re-measured.
