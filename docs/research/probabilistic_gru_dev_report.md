# Probabilistic GRU challenger — Stages 1–3 dev report (2026-12-26)

Protocol: ADR-0076/0077 + `docs/research/probabilistic_gru_design.md`,
frozen before training. This report is **development evidence only**:
train days (14/15/16/20/21 Feb 2018) fit everything, validation days
(22/23 Feb) selected the Stage A checkpoint (free-running NLL) and
the uncertainty settings. The exposed test days (28 Feb–2 Mar) were
never loaded by the training script (hard guard in code); no sealed
data exists yet, so **no gate verdict** is made or implied. Champion
`sentinelnet-ens5-v1`, its checkpoint, the registry, and the serving
default are untouched. Machine-readable record:
`reports/probabilistic_gru_dev.json`; checkpoints:
`models/probabilistic_gru/` (`probgru-ens5-v1`, candidate/research
only, not registered, not serving).

One design-text discrepancy, recorded not silently resolved: the
design counts Group A as 15 and Group B as 17, but its own feature
lists contain 16 and 18 names and only 16+18+13+1 sums to the 48
generated features. The lists were implemented as written.

Scheduled sampling is configurable in code; the shipped ensemble
uses the ADR-0077 frozen schedule (p 0→0.5 over epochs 0–30)
because the frozen protocol governs over re-selecting it on
validation. Validation selected: Stage A checkpoint per seed,
trajectories/member (16, by mean-risk stability), and the
abstention width threshold (0.701, val q90 of risk q90−q10 width).

## Implemented

- **Stage 1** (`src/pipeline/probabilistic_gru.py`,
  `config/probabilistic_gru.yaml`): input `[phi_std(x); m; Δphi_std]`
  (97) → linear 128 → 1-layer GRU 192 → MLP 256/256 → per-feature
  distribution parameters. Groups: A (16) zero-inflated Student-t on
  log1p, B (18) zero-and-one-inflated Beta, C (13) zero-inflated
  Student-t on stored log-counts, D (1) scaled zero-inflated Beta
  on [0,2]; mask conditioned, never generated; mixed masks consumed
  per-state, mask-0 host block train-mean imputed and labelled
  degraded. Proper hurdle NLL in raw space (endpoint masses,
  transform/standardisation Jacobians), group weights 1/1/1/0.25.
  Loss `L_1step + 1.0·L_roll` with sampled free-running rollout
  loss (stop-gradient on sampled states) and scheduled sampling.
  Checkpoint format carries schema version + `schema_sha256`
  (a9b329ba…), config hash, transform statistics; load refuses
  schema/member hash mismatch (`weights_only=True`).
- **Stage 2**: `rollout(history, horizon, mode)` /
  `ProbabilisticGRUEnsemble.rollout(...)`, horizons 1/2/4/10 steps
  (rollout to 10), deterministic (componentwise median/mean state)
  and stochastic (seeded MC trajectories, deterministic given
  history+masks+seed+checkpoint on CPU), future-mask scenarios,
  per-group spread, clipping rate, degraded labelling, risk
  quantiles and abstention flag.
- **Stage 3**: risk readout on generated states only
  (`[h, phi(x_hat), delta vs last observed, spread, emb(k)]`,
  MLP 128/64), separate sustained / onset / intensity heads and
  objectives (pos-weights 4.79 / 92.25 from train; intensity
  2·L1), trained per member on 158,144 generated-state samples
  (8 trajectories × 4,942 train windows × 4 horizons) with dynamics
  frozen and stop-gradient; labels are targets only, aligned at
  t+k (onset = attack at t+k and none in last observed state).
  Fixed 20 epochs, final-epoch weights, no validation selection.
- **ADR-0076 pre-sealed fix**: `host_graph.is_internal` /
  `build_day` take explicit `internal_cidrs`; default
  `172.31.0.0/16` preserves historical behaviour exactly for
  dataset reproduction; empty/malformed config raises instead of
  silently classifying every host external; canonicalised CIDRs
  returned for provenance (operator guide updated).

## Tested

`tests/test_probabilistic_gru.py` (26 synthetic tests, no evaluation
data) + `tests/test_host_graph.py` (5): schema partition and
champion-manifest feature order; rollout shape/horizons 1/2/4/10;
deterministic mode; seed determinism; support (B∈[0,1], D∈[0,2],
A/C≥0) and finiteness over extreme/all-zero/saturated histories;
mask handling (all-zero degraded, mixed per-state, future-mask
scenario with imputation from the death step); **feedback proof**
(intercepted GRU inputs at rollout step k+1 equal the generated
state of step k) and **no-true-future proof** (interface accepts no
future state; identical history+seed ⇒ identical rollout, changed
history ⇒ changed rollout); NLL endpoint masses, Beta sample
moments, gradient flow; uncertainty-growth sanity (median over
histories); **stop-gradient** (Stage B loss ⇒ zero gradient in all
dynamics parameters); risk-from-generated-states (seed change ⇒
generated states and risk both change); labels-not-inputs (fixed
292-wide feature vector); horizon alignment (intercepted readout
phi block equals generated state at t+k per horizon); abstention
flag; checkpoint round-trip + schema/member hash refusal; CIDR
default/explicit/fail-safe cases.

## Validated (validation days only, 2,171 windows)

Training: 5 seeds (42/1/7/123/2024), Stage A 60 epochs each
(~890 s/seed), Stage B 20 epochs (~57 s/seed), total run 4,975 s,
Python 3.12.3 / torch 2.15.0+cpu. Best Stage A epochs
37/23/50/17/24; best val free-running NLL 1.898/1.903/1.908/
1.921/1.893. One-step val NLL 1.869–1.902 (per group A ≈10.59 —
raw-space Jacobian of log1p on large volumes; B ≈−1.52; C ≈−0.52;
D ≈−9.75, see degeneracy note below); free-running step-1→10 NLL
≈1.87→1.93, i.e. sampled rollout degrades likelihood only mildly.

Transition dynamics, compact-23 standardised MAE, transition subset
(τ = train q75), mean over steps 1/2/4, predictive-mean rollout vs
train-fit baselines:

| predictor | val transition MAE | dev (train+val) |
|---|---|---|
| probabilistic GRU | 0.434 | 0.427 |
| persistence | 0.450 | 0.468 |
| damped persistence | 0.440 | 0.463 |
| train-mean | 0.565 | 0.631 |
| time-of-day | 0.563 | 0.603 |
| ridge AR | **0.405** | **0.419** |

Honest reading: the challenger beats persistence, damped
persistence, train-mean and time-of-day on the validation
transition subset, but **loses to ridge AR** (−7.3% relative on
val, −2.0% on dev; strongest simple baseline on dev = ridge AR,
named here before any sealed access per ADR-0077). Per step (val
transition MAE): step 1 0.425 vs persistence 0.407 / ridge 0.367;
step 2 0.433 vs 0.447 / 0.402; step 4 0.445 vs 0.495 / 0.444;
step 10 0.433 vs 0.541 / 0.463. The quiet-step cost is large:
overall val MAE 0.38–0.39 vs persistence 0.30–0.38 (quiet MAE
≈0.35 vs ≈0.21–0.28), the same failure shape as RSSM v4–v6.
Full-48 overall MAE 0.339–0.346 vs persistence 0.280–0.351.

Risk, validation sustained PR-AUC (prevalence 0.150, regime-inverted
quiet web-attack days): challenger **0.160** (ROC 0.552) vs matched
490-feature LR **0.187** (ROC 0.599), diff −0.027. Per horizon
challenger 0.162/0.161/0.160/0.158 vs LR 0.178/0.183/0.191/0.195.
F1@0.5 ≈0.11–0.15 at alarm rate ≈0.10–0.13 (LR F1 ≈0.26–0.29 at
alarm 0.30–0.48); ECE challenger 0.17–0.20 vs LR 0.27–0.37.
Onset (descriptive only, no claim): PR-AUC 0.084 vs LR-onset
context 0.076; prevalence 0.089/0.024/0.032/0.057 by horizon.
Intensity MAE 0.042/0.035/0.027/0.024 by horizon. Validation is
the regime where every prior arm's risk selection transferred
worst (ADR-0052); these numbers rank nothing for promotion.

Uncertainty: interval coverage on val is close to nominal overall
(50%→0.533–0.539, 80%→0.794–0.802, 95%→0.933–0.940 by horizon);
per group B over-covers (80%→0.833), C under-covers (80%→0.738).
Predictive spread does **not** grow with horizon (step-10/step-1
ratio 0.97; per-group spread A 0.247→0.244, B 0.530→0.534,
C 0.303→0.303, D 0.857→0.805): sampled trajectories reach their
stationary spread within one step. Clipping rate 1.6%.
Trajectory-count stability: mean |risk diff vs M=32| is
0.011/0.007/0.004 at M=4/8/16, so M=16/member selected on
validation (frozen inference remains M=32/member per ADR-0077
unless amended; the selection is recorded in the manifest).
Abstention width threshold 0.701 retains 90.0% of val
window-horizons; retained sustained PR-AUC 0.168 vs 0.160 overall.
Latency: single-window ensemble rollout (5×32 trajectories)
median 0.218 s, p95 0.256 s CPU — inside the 1 s budget, and small
next to the 185 s live emit lag.

Group D degeneracy: `coverage_ratio` is saturated at the 2.0 clip
on ~99% of dev states (full-coverage host features), so its
distribution is near-deterministic at the boundary; PIT histogram
is degenerate (99% top bin) and its NLL/coverage are not
interpretable as dynamics. It is reported separately exactly so it
cannot manufacture a dynamics win (design Section 3).

## Not verified / not claimed

- No sealed evaluation, no gate verdict, no promotion, no registry
  entry (registry-gate extension for host contract + schema hash +
  dynamics evidence remains required before registration, ADR-0076).
- No exposed-test numbers for this challenger (never loaded).
- No onset/early-warning or MITRE-stage claim; onset readout is a
  separate objective reported descriptively.
- No calibration claim: coverage/PIT are dev diagnostics; no
  recalibration layer was fitted.
- No live/serving path for the challenger; sensor-death detection
  and mixed-mask serving remain open before any live claim
  (audit Sections 6–7). Offline CLI challenger path not built.
- Cross-network generalisation unmeasured; that is what the sealed
  stage is for. On current dev evidence the challenger would not
  clear the ADR-0077 dynamics gate against ridge AR or the risk
  gate against matched LR if val resembled sealed — recorded
  plainly so the sealed stage is a test, not a formality.
