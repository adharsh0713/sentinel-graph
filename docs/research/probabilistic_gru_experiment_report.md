# Probabilistic GRU challenger — experiment report (Stage 7, 2026-12-26)

Model: `probgru-ens5-v1` (registry identity
`probabilistic_gru_transition`, candidate/research only).
Protocol: ADR-0076 (decision) + ADR-0077 (frozen protocol amendment,
written before any challenger training and before any sealed access) +
`docs/research/probabilistic_gru_design.md`.
Champion `sentinelnet-ens5-v1` is untouched, still serving, and is not
promoted over, replaced, or modified by anything in this report.
Promotion assessment: `docs/research/challenger_promotion_assessment.md`
(verdict **INCONCLUSIVE**; no promotion).

Every number below is traced to a report artifact:
`docs/research/scoped_gap_audit.md` (Stage 0),
`docs/research/probabilistic_gru_dev_report.md` (Stages 1–3) with
`reports/probabilistic_gru_dev.json`,
`docs/research/probabilistic_gru_dev_evaluation.md` (Stage 4) with
`reports/probabilistic_gru_dev_evaluation.json`,
`docs/research/probabilistic_gru_stages_4_6_report.md` (Stages 4–6), and
`docs/research/live_pipeline_stage5.md` (Stage 5). No experiment was
rerun for this report.

## Partition labels (read this before any number)

- **Train (in-sample)**: 14/15/16/20/21 Feb 2018, 4,942 windows. Fit
  everything: gradients, transform/standardisation statistics,
  pos-weights, transition τ, baselines, matched LR.
- **Validation**: 22/23 Feb 2018, 2,171 windows. Selected the Stage A
  checkpoint per seed (free-running dynamics NLL only) and two
  uncertainty settings (trajectories/member stability, abstention width
  threshold). Regime-inverted quiet web-attack days (prevalence 0.150);
  every prior arm's risk selection transferred worst from this regime
  (ADR-0052, audit Section 5).
- **Dev (pooled)**: train + validation, 7,113 windows. Pooled dev is
  dominated by in-sample train days for every arm. A pooled-dev number
  is never holdout evidence and never a gate result.
- **Exposed / exploratory**: test days 28 Feb / 1 Mar / 2 Mar 2018,
  evaluated by ~69 prior configurations (ADR-0055) and spent in the
  locked final run (ADR-0074/0075). The challenger training and Stage 4
  evaluation scripts hard-refuse these days; they were never loaded for
  this challenger, so there are no challenger numbers on exposed days.
  Historical exposed numbers (champion, matched LR) appear below only
  as labelled context.
- **Sealed**: does not exist. No partition of not-yet-accessed data has
  been designated under the ADR-0077 addendum procedure (≥5
  chronological days, hashes recorded before first load). There is no
  untouched in-domain data left (audit Sections 5, 10). Every ADR-0077
  gate is defined on sealed data, so no gate has been evaluated on its
  gate surface.

## Hypothesis

From the Stage 0 audit: latent RSSMs v1–v6 proved free-running
transition dynamics only on a compact 23-dim subset, only where state
changes, at a quantified quiet-step cost, and paid for protected
dynamics with risk quality every time (v4 F1 0.566, v5 0.482, vs v2
joint-training 0.732; v6 detached 0.708 at 59.5% alarm rate, far below
its bar). No prior model (a) modelled the transition distribution in
observation space, (b) rolled out sampled trajectories with propagated
uncertainty (all RSSM evaluation rolled prior means), or (c) trained
its risk readout on generated states.

Hypothesis under test: an observation-space probabilistic transition
model `P(S_{t+1} | S_{t-L+1:t})`, trained with one-step NLL plus a
sampled free-running rollout NLL, with a risk readout trained on
generated states under stop-gradient into dynamics, can (i) beat the
strongest simple dynamics baseline on transition states and (ii) beat
the matched 490-feature logistic regression on sustained-risk ranking,
by the margins frozen in ADR-0077 (dynamics ≥5% relative transition-MAE
improvement with CI excluding 0; risk ≥ +0.02 mean PR-AUC), measured
once on sealed data. The challenger was not in the original
preregistration (ADR-0064–0075); it entered as the dated amendment
ADR-0077, and the ADR-0055 multiple-testing disclosure carries forward
(configuration ~70 on exposed data; no exposed-day number is holdout
evidence for it).

## State representation

- 30 s states, history L = 10 (5 minutes), horizons steps 1/2/4/10
  (30/60/120/300 s) — the champion contract, unchanged.
- Per state: 24 aggregate + 24 host features generated (48), plus the
  coverage mask `m ∈ {0,1}` conditioned on, never generated. Packet
  block excluded (ADR-0042 settled negative). Labels never inputs.
- Tue-20/Wed-21 host block train-mean imputed with mask 0, as all prior
  arms. Mixed-mask histories are consumed per-state (fixing the
  all-or-nothing serving degradation, audit Section 7.4); mask-0
  histories produce labelled degraded output.
- Feature groups as implemented (design lists, not design counts: the
  design text says A=15/B=17 but its own lists contain 16/18 names and
  only 16+18+13+1 sums to 48; the lists were implemented as written and
  the discrepancy recorded in the Stages 1–3 report):
  - A (16): non-negative heavy-tailed volume/rate/duration —
    zero-inflated Student-t on log1p (ν per feature, clamped [2.5, 30]).
  - B (18): bounded fractions in [0,1] — zero-and-one-inflated Beta
    (softmax over {0, interior, 1}; interior Beta by mean/concentration).
  - C (13): stored log-counts — zero-inflated Student-t, no extra log.
  - D (1): `coverage_ratio` in [0,2] — scaled zero-inflated Beta,
    group weight 0.25, reported separately so a dynamics win cannot be
    manufactured from coverage prediction.
- Conditional independence across features given the recurrent state is
  a stated limitation: cross-feature constraints are encouraged only
  through `h`, not enforced. Generated states are projected to valid
  ranges on feedback; clipping rate is a reported diagnostic
  (1.6% on validation, 1.47% pooled dev).

## Architecture

- Input per state `u_t = [phi(x_t); m_t; phi(x_t) − phi(x_{t−1})]` in
  R^97, `phi` the fixed per-group transform, standardised with
  train-split statistics; Δ term zero at the first history step.
- Linear 97→128 (ReLU, dropout 0.1) → 1-layer GRU, hidden 192 (one GRU,
  not dual-stream: a transition model must represent aggregate↔host
  coupling in one state; width matches RSSM v2–v6) → distribution head
  MLP 192→256→256 (ReLU, dropout 0.1) → per-feature distribution
  parameters.
- 5-seed ensemble (42/1/7/123/2024), as every prior arm. Checkpoint
  `models/probabilistic_gru/` carries schema version 1,
  `schema_sha256` `a9b329ba…`, config hash `e9dbcd33…`, transform
  statistics, per-member hashes; load refuses schema/member hash
  mismatch (`weights_only=True`).

## Training objective

Sequences of 20 states (10 history + 10 future), within-day, stride 1,
train days only for gradient updates.

- Stage A (dynamics): `L_dyn = L_1step + 1.0 · L_roll`. `L_1step` is
  teacher-forced proper hurdle NLL in raw space (endpoint masses,
  transform/standardisation Jacobians), group-weighted 1/1/1/0.25.
  `L_roll` is the NLL of the true future states under predictive
  distributions produced from sampled free-running generated histories
  (stop-gradient on sampled states — the scheduled-sampling estimator,
  no score-function gradient). Scheduled sampling inside the
  teacher-forced term anneals p 0→0.5 over epochs 0–30 and holds,
  exactly the ADR-0077 frozen schedule (configurable in code; the
  shipped ensemble uses the frozen schedule, not a validation-reselected
  one). AdamW lr 1e-3, weight decay 1e-4, batch 256, grad-clip 1.0,
  cosine decay, max 60 epochs; checkpoint = minimum validation
  free-running NLL (dynamics-only selection, the v4 lesson).
- Stage B (risk readout): dynamics frozen, stop-gradient verified by
  test (Stage B loss ⇒ zero gradient in all dynamics parameters).
  Trained per member on generated trajectories over train histories:
  158,144 generated-state samples (8 trajectories × 4,942 train windows
  × 4 horizons). Separate sustained / onset / intensity heads;
  class-weighted BCE (train pos-weights 4.79 sustained / 92.25 onset)
  + 2·L1 intensity. Fixed 20 epochs, final-epoch weights, no validation
  selection (ADR-0052/0056).
- No threshold selection anywhere; F1 reported at fixed 0.5 only.
- Run record (Stages 1–3 report): Stage A 60 epochs/seed (~890 s/seed),
  Stage B 20 epochs (~57 s/seed), total 4,975 s, Python 3.12.3 /
  torch 2.15.0+cpu. Best Stage A epochs 37/23/50/17/24; best validation
  free-running NLL 1.898/1.903/1.908/1.921/1.893 by seed. One-step
  validation NLL 1.869–1.902 (per group A ≈10.59 — raw-space Jacobian
  of log1p on large volumes; B ≈−1.52; C ≈−0.52; D ≈−9.75, degenerate,
  see failure analysis); free-running step-1→10 NLL ≈1.87→1.93, i.e.
  sampled rollout degrades likelihood only mildly on validation.

## Rollout

- Free-running sampled trajectories: generated states fed back as
  history (feedback proven by test: intercepted GRU inputs at step k+1
  equal the generated state of step k; the interface accepts no true
  future state). Deterministic (componentwise median/mean) and
  stochastic (seeded MC) modes; deterministic given
  history+masks+seed+checkpoint on CPU, bit-for-bit (tested).
- Inference per ADR-0077: M=32 trajectories/member × 5 members = 160
  trajectories; ensemble risk = mean over members and trajectories.
  Validation stability analysis found mean |risk diff vs M=32| of
  0.011/0.007/0.004 at M=4/8/16 and selected M=16/member on validation,
  recorded in the manifest; frozen inference remains M=32/member unless
  amended, and Stage 4 evaluation used M=32.
- Future-mask scenarios honoured (host stream death ⇒ train-mean
  imputation from the death step, trajectory labelled degraded).
- Latency: single-window ensemble rollout (5×32) median 0.218 s / p95
  0.256 s CPU (Stages 1–3); Stage 4 frozen evaluation p50 0.224 s /
  p95 0.283 s / p99 0.305 s (n=30). Inside the 1 s ADR-0077 budget and
  small next to the 185 s live emit lag (audit Section 6). Stage 5 live
  path measured on synthetic traffic: final-state window-close→forecast
  p50/p95/p99 0.239/0.285/0.302 s with remaining lead −166 s at the
  30 s horizon under the 185 s emit lag; provisional partial-bin path
  0.215/0.267/0.274 s, remaining lead +45 s at 30 s, labelled
  provisional. Short-horizon wall-clock lead on the final-state path is
  already past at issuance — a property of the ingestion lag, stated
  not hidden, and independent of model quality.

## Risk readout

`r_k = MLP_read([h_{t+k}, phi(x_hat_{t+k}), phi(x_hat_{t+k}) −
phi(x_t), spread_k, emb(k)])`, MLP (192+48+48+4+8)→128→64, dropout 0.1,
shared across horizons via learned horizon embedding. The readout
judges the simulated network state, not a latent summary and not the
observed history (the last observed state enters only through the delta
term) — removing the train/serve mismatch of readout-on-observed-states.
Outputs per horizon: sustained-risk mean/median/quantiles over
trajectories, a separate onset head, intensity mean, per-group spread,
abstention flag (validation-selected width threshold 0.701 = val q90 of
risk q90−q10 width; retains 90.0% of validation window-horizons,
retained sustained PR-AUC 0.168 vs 0.160 overall on validation),
degraded flag + reason, clipping rate.
Explainability (Stage 6) is gradient×input trajectory attribution
through the deterministic free-running rollout with a perturbation
check (mask top-k vs bottom-k/random-k). It is not SHAP and no SHAP
claim is made anywhere for this challenger.

## Baselines

Frozen in ADR-0077 before training; strongest simple baseline named on
dev before any sealed access, never chosen on sealed.

- Dynamics simple set (ADR-0054 controls, compact-23 state for
  continuity with v4–v6, full-48 reported alongside): persistence,
  damped persistence (k per step chosen on train: 0.0/0.1/0.1/0.2 at
  steps 1/2/4/10 in the Stage 4 artifact), train-mean, time-of-day
  (30-min bins, dev-fit), ridge AR (alpha=1.0 fixed, dev-fit).
  Strongest simple baseline on dev: **ridge AR**.
- Risk comparator (matched LR): logistic regression on flattened
  10×49=490 features, StandardScaler train-only, C=1.0,
  `class_weight=balanced`, lbfgs, max_iter=1000, one model per horizon
  — the ADR-0054/0055 recipe. The aggregate-only F1 0.012 arm
  (ADR-0022) is a representation + threshold-transfer artefact and is
  not a comparator for anything (audit Section 4). Historical context
  only: matched LR mean PR-AUC 0.811 on exposed test days (ADR-0055);
  champion exposed-test mean F1 0.707 / ROC 0.832 / PR 0.833 /
  ECE 0.143 / onsets 0/5 (ADR-0075). The champion is descriptive
  context, not a gate (ADR-0077).

## Evaluation protocol

As frozen in ADR-0077: primary dynamics metric = transition-subset
(mean |actual compact change from last observed| > τ_step, τ = train
q75 per step: 0.285/0.313/0.331/0.382 at steps 1/2/4/10) compact-23
standardised MAE, mean over steps 1/2/4, predictive-mean rollout vs
strongest simple baseline, relative improvement
`(baseline − challenger) / baseline`. Primary risk metric = mean PR-AUC
over 30/60/120/300 s, challenger mean risk vs matched LR. Day-clustered
bootstrap 95% CIs (days resampled with replacement, 10,000 draws,
seed 42, percentile interval). Onsets descriptive only, never gated,
never claimed. Stage 4 ran this protocol on pooled dev (exploratory,
labelled as such in every artifact) because no sealed partition
exists; it selected and tuned nothing. Rollout tests (design Section 8)
are synthetic-data tests that never load evaluation data.

## Actual numbers

### Dynamics — pooled dev (train in-sample + validation), Stage 4 artifact

Transition-subset compact-23 normalised MAE:

| predictor | step 1 | step 2 | step 4 | step 10 | mean 1/2/4 |
|---|---|---|---|---|---|
| probabilistic GRU | 0.415 | 0.424 | 0.434 | 0.443 | 0.425 |
| persistence | 0.425 | 0.467 | 0.512 | 0.576 | 0.468 |
| damped persistence | 0.425 | 0.460 | 0.503 | 0.554 | 0.463 |
| train-mean | 0.625 | 0.629 | 0.640 | 0.640 | 0.631 |
| time-of-day | 0.596 | 0.602 | 0.610 | 0.607 | 0.603 |
| ridge AR (strongest) | 0.383 | 0.418 | 0.454 | 0.496 | 0.418 |

Relative improvement vs ridge AR: **−1.5%**, day-clustered 95% CI
[−5.9%, +3.8%] (10,000 draws, 7 dev days). The challenger beats
persistence, damped persistence, train-mean and time-of-day on the
transition subset and loses to ridge AR. Per-day (transition MAE mean
steps 1/2/4, challenger vs ridge AR): it wins on 4 of 5 train days
(15 Feb 0.362 vs 0.369; 16 Feb 0.534 vs 0.558; 20 Feb 0.410 vs 0.493;
21 Feb 0.366 vs 0.401), loses on 14 Feb (0.375 vs 0.362) and loses on
both validation days (22 Feb 0.428 vs 0.392; 23 Feb 0.439 vs 0.413).
The advantage is in-sample; out-of-sample within dev it reverses.

Quiet-step cost (pooled dev, compact-23 quiet MAE): challenger
0.261/0.256/0.256/0.253 at steps 1/2/4/10 vs persistence
0.154/0.170/0.170/0.207. Overall compact-23 MAE: challenger
0.309/0.309/0.308/0.309 vs persistence 0.239/0.264/0.270/0.316 — worse
overall at steps 1–4, marginally better at step 10. Full-48 overall MAE
0.275/0.275/0.274/0.274. This is the same failure shape as RSSM v4–v6:
transition gains bought with quiet-step noise, here without even the
transition win against the strongest baseline.

### Dynamics — validation only (Stages 1–3 report, 2,171 windows)

Transition MAE mean steps 1/2/4: challenger 0.434 vs persistence
0.450, damped 0.440, train-mean 0.565, time-of-day 0.563, ridge AR
0.405 — **−7.3% relative vs ridge AR** on validation (−2.0% on the
dev aggregate as computed in that report; Stage 4 pooled-dev figure
−1.5% above supersedes it as the frozen-evaluation number). Per step
(validation transition): step 1 0.425 vs persistence 0.407 / ridge
0.367; step 2 0.433 vs 0.447 / 0.402; step 4 0.445 vs 0.495 / 0.444;
step 10 0.433 vs 0.541 / 0.463. Overall validation MAE 0.38–0.39 vs
persistence 0.30–0.38; full-48 overall 0.339–0.346 vs persistence
0.280–0.351.

### Risk — pooled dev (in-sample dominated), Stage 4 artifact

Sustained attack presence at t+k; prevalence ≈0.165 per horizon.

| horizon | challenger PR-AUC | LR PR-AUC | challenger ROC | LR ROC | challenger F1@0.5 | LR F1@0.5 |
|---|---|---|---|---|---|---|
| 30 s | 0.839 | 0.808 | 0.915 | 0.935 | 0.752 | 0.716 |
| 60 s | 0.834 | 0.796 | 0.911 | 0.931 | 0.760 | 0.722 |
| 120 s | 0.827 | 0.754 | 0.907 | 0.924 | 0.753 | 0.686 |
| 300 s | 0.799 | 0.627 | 0.895 | 0.903 | 0.719 | 0.613 |

Mean PR-AUC diff **+0.078**, day-clustered 95% CI [+0.006, +0.148].
This pooled figure is not evidence the risk gate would pass on sealed
data: per-day PR-AUC at step 1 is 0.98–1.00 for both arms on train days
(in-sample) and 0.14–0.19 on validation days. The pooled diff is
carried by in-sample fit, where the challenger's extra capacity helps
most and means least.

### Risk — validation only (Stages 1–3 report)

Sustained mean PR-AUC: challenger **0.160** (ROC 0.552) vs matched LR
**0.187** (ROC 0.599), diff **−0.027**; challenger trails at every
horizon (0.162/0.161/0.160/0.158 vs 0.178/0.183/0.191/0.195).
F1@0.5 ≈0.11–0.15 at alarm rate ≈0.10–0.13 (LR F1 ≈0.26–0.29 at alarm
0.30–0.48); ECE challenger 0.17–0.20 vs LR 0.27–0.37. Intensity MAE
0.042/0.035/0.027/0.024 by horizon. Validation is regime-inverted and
ranks nothing for promotion by itself — but it is the only
out-of-sample risk surface inside dev, and on it the challenger trails
the matched comparator. Pooled-dev no-regression values (Stage 4):
mean F1@0.5 0.746 vs LR 0.684, max ECE 0.078, mean alarm rate 0.163 vs
LR 0.239, no NaN/inf, degraded histories labelled (2,124 degraded
windows), p95 rollout 0.283 s.

### Onsets (descriptive only)

Pooled dev: 213 onset events, 40 caught before onset at any horizon,
173 missed; per-horizon event recall 0.08/0.05/0.05/0.16 at
30/60/120/300 s lead with onset false alarms 0.92/1.45/2.64/21.5 per
benign hour (sustained false alarms reported separately, never merged).
The 300 s recall is bought with alarm volume — the ADR-0055
chance-level pattern. Validation onset-head PR-AUC 0.084 vs LR-onset
context 0.076 (prevalence 0.089/0.024/0.032/0.057 by horizon).
**No early-warning claim is made**: onset evidence programme-wide is
settled negative/chance-consistent (ADR-0055/0065, audit Section 8),
and nothing here reopens it. No MITRE stage-accuracy claim is made;
stage remains candidate + abstention (ADR-0014/0067).

## Uncertainty

- Interval coverage, validation: close to nominal overall (50%→
  0.533–0.539, 80%→0.794–0.802, 95%→0.933–0.940 by horizon); per group
  B over-covers (80%→0.833), C under-covers (80%→0.738). Pooled dev
  (Stage 4, in-sample dominated): 50%→0.652/0.652/0.651/0.648,
  80%→0.850/0.848/0.846/0.840, 95%→0.940/0.938/0.937/0.932 at steps
  1/2/4/10 — over-covering at 50%, consistent with in-sample fit.
  Coverage/PIT are dev diagnostics; no recalibration layer was fitted
  and no calibration claim is made (ADR-0028/0073).
- Predictive spread does not grow with horizon on validation
  (step-10/step-1 ratio 0.97; per-group spread A 0.247→0.244,
  B 0.530→0.534, C 0.303→0.303, D 0.857→0.805): sampled trajectories
  reach stationary spread within one step, so trajectory spread carries
  little horizon information for the readout to discount by.
- Ensemble spread (across seeds) and trajectory spread (within seed)
  are reported separately in the artifacts; conflating them would
  misstate uncertainty by regime.
- Artifact defect, disclosed not silently corrected: the Stage 4 JSON
  `weighted_group_mean` NLL (0.322/0.324/0.326/0.334 by step) and
  `transition_weighted` double-divide (mean over the four groups, then
  divided by total group weight 3.25). Recomputed from the artifact's
  own per-group values with the design weights 1/1/1/0.25, pooled-dev
  free-running weighted NLL is 1.288/1.295/1.305/1.335 at steps
  1/2/4/10 (per group at step 1: A 9.009, B −1.560, C −1.327,
  D −7.747). The per-group values are the primary record; the frozen
  artifact is left as written and this note is the correction trail.
- Day-clustered CIs rest on 7 dev days (2 validation); they mostly
  restate per-day spread and understate regime variance. The dynamics
  CI [−5.9%, +3.8%] includes 0 and excludes the +5% gate value on dev;
  the risk CI [+0.006, +0.148] is an in-sample-dominated interval and
  is not a sealed-evidence interval.

## Failure analysis

1. **Dynamics lose to the strongest simple baseline.** Ridge AR — a
   linear autoregression on the compact state — beats the probabilistic
   GRU on transition MAE pooled dev (−1.5%) and more clearly on
   validation (−7.3%). The challenger beats persistence-class baselines
   on transitions, replicating the v4–v6 pattern, but ADR-0077
   deliberately set the bar at the strongest baseline, and that bar is
   not met on any dev surface. Per-day split shows the mechanism:
   in-sample wins on train days, losses on both validation days —
   capacity memorising train-regime transitions rather than learning
   transferable dynamics, on 4,942 training windows.
2. **Quiet-step noise tax persists.** Overall MAE is worse than
   persistence at steps 1–4 pooled dev; sampled trajectories inject
   variance into quiet states that copying avoids. Observation-space
   distributions did not remove the v4–v6 trade-off.
3. **Risk readout does not transfer across the dev regime boundary.**
   Pooled-dev PR-AUC advantage (+0.078) is in-sample; validation trails
   LR at every horizon (−0.027 mean). Generated-state training removed
   the train/serve mismatch it targeted, but the readout still inherits
   dynamics that are wrong out-of-regime, and validation's quiet
   web-attack regime is exactly where generated states are least
   faithful. One Stage 6 inspection sample makes the failure concrete
   (single sample, not a metric): on the aggregate-only degraded attack
   sample, challenger risk 0.008–0.015 across horizons vs champion
   0.82–0.84; perturbation check passed (top-5 delta 0.0125 vs
   bottom-5 ~0), so the attribution is faithful to a model that is
   simply not alarmed.
4. **Uncertainty is stationary, not accumulating.** Spread ratio
   step-10/step-1 = 0.97 on validation. Either the learned transition
   is near-memoryless at 30 s resolution beyond one step, or scheduled
   sampling to p=0.5 taught the encoder to discount its own generated
   inputs; the artifacts do not distinguish these, and no ablation was
   run under the frozen protocol. Either way, multi-step sampled
   rollout adds little information over one step on this schema.
5. **Group D is degenerate.** `coverage_ratio` is saturated at the 2.0
   clip on ~99% of dev states (full-coverage host features); its
   distribution is near-deterministic at the boundary, PIT is
   degenerate (99% top bin), and its NLL/coverage are not interpretable
   as dynamics. Reported separately exactly so it cannot manufacture a
   win; it does not.
6. **Onsets remain chance-pattern.** Recall at longer leads is bought
   with false-alarm volume (21.5/benign-hour at 300 s pooled dev),
   consistent with ADR-0055. Sustained-risk forecasting is the claim
   ceiling, as before.
7. **What did work, bounded:** the full mechanism runs end to end —
   proper per-group hurdle NLL, sampled free-running rollout with
   feedback/no-future proofs, stop-gradient readout on generated
   states, mixed-mask degraded labelling, seed determinism, hash-refusal
   loading, registry candidate identity with extended gate that refuses
   promotion, CLI explicit selection with champion default unchanged,
   live provisional/revision/sensor-health path with measured latency.
   Validation interval coverage is near nominal. None of that is a
   promotion argument; it is the engineering substrate a successor
   would reuse.

Not verified: sealed performance (no data), cross-network
generalisation, calibration beyond dev diagnostics, shadow period,
challenger rollback (never promoted), HTTP API challenger route (CLI +
registry adapter only), real capture hardware/Zeek/exporter behaviour
(Stage 5 is synthetic-traffic tested).

## Promotion recommendation

**Do not promote. Verdict INCONCLUSIVE** (full gate-by-gate assessment
in `docs/research/challenger_promotion_assessment.md`, recorded in
ADR-0078). The ADR-0077 gates are defined on sealed data that does not
exist, so they cannot pass; dev evidence against the two primary gates
is adverse (dynamics −1.5% pooled / −7.3% validation vs the ≥+5% bar;
risk validation −0.027 vs the +0.02 bar, pooled +0.078 in-sample
dominated), so there is no basis to expect a pass from this checkpoint
and no basis to lower the gates. The challenger remains
candidate/research only, explicit-selection only, never default;
champion `sentinelnet-ens5-v1` keeps serving. Even a future sealed
PASS would be a recommendation only — promotion additionally requires
the extended registry gate, a completed shadow period, tested
rollback, and an explicit owner decision (ADR-0077 gate 6). No new
work is started by this report; what resolution would require is
stated in the promotion assessment.
