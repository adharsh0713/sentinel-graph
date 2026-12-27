# Dynamics–risk gap analysis: why better state forecasting did not buy better future-malicious-activity prediction

Postmortem investigation 3/4. Read-only diagnostic over existing reports, ADRs,
code, JSON artifacts, and saved checkpoints. No training, downloads,
reprocessing, model/config/protocol/registry/tag/ADR changes, or deletion were
performed for this document. The only new diagnostics are arithmetic over
`reports/*.json` and weight-norm summaries of existing residual checkpoints
(`data/residual_stage45_cache/`, `data/fresh_cidds001_cache/`; both are
pre-existing untracked caches, read with `weights_only=True`).

Confidence vocabulary, used throughout:

- **CONFIRMED** — directly measured in an artifact, read from code, or a
  mathematical identity.
- **STRONGLY SUPPORTED** — multiple independent artifacts point the same way;
  no direct isolating ablation.
- **PLAUSIBLE** — consistent with the evidence, but a rival explanation fits
  about as well.
- **UNKNOWN** — the existing artifacts cannot decide it; stated rather than
  guessed.

## Headline diagnosis

**The dynamics objective and the risk objective are measuring different
things, and the part of state space where dynamics improved is largely the
part a matched linear readout already extracts from observed history.**
(CONFIRMED as a description of the results; the causal decomposition below is
graded piece by piece.)

Four facts, each independently documented, jointly explain the gap:

1. **Generated states cannot add information to observed history.**
   A rollout $\hat S_{t+k}=f(H_t,\varepsilon)$ with $\varepsilon$ independent
   of the future label $Y$ satisfies $I(Y;\hat S_{t+k}\mid H_t)=0$
   (data-processing inequality). A hybrid readout can therefore only gain
   through *representation* — a better-conditioned, regularised summary of
   $H_t$ — never through new evidence. A standalone readout is strictly
   worse positioned: it sees $H_t$ only through the bottleneck
   $(\hat S_{t+k},\hat S_{t+k}-S_t)$. (CONFIRMED, mathematical.)
2. **The gated dynamics metric is not an attack metric.** "Transition"
   windows are those whose mean absolute compact-23 state change from the
   last observed state exceeds a train-q75 threshold $\tau$
   (`scripts/residual_transition_stage45.py:dyn_block`). Benign churn,
   diurnal ramps, attack continuation, and attack decay all count; a quiet
   web-attack onset with 1–10 attack flows (intensity 0.001–0.011,
   ADR-0065) mostly does not. Improving transition MAE is therefore
   compatible with zero improvement in ranking $P(\text{attack at }t+k)$.
   (CONFIRMED.)
3. **Sustained risk is mostly persistence of an already-visible attack, and
   onset risk has no demonstrated precursor.** The sustained label is
   "any attack flow in state $t+k$" regardless of the current state
   (`scripts/probabilistic_gru_train.py:windows`,
   `scripts/fresh_confirmation_stage67.py:make_windows`). On the exposed
   test, copying the last window scores h1 F1 0.996 at alarm rate 0.386
   (ADR-0075). The genuinely predictive sub-problem — onset — sits at
   prevalence for every arm on every surface, and the precursor existence
   test was placebo-invalidated (ADR-0065). There is little headroom above
   a good observed-history readout for sustained risk, and no demonstrated
   signal to capture for onset. (CONFIRMED.)
4. **Where dynamics were protected from risk gradients, risk got worse;
   where they were jointly trained, dynamics never formed.** RSSM v2/v3
   (joint) reached test F1 0.732/0.685 with dynamics FAIL; v4/v5 (dynamics
   first, frozen) passed dynamics and fell to F1 0.566/0.482; v6 (detached)
   kept dynamics and champion-level F1 0.708 only by letting a supervised
   observed-history encoder dominate (zeroing it: LOFO F1 0.000; zeroing
   dynamics features: −0.034 mean F1; ADR-0057). The residual model repeats
   the pattern in observation space: dynamics PASS on two surfaces, risk
   tie-or-loss against matched LR on both. (CONFIRMED as outcomes;
   STRONGLY SUPPORTED as a general tension in this architecture/dataset,
   which is how ADR-0047/0049 themselves phrase it.)

The residual result is therefore not a paradox and not evidence the dynamics
gain is fake. It is evidence that **transition-MAE improvement, at the
magnitude achieved (≈8–10% relative on compact-23 transitions), is not a
sufficient statistic for incremental risk ranking** once a regularised
490-feature observed-history baseline is present. (STRONGLY SUPPORTED.)

## Verified ledger (context numbers checked against artifacts)

| Claim in brief | Verdict | Source |
|---|---|---|
| SentinelNet F1 0.707, ROC 0.832, onsets 0/5 | Exact: F1 0.7068, ROC 0.832, PR 0.833, ECE 0.143, onset AUC h1 0.382, risk flat 0.076→0.078 across onset | ADR-0031, ADR-0075, `reports/final_test_run.json` |
| RSSM v4–v6 transition gains, quiet penalty, dynamics protection hurt risk | Exact: v4 transition MAE beats persistence 14–16%, damped 12–14%, overall MAE still fails; F1 0.566. v5 dynamics retained, F1 0.482, 171 episodes. v6 dynamics PASS vs all controls, quiet +21…+37% vs persistence, F1 0.708 at 59.5% alarm | ADR-0047, ADR-0049, ADR-0057, ADR-0055 |
| probGRU MAE 0.425/0.434 vs ridge 0.418/0.405; risk PR-AUC 0.160 vs LR 0.187 | Exact, with surfaces distinguished: 0.425 vs 0.418 is pooled dev (train in-sample, −1.5%, CI [−5.9%,+3.8%]); 0.434 vs 0.405 is validation-only (−7.3%). Risk 0.160 vs 0.187 is validation-only; pooled dev reverses (+0.078) on in-sample fit | `docs/research/probabilistic_gru_experiment_report.md`, ADR-0078 |
| Residual dev +9.3%, fresh CIDDS +8.0% CI [+6.4,+8.8], all 7 days | Exact: dev primary V3 +9.3% vs ridge-direct (V2 +10.0% post-hoc); fresh V2 +8.0% vs binding ridge-*iterated*, +9.4% vs ridge-direct, +32.5% vs persistence; per-day +4.8…+9.7% | ADR-0082, ADR-0084, `reports/residual_stage45.json`, `reports/fresh_confirmation_stage67.json` |
| Fresh quiet MAE 0.4844 vs persistence 0.2737; overall 0.5042 vs 0.3760 | Exact (compact-23, mean steps 1/2/4). Dev quiet tax is far smaller: 0.2566 vs 0.2272, overall 0.3031 vs 0.3231 (candidate *beats* persistence overall on dev) | ADR-0084; residual report Stage 4 table |
| P2 hybrid fresh 0.8429 vs elastic 0.8843; standalone ≈0.8849 tie, seed-unstable | Exact: hybrid −0.0414, day CI [−0.051,+0.023] over 4 attack-bearing days; standalone +0.0005, per-seed 0.650–0.866 (one seed at 0.650, rest 0.836–0.866) | ADR-0084, `docs/research/model_comparison_report.md` |
| Onset ≈ prevalence | Exact on dev and fresh for every arm (e.g. fresh 30 s standalone 0.0137 vs prevalence 0.0129; dev 30 s hybrid 0.101 vs 0.089) | ADR-0082, ADR-0084 |

Two surface warnings that matter for everything below (CONFIRMED):
absolute PR-AUC is not comparable across surfaces (LR490 is 0.187 on CSE dev
validation, 0.828 on fresh CIDDS eval, 0.811 on exposed CSE test — different
prevalence 0.150/0.258/0.386 and different separability); and CSE exposed-test
numbers (SentinelNet, RSSM v1–v6) come from a test set reused by ~69
configurations (ADR-0055), so they are upper-bound same-test comparisons,
while probGRU/residual numbers are dev-validation or fresh-eval. Cross-family
comparisons below are therefore about *mechanism*, not leaderboard order.

## Traffic prediction ≠ attack prediction

### The estimands differ

Dynamics models estimate a central tendency of the next state,
$\hat S_{t+k}\approx \mathrm{median/mean}(S_{t+k}\mid H_t)$, scored by
standardised MAE averaged over 23 (compact) or 48 features and over windows
selected for large realised state change. Risk models estimate
$P(Y_{t+k}=1\mid H_t)$ for a binary label defined by *any* attack flow in one
30 s bin, scored by PR-AUC (ranking) or F1 at a threshold. These differ in
four ways that each break the implication "better dynamics ⇒ better risk":

1. **Averaging vs tail.** MAE averages over features and windows. A model can
   win MAE by predicting volume/rate means slightly better on the ~45% of
   dev validation windows (982/2171 at step 1) or ~17% of fresh eval windows
   (3489/20027 at step 1) that are "transitions", while being unchanged or
   worse on the rare, low-intensity states that decide onset ranking.
   Transition share computed from `reports/residual_stage45.json` /
   `reports/fresh_confirmation_stage67.json` step-1 counts. (CONFIRMED.)
2. **Central tendency vs discriminative boundary.** Smooth-L1/NLL training
   pulls predictions toward the conditional median/mean of a mixture over
   benign continuation, attack continuation, attack onset, and attack
   decay. The risk-relevant quantity is closer to a likelihood ratio between
   attack and benign futures. A better conditional mean can be a *worse*
   discriminant if it averages away the bimodality (e.g. predicting
   half-attack volume in both branches). No artifact measures the
   conditional distribution's attack-mode mass directly except probGRU/V4
   spread, which was stationary (ratio 0.97) or miscovered (under at step 1,
   over by step 4). (STRONGLY SUPPORTED mechanism; magnitude UNKNOWN.)
3. **State change ≠ label change.** The transition subset is defined by
   realised state movement, not by $Y$ flipping. ADR-0045 already recorded
   that the label-change subset failed dynamics even when transition MAE
   nearly tied persistence, and v4/v5 label-change diagnostics still fail
   (ADR-0047/0049). Conversely the residual reports do not publish a
   label-change dynamics slice at all — a genuine evidence gap: we cannot
   say from artifacts whether residual gains concentrate on label-changing
   windows. (CONFIRMED gap; UNKNOWN either way.)
4. **Sustained label rewards copying.** Because $Y_{t+k}$ is usually already
   1 at $t$ when it is 1 at $t+k$ (attack episodes span many 30 s states;
   test prevalence 0.386 with only 5 onsets in 3268 windows,
   `reports/protocol_audit.json`), the Bayes-useful signal is largely
   "attack is present now", which observed history contains directly and a
   generated state can only preserve or degrade. Dynamics improvement helps
   risk only insofar as it better predicts *changes* in attack presence —
   exactly the onset/offset sub-problem with the least data and no
   demonstrated precursor. (CONFIRMED.)

### The information argument, stated precisely

For any readout $g(H_t,\hat S_{t+k})$ with $\hat S$ generated from $H_t$ and
independent noise, $I(Y;H_t,\hat S)=I(Y;H_t)$. So:

- **Hybrid** gains, if any, are pure inductive-bias/optimisation gains: the
  trajectory features make some function of $H_t$ easier for a linear model
  to use. That is a real possible gain — but it must beat what elastic-net
  regularisation on the raw 490 features already extracts, and on fresh data
  it did not (0.8429 vs 0.8843), while on dev it tied LR490 (+0.0002).
- **Standalone** gains must additionally overcome bottleneck loss: history
  compressed to one generated state + delta (+ gate/residual-norm/group
  norms). That it *ties* elastic-A on fresh (0.8849) and approaches LR490 on
  dev (0.1801 vs 0.1871) shows the generated state preserves most
  sustained-risk signal; that it never exceeds the matched baseline by the
  predeclared +0.02 on either surface shows preservation is not the binding
  constraint — extraction from history is. (CONFIRMED outcomes;
  STRONGLY SUPPORTED interpretation.)
- **Latent RSSM readouts** have the same structure with $z$ in place of
  $\hat S$, plus posterior/prior mismatch (below). V6's ablation is the
  cleanest measurement: dynamics features contributed ≈+0.034 LOFO mean F1
  on top of a supervised history encoder, and nothing without it
  (ADR-0057). (CONFIRMED.)

This reframes the programme's repeated negative: it is not that dynamics
models are too weak in absolute terms — the residual model is the first to
beat ridge AR out-of-sample on two surfaces — it is that **the marginal
risk value of a better $\hat S$ is small when the comparator already sees
$H_t$**, and the residual risk head was never given a mechanism (joint
training, discriminative fine-tuning, likelihood-ratio features) that could
convert dynamics into ranking beyond that comparator. Whether such a
mechanism would work is UNKNOWN; every attempt that let risk gradients shape
the dynamics (v1–v3) destroyed the dynamics instead, which is evidence the
conversion is not free at this data scale. (STRONGLY SUPPORTED.)

## Risk readout comparison matrix

Common ground (CONFIRMED, code): 30 s states, history $L=10$, horizons
steps 1/2/4/10 (30/60/120/300 s), label $Y_{t+k}=\mathbf 1[\text{any attack
flow in state }t+k]$ (`attack = intensity > 0`), intensity = attack-flow
fraction. CSE train 4,942 windows / prevalence ≈0.173, validation 2,171 /
0.150 (web regime), exposed test 3,268 / 0.386
(`reports/protocol_audit.json`). Host block on 20/21 Feb train days is
train-mean imputed with mask 0 in every CSE arm. Fresh CIDDS: 20,027 train +
20,027 eval windows, eval prevalence 0.258 pooled but 0 on 3 of 7 days.

### A. Inputs, latent, deltas, loss, labels

| Readout | Sees actual history? | Sees generated? | Latent | Delta features | Training loss (risk part) | Labels |
|---|---|---|---|---|---|---|
| SentinelNet champion (`src/pipeline/sentinelnet.py`, ADR-0026/0031) | Yes: 10×49 (agg24+host24+mask), dual-stream GRUs, attention pooling | No rollout at all | Fused hidden 64 (supervised only) | Yes: Δ channels per stream (removing halves quiet F1 0.203→0.100) | Class-weighted BCE + 2·L1 intensity, per-horizon heads; champion = −onset-weight variant | Sustained + intensity; no onset head |
| RSSM v1 (`world_model.py`, ADR-0039/0040) | Posterior encode of 10×49 | Prior-mean rollout latents; decoder states scored, not read by risk | h128/z32 Gaussian RSSM | No explicit delta; residual decoder absent (direct decode) | Joint: recon MSE 1.0 + KL 0.1 (free-bits 0.1/dim) + BCE + 2·L1 on posterior *and* sampled rollout | Sustained + intensity, all 20 steps + rollout horizons |
| RSSM v2 (`world_model_v2.py`, ADR-0041/0043) | Posterior encode 10×73 (agg+host+packet24+mask) | Prior-mean rollout latents | h192/z64, per-block encoders | Decoder = persistence + learned delta (73-dim) | Joint: Huber recon 2.0 + rollout state Huber 5.0 + KL-balancing 0.1 (floor 0.01/dim) + BCE + 1·L1 | Sustained + intensity |
| RSSM v3 (`world_model_v3.py`, ADR-0044/0045) | Posterior encode 10×49 (packet dropped) | Prior-mean rollout latents; decoder predicts compact-23 deltas only | h192/z64 | Compact-23 delta decoder, near-persistence init | As v2 + transition-weighted (×4) rollout state loss; deterministic mean rollout in loss | Sustained + intensity |
| RSSM v4 (`world_model_v4.py`, ADR-0046/0047) | As v3; decoder also receives prev_compact anchor | Prior-mean rollout latents | h192/z64 | As v3 + anchor-conditioned decoder (mean reversion expressible) | Two-stage: A dynamics-only (recon+live KL+transition rollout), B frozen dynamics, risk head only (BCE+L1) | Sustained + intensity (stage B only) |
| RSSM v5 (`world_model_v5.py`, ADR-0048/0049) | Readout sees last observed 49 + rollout features | [h, z, last49, anchor, predicted compact, delta] per step | Frozen v4 h/z, bit-identical | Explicit predicted delta + anchor in readout | Readout MLP only: BCE + L1, 40 ep, val-PR selection; dynamics frozen | Sustained + intensity |
| RSSM v6 (`world_model_v6.py`, ADR-0056/0057) | E_read supervised GRU on raw 10×49 (dominant) | Detached E_dyn (v4-form) h/z projection + 4-dim divergence summary | E_read 64 + proj(stopgrad h,z) 64 | Divergence vs anchor: mean/max/L2/signed mean \|Δ\| | Separate: dynamics loss ∥ readout BCE + 2·L1; zero cross-gradients by construction | Sustained + intensity |
| probGRU (`probabilistic_gru.py`, ADR-0076–0078) | Dynamics encode 10×49 (+Δ, mask); readout does **not** see raw history | Sampled trajectories: readout per trajectory on [h_{t+k}, φ(x̂), φ(x̂)−φ(x_t), group spread, horizon emb] (300-dim) | GRU h192, no stochastic latent; observation-space hurdle distributions (A/B/C/D groups) | Input Δ channels + readout delta vs last observed | Stage A: 1-step hurdle NLL + sampled rollout NLL (stop-grad samples, scheduled sampling p→0.5). Stage B: frozen dynamics, BCE sustained + BCE onset + 2·L1 intensity on generated states | Sustained + **onset** + intensity, separate heads |
| P2 standalone (residual Stage 5 / fresh) | Only last observed state, via delta | Ensemble/per-seed generated state: [gen48, delta48, resid-norm, gate, 6 group norms] + horizon emb (112-dim) → MLP 128/64 | Residual GRU h96 inside dynamics; readout sees no hidden state | Full delta48 + group delta norms | Dynamics: smooth-L1 rollout loss (steps 1/2/4, w 1/.5/.5, stop-grad feedback). Readout: BCE, 20 ep fixed, per-seed then score-averaged | Sustained only (onset = sustained scores rescored, descriptive) |
| P2 hybrid (residual Stage 5 / fresh) | Yes: flattened 490 (10×49 raw) | + 57 trajectory features [gen48, 6 delta group norms, resid-norm, gate, compact delta norm] from **ensemble-mean** rollout | None (linear) | Group-norm deltas only (no per-feature delta) | Logistic regression C=1.0 lbfgs, class_weight balanced, per horizon; trajectory features are fixed inputs | Sustained only |

### B. Imbalance, horizon alignment, thresholds, calibration, train/serve mismatch

| Readout | Imbalance handling | Horizon alignment | Thresholds | Calibration (as reported) | Train/serve mismatch | Outcome (surface-labelled) |
|---|---|---|---|---|---|---|
| SentinelNet | pos_weight (1−p)/p per horizon (`programme_gru_host_own.py`) | Separate head per horizon, all from same pooled z — no step-wise state | Val FPR≤5%: 0.388/0.403/0.433/0.452 | Test ECE 0.143; under-predicts quiet days | None structural (same observed input); aggregate-only serving = imputed host + degraded flag | Test F1 0.707 / ROC 0.832 / onsets 0/5 |
| RSSM v1 | pos_weight clipped [1,100] from mean prevalence | Risk read at rollout steps 1/2/4/10 — aligned by construction | Val FPR≤5% | Test ECE 0.263 (worst) | Posterior-trained risk, prior-mean served; sampled rollout in training loss vs mean rollout at eval; KL inert under free-bits floor | Test F1 0.685, dynamics FAIL (MAE 0.56 flat vs persistence 0.32–0.40), per-seed F1 0.395–0.742 |
| RSSM v2 | Same pos_weight | Aligned rollout steps | Val FPR≤5% | ECE 0.069 ensemble (per-seed mean 0.132) | As v1, partly fixed: rollout state loss added; checkpoint = best val composite → epochs 1–2 of 60 (risk-dominated selection) | Test F1 0.732, dynamics FAIL (worse than persistence every step/block) |
| RSSM v3 | Same | Aligned | Val FPR≤5% | ECE 0.062; ranking up (ROC 0.905), F1 down (0.685), episodes 80 — operating point, not ranking | Mean-rollout loss matches eval (fixed); selection still epochs 1–3; KL pinned at floor 0.64 nats | Dynamics FAIL even on transitions; damped persistence beats both |
| RSSM v4 | Same (stage B) | Aligned | Val FPR≤5% | ECE 0.165 | Dynamics selection fixed (val transition MAE, epochs 14–37); stage-B head selected on val ROC peaking epoch 0–1 → barely trained readout, seed 7 F1 0.184 | Dynamics PASS transitions; F1 0.566 |
| RSSM v5 | Same | Shared readout MLP, horizon as samples (no horizon embedding — step identity only via features) | Val FPR≤5%; shrinkage α val-chosen (0.9 mostly) | ECE 0.193; ROC/PR up vs v4 (0.873/0.835), F1 down (0.482), episodes 171 | Readout trained on train-regime cues incl. raw last state; val thresholds do not transfer; readout features use *unshrunk* predictions while dynamics claim uses shrunk | Dynamics PASS retained; forecasting recovery FAIL |
| RSSM v6 | pos_weight from fold/full train | Per-step head on detached features | Train-only alarm-rate-30% rule → threshold 0.0265, realised test alarm 59.5% | LOFO calibration non-monotonic (pos rate 0.121 at score<0.1, 0.027 at 0.2–0.3, 0.944 at >0.9): ranking signal, not probability | No val selection anywhere (fixed epochs); threshold from in-sample train scores (bias documented) | Test F1 0.708, onsets 3/5 at 59.5% alarm (chance-consistent), LOFO mean 0.499 / worst-fold 0.152 (best of compared) |
| probGRU | pos-weights 4.79 sustained / 92.25 onset | Shared readout + horizon embedding; risk averaged over 5 members × 32 trajectories | None selected; F1 at fixed 0.5 only | Val ECE 0.17–0.20 (LR 0.27–0.37); interval coverage near-nominal on val, over-covering pooled dev | Generated-state readout removes observed/generated mismatch by design; inherits dynamics error out-of-regime; future mask carried = last observed | Val PR-AUC 0.160 vs LR 0.187; dynamics −7.3% vs ridge on val |
| P2 standalone dev (V3) / fresh (V2) | BCE pos_weight per horizon from train prevalence | Shared MLP + horizon embedding; per-seed readout matched to dynamics seed | None; fixed 0.5 descriptive | Dev Brier 0.149–0.177, ECE 0.132–0.164 (better than LR490) but recall collapses with horizon (0.129→0.031); fresh better Brier/ECE/FA than both baselines at 0.5 | Readout trained on generated states from *train* histories (in-sample dynamics inputs) and applied to val/eval generated states — dynamics generalisation gap enters readout inputs; gate feature constant 1.0 for V2 (fresh), learned ~0.83→0.71 for V3 (dev) | Dev 0.1801 (LR490 0.1871); fresh 0.8849 (elastic 0.8843), per-seed unstable |
| P2 hybrid dev / fresh | class_weight balanced (LR and elastic comparators likewise) | Separate LR per horizon; trajectory features at matching step | None; fixed 0.5 descriptive | Dev Brier 0.249–0.283, ECE 0.246–0.284 (≈LR490); fresh ECE 0.064–0.141, FA 19.7/benign-h | Same generated-input shift as standalone, plus: hybrid LR is C=1.0 unregularised-in-effect on 547 features vs elastic-A comparator with LODO-chosen C (0.01 dev / 0.03 fresh) on 490 — the hybrid was never given the regularisation that made elastic-A strong on fresh | Dev 0.1873 (+0.0002 vs LR490); fresh 0.8429 (−0.0414 vs elastic, +0.0152 vs LR490) |

Reading of the matrix (STRONGLY SUPPORTED): every readout that *only* sees
generated/latent state (v1–v5, probGRU, standalone) either fails dynamics,
fails risk, or ties the observed-history baseline; every readout that also
sees actual history (SentinelNet, v6's E_read, hybrid) gets its risk quality
from the history path, with dynamics features contributing ≈0 to +0.034.
No configuration in the programme demonstrates generated-state risk
*exceeding* a matched observed-history readout by a predeclared margin on an
out-of-sample surface. The two closest approaches — standalone fresh tie
(+0.0005, ensemble-dependent) and hybrid dev tie (+0.0002 vs LR490) — are
ties, and the hybrid's fresh loss is partly a regularisation asymmetry
(C=1.0 on 547 features vs elastic C=0.03 on 490) rather than pure trajectory
harm: hybrid still beats LR490 fresh by +0.0152. Whether an elastic-regularised
hybrid would match elastic-A is UNKNOWN from artifacts (never run; running it
now would be a new experiment, outside this read-only scope).

## Ten dynamics–risk conflict questions, evidence-checked

Each question is treated as a hypothesis to test against artifacts, not
assumed true.

### Q1. Does average reconstruction crowd out discriminative signal?

**Verdict: CONFIRMED for joint RSSM training; STRONGLY SUPPORTED as the
residual model's binding constraint.**

For: v1's latent carried risk (quiet h1 0.620) but decoded states worse than
copying (ADR-0040) — the composite loss bought a risk latent, not state
content. V2/v3 checkpoint selection on the risk-dominated validation
composite picked epochs 1–3 of 60; decoder/state gradients were an order of
magnitude below risk gradients early (ADR-0045). Protecting dynamics (v4
two-stage, v6 detach, probGRU/residual stop-gradient) fixed dynamics and
exposed that the protected representation does not rank risk better than
history. The residual loss is pure smooth-L1 state prediction
(`scripts/residual_transition_stage45.py:train_variant`): no term rewards
preserving attack-vs-benign separability, so features are weighted by
standardised MAE contribution, not by risk relevance. Against / nuance:
compact-23 selection did include an attack-relevance criterion (≥0.15,
ADR-0044), and residual training predicts all 48 features, so risk-relevant
dims are not excluded — they are merely not *privileged*. The failure is
weighting, not omission.

### Q2. Does a normal-traffic model treat attacks as noise to be smoothed away?

**Verdict: NOT SUPPORTED as stated; a weaker version is STRONGLY SUPPORTED.**

No model here is trained on benign-only data: dynamics training windows
include attack states at train prevalence 0.173 (CSE) and fresh train days
with prevalence up to 0.904. There is no normality model and no anomaly
score. The weaker, true version: conditional-median/mean training on a
mixture where attack *transitions* (onsets/offsets) are rare relative to
continuation and benign churn will predict continuation-like states and
shrink onset excursions toward the majority branch. Evidence: onset risk
trajectories are flat before onset and rise only after, for champion
(0.076/0.076/0.078 at −60/−30/0 s, ADR-0075) and RSSMs alike; V4's mixture
mean is explicitly "pulled toward persistence" (residual report); probGRU
spread is stationary, i.e. sampled futures do not branch into attack modes
with growing probability. So attacks are not treated as *noise*; attack
*onsets* are treated as low-probability branches whose mass a central-tendency
rollout does not surface to the readout. (Mechanism STRONGLY SUPPORTED;
direct measurement of branch mass UNKNOWN — no artifact reports
$P(\hat Y=1)$ over sampled trajectories vs realised onset rate.)

### Q3. Are low-magnitude attack indicators overwhelmed by high-volume features?

**Verdict: PLAUSIBLE-to-STRONGLY SUPPORTED, with the direction depending on
surface; not the whole story.**

Standardisation equalises feature scale, so "overwhelmed" must mean
*count and correlation*, not magnitude: volume/rate features (group A, 16
dims, many near-duplicates: packets mean/sum/max, bytes mean/sum/max, rates)
dominate MAE mass, while discriminative host ratios (syn/rst host-max,
rare-port, fan-in/out) are fewer. Checkpoint weight norms (this diagnostic,
existing checkpoints): dev V2 residual-head row norms average A 0.506 /
B 0.446 / C 0.425 / D 0.699, aggregate 0.495 vs host 0.436 — capacity tilts
to aggregate/volume and to degenerate coverage_ratio, whose dev MAE the
residual improves 43–88% vs ridge-direct while remaining worse than
persistence at steps 1–2 (group D step-1: 0.124 vs persistence 0.053). That
is dynamics effort spent repairing an anchor artefact on a saturated feature.
Fresh V2 inverts the tilt (A 0.327 / B 0.578 / C 0.620; host 0.611 vs
aggregate 0.377) because the fresh schema's bounded-ratio group B is where
the ridge anchor does its damage (below). Against: group-wise MAE improves
vs ridge in *every* group on both surfaces, and host MAE improves slightly
more than aggregate fresh (+10.6…+14.2% vs +7.0…+12.5% vs ridge-iterated).
So low-magnitude indicators are not starved of dynamics improvement; they
are starved of *risk-weighted* improvement, which no artifact isolates.
Per-feature risk-relevance-weighted dynamics error is UNKNOWN.

### Q4. Is the dynamics target misaligned with the risk target?

**Verdict: CONFIRMED, in three distinct ways.**

(a) Transition subset ≠ label-change subset (above; label-change dynamics
failed in v3–v5 and is unreported for residual). (b) Sustained label ≠ onset:
dynamics training has no onset weighting at all in residual/probGRU stage A;
SentinelNet's onset weighting was ablated and dropped (0/5 either way,
ADR-0026), suggesting misalignment is not fixable by loss weight alone.
(c) Horizon mismatch in training emphasis: residual rollout loss weights
steps 1/2/4 (1/.5/.5) and never trains step 10, yet risk is scored at 300 s
too; standalone dev recall collapses by horizon (0.129/0.062/0.018/0.031)
while PR-AUC stays flat — ranking survives, operating point does not.
ProbGRU similarly trains rollout NLL to step 10 but with stop-gradient
samples. (d) Point-state label: $Y_{t+k}$ is attack presence in one bin, so
a dynamics model that correctly predicts an attack *episode* spanning the
horizon but mis-times it by one bin is penalised in both metrics for
different reasons. No artifact quantifies (d); PLAUSIBLE contributor only.

### Q5. Does generated-state smoothing destroy the signal?

**Verdict: STRONGLY SUPPORTED as a real effect; CONFIRMED that it is not
sufficient to explain the gap (smoothing also helps).**

Smoothing stack: prior-mean rollout (RSSM eval), deterministic predictive
mean (residual), ensemble-mean trajectory (hybrid features; standalone
score-averaging), delta shrinkage α=0.9 (v5), mixture-mean pull to
persistence (V4, dynamics +6.2% vs V2 +10.0%), risk averaging over 160
probGRU trajectories. Each step trades variance for bias toward continuation.
But the counter-evidence is strong: standalone fresh — the most smoothed
readout that still ties elastic-A — has *better* Brier/ECE/false-alarms at
0.5 than both baselines, and ensemble-mean dynamics MAE beats every per-seed
MAE (dev V2 ensemble 0.3642 vs per-seed 0.3676–0.3708; fresh 0.6055 vs
0.616–0.619). Smoothing is why the tie is achievable. What smoothing plausibly
destroys is specifically *onset* signal: a 1–10-flow trickle averaged over
seeds/trajectories/ensemble members falls below any readout's sensitivity,
consistent with onset ≈ prevalence everywhere. No artifact ablates smoothing
level against onset PR-AUC, so that specific claim is PLAUSIBLE, not measured.

### Q6. Does stochastic variance hurt?

**Verdict: CONFIRMED for probGRU/V4-style sampling; NOT APPLICABLE to the
deterministic residual hybrid/standalone gap.**

ProbGRU quiet MAE 0.261 vs persistence 0.154 at step 1 (pooled dev) is a
sampled-variance tax copying avoids; spread ratio step10/step1 = 0.97 means
the variance is stationary noise, not accumulating uncertainty the readout
could discount by. V4 probabilistic residual: worse predictive-mean MAE
(+6.2% vs +10.0%), coverage under at step 1 (80%→0.740) and over by step 10
(80%→0.922) — variance misallocated across horizons. RSSM v1/v2 trained
rollout risk on sampled latents but evaluated prior means, a train/eval
mismatch ADR-0044 explicitly diagnosed and v3 fixed. But P2's deterministic
V2/V3 rollouts contain no sampling variance at all, and still tie/lose on
risk — so stochastic variance explains probGRU's *additional* deficit
(0.160 vs standalone-residual 0.180 on the same validation), not the core gap.

### Q7. Is information lost by reading risk off predicted rather than observed states?

**Verdict: CONFIRMED structurally (data-processing); magnitude measured by
the standalone-vs-hybrid-vs-baseline triangle.**

Standalone (predicted only) ≤ hybrid (observed + predicted) ≈ LR490
(observed only) on dev (0.1801 / 0.1873 / 0.1871); fresh standalone 0.8849 >
hybrid 0.8429 > LR490 0.8277 but = elastic-A 0.8843 (observed only,
regularised). The fresh ordering shows predicted-state features *can* beat
unregularised observed-history LR — the bottleneck acts as a regulariser —
but cannot beat regularised observed-history LR. V6 ablation says the same
in latent space (+0.034 for dynamics features atop history encoder; 0.000
without it). Information loss is real but small for sustained risk because
sustained signal is low-dimensional (attack present/absent, volume regime);
it is plausibly large for onset, where the signal, if any, is in fine
history detail the bottleneck discards. Onset-specific bottleneck loss is
PLAUSIBLE (onset is at prevalence for observed-history readouts too, so the
bottleneck cannot be blamed for a signal history readouts also miss).

### Q8. Does global aggregation destroy few-host attack signal?

**Verdict: STRONGLY SUPPORTED for aggregate24; PARTIALLY MITIGATED, not
solved, by host24; UNKNOWN for per-host identity.**

Aggregate features are network-wide means/sums/maxes over all flows in 30 s;
the host-feature design doc states the failure directly: "aggregate volume
drowns 2-3 attack flows" (`src/pipeline/host_packet_features.py`). Host24
counters with extremal statistics (fan-in/out max, max host packet share,
syn/rst ratio host-max with shrinkage denominator, rare-port hosts) — these
preserve *that* some host behaved extremely, but not *which* host, whether
it is the same host across states, its port sequence, or direction split.
Identity persistence across the 10-state history is exactly what a
few-host precursor would need, and no representation in the programme
retains it (GNN subset gate failed, ADR-0018; packet24 pooled moments
negative in all model classes, ADR-0080; C-form subwindow content showed a
feasibility signal at ~1% biased coverage, unvalidated). Coverage compounds
it: champion-era host features described ~23 of ~440 hosts/day on subset
days, and 2 of 5 CSE train days (the DDoS days) have host block imputed —
the dynamics model literally never sees host signal for one train family.
Precursor test: host dst_port_entropy AUC 0.741 at H120 and packet
retrans_frac 0.720 are suggestive point estimates invalidated as evidence by
placebo (ADR-0065) — so few-host signal existence is UNKNOWN, while its
destruction by aggregation, if it exists, is STRONGLY SUPPORTED by design
inspection.

### Q9. Is the dataset too small for attack dynamics (as opposed to traffic dynamics)?

**Verdict: CONFIRMED. Effective sample size is episodes/families/days, not
windows.**

CSE train: 4,942 stride-1 overlapping windows but 5 days, 3 families
(brute 1 day, DoS 2, DDoS 2 with host imputed), 17 onset episodes across
train+validation with host/packet coverage on 13 (ADR-0065). Traffic
dynamics (volume autocorrelation, mean reversion) are estimable from every
window; attack-transition dynamics are estimable from a handful of episodes
per family. This predicts exactly the observed pattern: dynamics gains that
transfer across surfaces (generic traffic structure: anchoring, mean
reversion, rollout stability) and risk gains that do not (family-specific
attack structure). Fresh CIDDS has 20,027 windows/side but one emulated
environment, two internal attacker clients, scripted benign behaviour, and
portScan dominating positives (4,380 windows/horizon vs pingScan 167, DoS
55, bruteForce 568) — window count again overstates independent attack
evidence. Seed instability where it appears (RSSM v1 F1 sd 0.142, SentinelNet
seed F1 sd 0.19–0.28, standalone fresh readout one seed at 0.650) is the
signature of fitting noise at this effective n. (CONFIRMED counts;
STRONGLY SUPPORTED causal reading.)

### Q10. Does family/regime shift break the transfer?

**Verdict: CONFIRMED, repeatedly, in both directions.**

- LOFO: unseen DDoS is near-chance/inverted for every architecture (fold ROC
  0.33–0.46, F1 0.00–0.15); LOFO ordering does not preserve test ordering
  (ADR-0057).
- Validation regime inversion (quiet web attacks): every quantity selected
  on validation — checkpoints (v2/v3 epochs 1–3), thresholds (v5 episodes
  171), elastic C (dev C=0.01 by LODO → weaker than LR490 on val, opposite
  of covered surface), abstention width — transferred worst (ADR-0052
  pattern, cited in residual/probGRU reports).
- Fresh family inconsistency: standalone beats elastic-A on bruteForce
  (0.264 vs 0.166) and loses badly on pingScan (0.408 vs 0.581) and DoS
  (0.037 vs 0.096); hybrid is between on all three; portScan (the dominant
  family) decides the headline (elastic 0.896 > standalone 0.885 > hybrid
  0.853). A readout can therefore "tie overall" while being family-wise
  inconsistent — the tie is a portScan-weighted average, not uniform parity.
- Dynamics, by contrast, transferred: residual gains positive on both dev
  val days (+9.4/+9.2%) and all 7 fresh eval days (+4.8…+9.7%), including
  attack-free days. Traffic dynamics are regime-robust; attack ranking is
  not. This asymmetry is itself the cleanest single explanation of the gap.
  (CONFIRMED.)

## Residual architecture, reverse-engineered

Form (`src/pipeline/residual_transition.py`,
`scripts/residual_transition_stage45.py:train_variant`):
$\hat S' = \mathrm{ridge}_1(S_t) + g\cdot r(H_t)$, where ridge$_1$ is a fixed
one-step ridge-AR anchor (α=1.0, unpenalised intercept,
`scripts/dynamics_controls.py:ridge_fit`) on the last state only, $r$ is a
GRU (input 97 = state48+mask+delta48, proj 96, hidden 96, dropout 0.1) with
zero-initialised output head — the model starts exactly at the anchor — and
$g\in[0,1]$ is a learned scalar gate (hurdle variants; $g\equiv1$ for V1/V2).
Training: smooth-L1 on generated rollout at steps 1/2/4 (weights 1/.5/.5,
stop-gradient feedback, inputs/targets clipped ±8, evaluation unclipped),
40 epochs fixed, no validation selection. V4 adds per-feature σ and a
zero-change mixture component centred at persistence. (CONFIRMED, code.)

### Where the correction lives

- **Per-group MAE (existing JSON, this diagnostic's arithmetic).** Dev V2 vs
  ridge-direct improves every group at every step (step 1: A +5.3%, B +6.5%,
  C +5.3%, D +43.0%; aggregate +6.1%, host +6.8%) and also beats persistence
  per-group except D. Fresh V2 vs ridge-iterated likewise improves every
  group (step 1: A +9.7%, B +7.0%, C +11.4%, D degenerate 0; aggregate
  +7.0%, host +10.6%). The gain is broad, not manufactured from one group —
  except dev group D, where the proportional gain is huge precisely because
  ridge-direct is terrible on saturated coverage_ratio (0.218 vs persistence
  0.053 at step 1) and the residual only partly repairs it (0.124).
  (CONFIRMED.)
- **Anchor-damage repair is a large part of the fresh gain.** Fresh group B
  (bounded ratios) MAE: persistence 0.395, ridge-iterated 0.693, candidate
  0.644 at step 1. The linear anchor, extrapolating standardised ratios
  without bounds, *creates* error far beyond copying; the residual recovers
  only a fraction. Aggregate fresh MAE tells the same story (persistence
  0.321, ridge-iterated 0.524, candidate 0.488). So on fresh data the
  candidate is simultaneously (i) a genuine improvement over the best linear
  transition model and (ii) much worse than copying on quiet/overall and
  group-B surfaces. Both are true; the gated claim was (i) on transitions.
  On dev this pathology is mild (candidate beats persistence overall and
  per-group except D). Why the anchor damages fresh B so much — schema
  adaptation (direction-of-record ratios, OR-flag rates,
  `src/pipeline/fresh_cidds001.py`) makes ratios near-binary, so linear
  extrapolation overshoots — is PLAUSIBLE; no artifact isolates it.
- **Ridge-dominated vs residual-dominated features (weight-space proxy).**
  Residual-head row norms from saved checkpoints (5 seeds, mean; hidden-basis
  dependent, so relative allocation only — cross-seed head cosine ≈0 due to
  permuted hidden units and is meaningless): dev V2 largest rows
  avg_packet_size_mean 0.95, flow_duration_mean 0.80, fwd_ratio_mean 0.71,
  coverage_ratio 0.70, total_packets_sum 0.67; smallest packet_rate_mean
  0.21, rst_ratio_host_max 0.25, log_new_edges 0.31, ack_rate_max 0.32,
  burstiness_cv 0.33, fan-in/out 0.34. Compact-23 rows average *smaller*
  than non-compact (0.434 vs 0.494 dev; 0.488 vs 0.499 fresh) — the residual
  spends relatively more capacity off the gated surface than on it, because
  training loss is full-48 smooth-L1 while the gate is compact-23 transition
  MAE. Fresh V2 allocation is entirely different (log_rare_port_hosts 1.01,
  small_packet_frac 1.00, ack_rate_mean 0.97, rare_port_packet_frac 0.90;
  fwd_ratio_max and coverage_ratio exactly 0 — constant features under the
  fresh schema). Per-seed row-norm sd is small (≲0.04 on top rows), so the
  allocation is a stable property of the trained form, not seed noise.
  (CONFIRMED as weight statistics; PLAUSIBLE as correction-magnitude proxy —
  actual correction magnitudes per feature were not saved in any artifact,
  so per-feature correction size in state space is UNKNOWN.)
- **Regimes / active vs quiet.** The hurdle gate learns to close over the
  rollout (V3 mean gate 0.83 step 1 → 0.71 step 10) but buys nothing: V3
  quiet MAE 0.2575 ≈ V2 0.2566, transition worse. Quiet tax vs persistence
  is inherited from the anchor (ridge-direct quiet 0.2581 dev / 0.5181
  fresh), not added by the residual; anchoring caps the tax at anchor level
  instead of probGRU's sampled-variance level. Fresh quiet windows are ~83%
  of eval (step-1 quiet 16,538/20,027), which is why overall MAE loses to
  persistence there despite transition wins. (CONFIRMED.)
- **Family.** Dev validation is web-only, so residual family behaviour on CSE
  is unmeasured beyond web; fresh per-family risk (above) is inconsistent
  across families for both readouts. Dynamics per-family slices do not exist
  in artifacts. (UNKNOWN for dynamics-by-family.)
- **Packet corrections.** Linear ridge from packet24/C features to the
  ridge residual *subtracts* transition-MAE value (−1.5%/−2.2%/−4.4%, every
  step/day/arm). Conditional on flow+host, packet input does not even help
  predict the residual the GRU learns. This closes the "residual is missing
  packet signal" explanation for the risk gap, for the representations
  tested. (CONFIRMED bound, ADR-0080/0082.)
- **Risk-relevant feature preservation.** Standalone readout inputs include
  full gen48 + delta48, so no feature is dropped at readout; preservation
  loss, if any, is inside the dynamics compression $H_t\to\hat S_{t+k}$.
  The strongest evidence preservation is adequate for sustained risk is the
  fresh standalone tie itself; the strongest evidence it is inadequate for
  onset/rare families is onset ≈ prevalence and pingScan/DoS weakness.
  A direct preservation measurement (e.g. mutual-information or
  probe-accuracy of $Y$ from $\hat S$ vs from $S_{t+k}$ actual) does not
  exist in artifacts. (UNKNOWN magnitude.)

## Hybrid failure, decomposed

The hybrid is the arm that "should" have won if trajectory features carried
incremental ranking signal: observed 490 + 57 trajectory features, linear
readout, matched labels. It tied LR490 on dev (+0.0002; per-day −0.002/+0.001)
and lost to elastic-A fresh (−0.0414) while beating LR490 fresh (+0.0152).
Decomposition, graded:

1. **No incremental information, only representation** (CONFIRMED, §2): the
   57 features are deterministic functions of the same history the 490
   already encode. Gain requires the linear model to find the trajectory
   summary easier to use than raw history — true vs unregularised LR490
   fresh (+0.0152), false vs elastic-A (−0.0414).
2. **Regularisation asymmetry** (CONFIRMED design fact; effect size
   PLAUSIBLE): hybrid uses C=1.0 lbfgs on 547 correlated features (gen48 is
   near-collinear with last-state features inside the 490); elastic-A uses
   saga elastic-net with LODO-chosen C=0.03 fresh, ~193–210 nonzero
   coefficients. The comparison therefore confounds "trajectory features
   hurt" with "unregularised LR overfits fresh train regime". Dev supports
   the confound reading: there elastic-A (C=0.01) was *weaker* than LR490
   and hybrid tied LR490 — hybrid ≈ its own regularisation class on both
   surfaces. An elastic hybrid was never run (UNKNOWN).
3. **Trajectory increment is mostly baseline copying** (STRONGLY SUPPORTED):
   gen48 at step $k$ is dominated by anchor/persistence content (quiet MAE
   ≈ anchor quiet MAE; gate/residual-norm are scalars). The genuinely new
   content — residual correction direction — enters hybrid only as
   group-norm magnitudes and a scalar residual-norm
   ($\lVert\hat S-\text{ridge-iterated}\rVert/\sqrt{48}$), discarding
   per-feature sign/direction that standalone's delta48 retains. Hybrid
   feature design is thus weaker than standalone's, which may explain
   standalone > hybrid fresh (0.8849 vs 0.8429) despite standalone's
   bottleneck. (Design CONFIRMED from `traj_features` vs `readout_feats`;
   causal weight PLAUSIBLE.)
4. **Ensemble-mean trajectory** (CONFIRMED design): hybrid features come
   from the 5-seed mean rollout, standalone from per-seed rollouts with
   score averaging. Mean-trajectory smoothing (Q5) applies to hybrid inputs
   before the linear model sees them; per-seed disagreement — itself a
   possible uncertainty signal — is discarded. No artifact ablates this.
   (Effect UNKNOWN.)
5. **Seed instability is in the readout, not the dynamics** (CONFIRMED):
   fresh dynamics per-seed transition MAE spread 0.5% (0.616–0.619) while
   standalone readout per-seed PR-AUC spans 0.650–0.866. The 0.650 seed's
   dynamics are unremarkable; its 20-epoch MLP readout (fixed epochs, no
   selection, pos-weighted BCE) landed in a bad basin for the eval regime.
   Ensemble score-averaging rescues the headline tie, which is therefore
   ensemble-dependent in a way the dynamics claim is not. Hybrid (convex LR)
   has no such instability — and still loses, which is informative: the
   hybrid failure is not optimisation noise.
6. **Family consistency** (CONFIRMED, Q10): hybrid fresh per-family
   (portScan 0.853 / pingScan 0.562 / DoS 0.068 / bruteForce 0.131) sits
   between LR490 and elastic-A on portScan/bruteForce and below both on
   pingScan. No family shows hybrid > elastic-A. The failure is uniform,
   not one family's artefact.
7. **Generated noise** (CONFIRMED bounded): zero diverged rollouts, error
   growth step10/step1 = 1.096 fresh / 1.251 dev, hybrid false alarms
   19.7/benign-hour ≤ LR490's 28.1 fresh. The trajectory features are not
   injecting wild noise; they are injecting *redundant, smoothed* signal
   that a regularised history model already has. That is a quieter and more
   damning failure mode than noise: there is nothing to denoise into value.

## Conclusions

1. State forecasting improved because traffic transition structure —
   anchoring on linear dynamics, learning the nonlinear remainder, rollout
   stability — is real, generic, and estimable from every window. It
   transferred across regime and dataset. (CONFIRMED.)
2. Future-malicious-activity prediction did not improve because (a) sustained
   risk is mostly already-visible attack persistence, extractable linearly
   from observed history; (b) onset risk has no demonstrated precursor in
   these representations at this episode count; (c) generated states add no
   information beyond history, only representation, and the representation
   offered (smoothed central-tendency rollout, group-norm trajectory
   features) does not beat elastic-regularised history; (d) attack ranking
   is family/regime-fragile in ways traffic dynamics are not. (CONFIRMED
   outcomes; STRONGLY SUPPORTED as joint explanation.)
3. The dynamics–risk tension observed in RSSM v1–v6 (joint training kills
   dynamics; protected dynamics kills risk) is the same phenomenon in
   latent space, not a separate mystery. V6's +0.034 dynamics-feature
   contribution atop a history encoder is the programme's only measured
   positive incremental dynamics-to-risk transfer, and it required the
   history path to do the work. (CONFIRMED measurement; generalisation
   PLAUSIBLE.)
4. What remains genuinely UNKNOWN from existing artifacts: label-change-slice
   dynamics for the residual model; per-feature correction magnitudes in
   state space; attack-branch mass in sampled futures vs onset rate;
   elastic-regularised hybrid; per-host-identity precursor existence;
   whether any discriminatively-trained dynamics objective can convert
   transition gains into ranking gains at this effective sample size. Each
   would require new experiments under a predeclared protocol; none is
   started or authorised by this diagnostic.
5. Claim discipline stands unchanged: sustained-risk forecasting only, no
   early-warning/MITRE/calibration claim, champion `sentinelnet-ens5-v1`
   untouched, residual model candidate/research only with a confirmed
   dynamics claim and no validated incremental risk value (ADR-0084).

## Sources

Reports/ADRs: ADR-0026, 0031, 0039–0049, 0055–0057, 0065, 0075–0078,
0080–0084; `docs/research/residual_transition_stage45_report.md`,
`probabilistic_gru_experiment_report.md`, `probabilistic_gru_stages_4_6_report.md`,
`model_comparison_report.md`, `packet_value_assessment.md`,
`packet_aware_experiment_report.md`, `final_promotion_assessment.md`.
Artifacts: `reports/residual_stage45.json`,
`reports/fresh_confirmation_stage67.json`,
`reports/probabilistic_gru_dev_evaluation.json`, `reports/final_test_run.json`,
`reports/protocol_audit.json`, `reports/world_model_v{2,3,4,5}.json`,
`reports/lofo_detached_v6.json`. Code: `src/pipeline/{sentinelnet,world_model,
world_model_v2..v6,probabilistic_gru,residual_transition,fresh_cidds001,
host_packet_features}.py`, `scripts/{residual_transition_stage45,
fresh_confirmation_stage67,probabilistic_gru_train,dynamics_controls}.py`.
Checkpoint weight-norm diagnostic: `data/residual_stage45_cache/V{2,3}_*_seed*_e40.pt`,
`data/fresh_cidds001_cache/V2_det_rollout_seed*_e40.pt` (read-only,
`weights_only=True`; row norms of `residual_head.weight`, 5 seeds each).
