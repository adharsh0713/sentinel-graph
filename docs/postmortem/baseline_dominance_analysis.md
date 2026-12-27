# Baseline dominance analysis — SentinelGraph postmortem

Status: read-only diagnostic synthesis of existing reports and ADRs. No model
was retrained and no comparator was rerun for this document.

Confidence vocabulary: **CONFIRMED** = directly recorded in a cited report/ADR;
**STRONGLY SUPPORTED** = several independent recorded results point the same
way; **PLAUSIBLE** = mechanism consistent with the record but not isolated;
**UNKNOWN** = the retained evidence cannot decide it.

## Headline findings

1. **Ridge AR and matched logistic regression were not weak straw baselines.
   They encoded the two dominant structures in the data:** near-linear,
   autocorrelated state evolution for dynamics, and a largely linearly
   separable sustained-attack state given ten observed states for risk.
   **STRONGLY SUPPORTED.**
2. **The famous LR F1 0.012 is a protocol artefact, not the linear-model
   result.** It is aggregate-only 336-feature LR under a validation-FPR≤5%
   threshold. The matched 490-feature aggregate+host LR scores F1 0.675 at
   fixed 0.5 and 0.742 under the older validation-FPR protocol on the same
   exposed test, with ROC 0.873 / PR-AUC 0.811 (ADR-0022, ADR-0055,
   `docs/research/scoped_gap_audit.md` §4). Any “beats logistic regression”
   claim citing 0.012 is invalid. **CONFIRMED.**
3. **On the honest dev risk surface, matched LR is the bar that generated-state
   models only tie.** Validation sustained PR-AUC: LR490 0.1871, hybrid
   490+trajectory 0.1873 (+0.0002), standalone generated-state readout 0.1801,
   probGRU readout 0.160 (`docs/research/residual_transition_stage45_report.md`,
   ADR-0078, ADR-0082). On fresh CIDDS-001, elastic-A LR reaches 0.8843 and
   the hybrid loses by 0.0414; standalone ties elastic-A (ADR-0084).
   **CONFIRMED.**
4. **Ridge AR was beatable, but only by anchoring to it.** RSSM v4–v6 beat
   ridge on transition subsets of exposed/LOFO surfaces; probGRU lost to ridge
   on dev (−1.5% pooled, −7.3% validation); ridge-anchored residual variants
   then beat ridge-direct by +9.3/+10.0% on CSE dev and +8.0% against the
   binding ridge on fresh CIDDS-001 (ADR-0055, ADR-0078, ADR-0082, ADR-0084).
   The lesson is not “linear dynamics are sufficient”; it is “the nonlinear
   remainder is real but smaller than the variance cost of relearning the
   linear part.” **STRONGLY SUPPORTED.**
5. **Risk is persistence-rewarded and, for sustained states, often linearly
   separable. Onset risk is neither.** Persistence h1 F1 is 0.996 on CSE
   test (ADR-0075), while champion onset AUC is 0.382 and onset PR-AUC is
   about prevalence for every Stage 5/fresh arm. Linear separability of
   “attack already present and likely to remain” must not be read as
   separability of “attack about to start.” **CONFIRMED.**

## 1. Comparator map: same names, different surfaces

Numbers below are deliberately not pooled. Surface, features, threshold and
prevalence are part of the result.

| Comparator | Surface | Features / recipe | Result | Reading |
|---|---|---|---|---|
| Persistence | CSE exposed test, h1 | Copy last attack state | F1 0.996 at alarm rate 0.386 (ADR-0075) | Sustained-label autocorrelation ceiling/context, not foresight |
| LR aggregate-only | CSE exposed test, mean horizons | Flattened 10×24 + delta/mean/max/slope = 336, balanced, validation FPR≤5% | F1 0.012, ROC 0.684, PR 0.593 (ADR-0022) | Representation + threshold-transfer collapse; invalid as matched bar |
| LR490 fixed 0.5 | CSE exposed test, mean horizons | Flattened 10×49 aggregate+host+mask, train-only scaler, C=1.0, balanced | F1 0.675, ROC 0.873, PR 0.811, ECE 0.312, FPR 0.43–0.71 by horizon (ADR-0055) | Strong ranking, saturated scores, poor operating economy |
| LR490 old protocol | Same fitted model/surface | Same 490, validation FPR≤5% thresholds 0.995–0.999 | F1 0.742, identical ROC/PR (ADR-0055) | Threshold choice alone moves F1 by 0.067; ranking unchanged |
| LR490 dev | CSE validation 22/23 Feb, mean horizons | Same matched recipe, train fit | PR-AUC 0.1871, ROC about 0.599 in probGRU comparison | Hard inverted web regime; prevalence 0.150 |
| Elastic-A covered surface | Packet-covered train → validation | Elastic-net LR on flow+host, C by leave-one-train-day-out | PR-AUC 0.234 vs plain LR 0.215; elastic-B packet 0.226 (`packet_stage2_ablation_report.md` §6) | Regularisation helps there; packet still hurts under matched regularisation |
| Elastic-A primary dev surface | Full 5-day train (20/21 host-imputed) → validation | Same elastic recipe, C=0.01 by train LODO | PR-AUC 0.1639, weaker than LR490 0.1871 (ADR-0082) | Regularisation strength chosen on train regime did not transfer |
| LR490 / elastic-A fresh | CIDDS-001 week1 train → week2 eval | Retrained matched recipes | LR490 0.8277; elastic-A 0.8843 (C=0.03) (ADR-0084) | Fresh regime is far more separable; absolute PR-AUC not comparable to CSE dev |
| Ridge AR controls | CSE exposed test transition subset, compact-23 | Last compact state + intercept, alpha=1.0, direct per step | MAE steps1/2/4/10 = 0.496/0.540/0.571/0.644 (ADR-0055) | Strongest simple dynamics control; RSSM v4/v5 beat it there |
| Ridge AR dev | CSE validation transition subset, compact-23, mean steps1/2/4 | Train-fit ridge-direct | MAE 0.4046 vs persistence 0.4498, probGRU 0.434 (Stage 4 report) | ProbGRU relearned linear dynamics at higher variance |
| Ridge fresh | CIDDS-001 eval transition subset | Fresh-train ridge-direct / ridge-iterated | 0.6681 / 0.6582 vs residual V2 0.6055 (ADR-0084) | Binding baseline was iterated ridge; +8.0% is against the stronger form |

Champion context: SentinelNet `sentinelnet-ens5-v1` exposed-test mean F1
0.707, ROC 0.832, PR 0.833, ECE 0.143, onsets 0/5 (ADR-0031, ADR-0075). Its
advantage over LR490 is episode economy and operating point (16 episodes,
realised FPR 0.011), not a large ranking gap; LR490 actually has higher
exposed-test ROC/PR in ADR-0055. Full-coverage GRU+host/SentinelNet F1
0.757/0.739 are same-test upper-bound comparisons under the ADR-0055 reuse
disclosure. **CONFIRMED.**

## 2. Why ridge AR is strong for dynamics

### 2.1 The state is smooth, autocorrelated and partly linear by construction

The 49-dim state is not raw traffic. It is 30 s aggregates and host summaries:
means, sums, maxima, ratios, entropies and log-counts. Aggregation itself
smooths packet-level discreteness. Recorded lag-1 autocorrelation means are
about 0.798 for host features, 0.699 for aggregate features and 0.549 for
packet features (ADR-0044). Many features are also deterministic transforms of
shared underlying quantities (volume, packet size, flag counts, host counts),
so cross-feature linear dependencies are expected.

Ridge AR exploits exactly that:

- **Per-feature linear map with cross-feature terms.** Direct ridge predicts
  each future compact feature from all last-state compact features, not only
  its own lag. Volume, fan-in/out, share, entropy and flag ratios can linearly
  correct one another. **CONFIRMED recipe; STRONGLY SUPPORTED mechanism.**
- **Shrinkage toward persistence/mean reversion.** Alpha=1.0 fixed a priori
  and standardised inputs keep coefficients small where signal is weak. On
  quiet steps, a damped move toward the train mean is often better than a
  learned nonlinear delta. Damped persistence already beat plain persistence
  and RSSM v3 on transition steps (ADR-0045, ADR-0055). **CONFIRMED.**
- **Direct per-step fitting.** Ridge-direct fits step 1, 2, 4 and 10
  separately from the last observed state, avoiding free-running error
  compounding. Ridge-iterated rolls the one-step anchor and is sometimes
  stronger (CSE dev 0.4010 vs direct 0.4046; CIDDS 0.6582 vs 0.6681), which
  is why later gates correctly required beating every ridge form.
  **CONFIRMED.**
- **Low estimation variance.** A compact-23 ridge has hundreds of coefficients
  fit by closed-form regularised least squares on thousands of correlated but
  numerous windows. A GRU/RSSM must estimate recurrent, latent, decoder and
  readout parameters through stochastic optimisation, then survive seed
  variance and checkpoint selection. Seed F1 sd of 0.19–0.28 for SentinelNet
  variants (ADR-0026) illustrates the variance environment, even though that
  number is for risk rather than dynamics. **STRONGLY SUPPORTED.**
- **Compact-23 selection favours learnable linear structure.** Dims were
  selected by predeclared train/validation criteria: step-1 persistence MAE
  ≥0.10 (moves), lag-1 autocorrelation ≥0.50 (has structure), attack relevance
  ≥0.15 (matters) (ADR-0044). That is a sensible dynamics surface, but it is
  not the full 48-dim state. Full-48 results show the same ordering in Stage 4,
  which reduces—but does not erase—the selection concern. Compact selection
  is also not independently auditable from repo code; `COMPACT_IDX` is a
  hardcoded constant (ADR-0055). **CONFIRMED.**

### 2.2 Persistence, smoothness and the transition subset

Overall MAE is dominated by quiet steps where copying is near-optimal. The
programme therefore scored a transition subset: window-steps whose true mean
compact change from last observed state exceeds a validation/train q75 tau.
That subset is selected using the future state. It is the right place to look
for dynamics beyond copying, but it is not an operationally available subset
at forecast time, and gains there must be reported with quiet cost.

Recorded quiet costs are consistent:

- RSSM v5 quiet MAE +7.3/+9.8/+19.3/+21.3% vs persistence at steps 1/2/4/10
  (ADR-0055).
- ProbGRU overall validation MAE about 0.38–0.39 vs persistence 0.30–0.38,
  quiet MAE about 0.35 vs 0.21–0.28 (probGRU dev report).
- Residual variants match ridge quiet error (dev 0.257 vs ridge 0.258) but
  remain about +13% vs persistence quiet (0.227); fresh candidate quiet
  0.4844 vs persistence 0.2737, inherited from the ridge anchor
  (Stage 4 report, ADR-0084).

Ridge is therefore not “good at quiet states” in an absolute sense; it is
less bad than unanchored learned dynamics, while persistence remains the
quiet-state bar. **CONFIRMED.**

### 2.3 What beating ridge actually proved

The residual result is informative because the anchor is explicit:
`S' = ridge1(S) + g · r(history)`, zero-initialised residual head, rollout
loss in V2. V1/V2/V3 all beat ridge-direct on both validation days with tight
per-seed transition MAE; per-group step-1 MAE improves in aggregate and host
groups, not only in the degenerate coverage group (Stage 4 report). Fresh
CIDDS-001 then reproduced the form with per-day gains +4.8% to +9.7%.

That supports a specific claim: **there is a nonlinear/history-dependent
remainder beyond last-state linear autoregression, and it transfers across
the CSE dev regime boundary and to a second emulated environment when the
linear part is not relearned.** It does not prove full-state dynamics,
calibrated sampled trajectories, risk improvement, or quiet-state superiority.
**STRONGLY SUPPORTED.**

## 3. Why logistic regression is strong for sustained risk

### 3.1 Flattened history is a position-specific linear filter

LR490 receives all 10 states × 49 channels as separate coefficients. That is
more expressive than “linear model on current state” suggests:

- It can weight the last state heavily (persistence), average earlier states
  (sustained level), and form contrasts such as last-minus-first, recent-minus-
  older, or host-flag rise/fall. Those are exactly the summaries a sustained-
  risk task rewards. **STRONGLY SUPPORTED.**
- Per-horizon models let the filter change with horizon; the model does not
  need to generate intermediate states or share capacity across horizons.
  **CONFIRMED recipe.**
- Host flag/novelty features are load-bearing: removing flags in GRU+host
  ablation dropped ensemble F1 0.658→0.441 and quiet h1 0.253→0.031
  (ADR-0025). A linear model can use those same SYN/RST host ratios directly.
  **CONFIRMED for host value; PLAUSIBLE for the exact LR coefficient story**,
  because no LR coefficient audit is cited here.

### 3.2 Scaling, class weights and saturation

Matched LR uses train-only StandardScaler, C=1.0, lbfgs,
`class_weight="balanced"` (`scripts/logistic_regression_benchmark.py`,
ADR-0055). Consequences:

- Standardisation prevents byte/packet volume scale from swamping ratios and
  entropies purely by units. It does not remove regime shift: a validation or
  external value many train standard deviations away still produces an extreme
  logit.
- Balanced class weights raise the effective positive prior. With separable
  sustained states and correlated windows, scores saturate near 0/1:
  validation-FPR thresholds land at 0.995–0.999 and ECE is 0.312 on exposed
  test (ADR-0055). Ranking can be excellent while probabilities are not
  calibrated.
- Fixed 0.5 therefore alarms far more than champion thresholds (FPR 0.43–0.71
  by horizon, 74 merged episodes, 61% alarm rate in onset chance context).
  Its 4/5 onsets are chance-consistent at that alarm budget (ADR-0055).
  **CONFIRMED.**

Elastic-net LR shows the variance side of the same story. On the covered
packet surface, elastic-A 0.234 beats plain LR 0.215 and elastic-B 0.226, so
regularisation—not packet input—explains the apparent packet recovery. On the
full dev surface, LODO-chosen elastic-A is weaker than LR490 (0.164 vs 0.187);
on CIDDS it is stronger (0.884 vs 0.828). Regularisation is regime-dependent,
not a universal upgrade. **CONFIRMED.**

### 3.3 Label persistence and family signals

The sustained-risk label at +30 to +300 s is highly predictable from whether
attack is already present in the observed window, because campaigns last far
longer than the horizon. LR can approximate “recent attack-like host/volume
state continues” without explicitly receiving the label. That is legitimate
forecasting of sustained risk, but it is not early warning.

Family signals cut both ways. Train families create strong linear signatures
(brute-force flag/host patterns, DoS/DDoS volume). Validation web attacks are
low-intensity and partly inverted for aggregate models: val ROC 0.45–0.51 for
early aggregate arms, improving to about 0.58–0.62 with host/SentinelNet
(ADR-0020, ADR-0023, ADR-0026). Test botnet is loud and linearly obvious;
quiet infiltration is not. LR490 per-day h1 F1 under old protocol is
0.755/0.641/0.787, far more even than champion subset-host per-day
0.232/0.195/0.966, because LR490 uses full-coverage host features and a
saturated threshold. Comparing those rows without coverage/threshold context
would misattribute the gap to linearity alone. **CONFIRMED.**

### 3.4 Thresholds and regime choice manufacture apparent dominance

Three threshold facts explain much of the historical confusion:

1. Aggregate LR ROC 0.684/PR 0.593 but F1 0.012: ranking exists, operating
   point collapses under validation-FPR rule.
2. Same LR490 model: F1 0.675 fixed vs 0.742 old protocol; ROC/PR identical.
3. Champion F1 0.707 at realised FPR 0.011 vs LR490 F1 0.742 at saturated
   thresholds and far higher alarm/FPR context: F1 alone does not price alert
   budget.

Threshold-free PR-AUC on a named surface, plus false alarms per benign hour,
episodes, Brier/ECE and per-day values, is the minimum fair reporting set.
Stage 5 does this and finds standalone readout has better Brier/ECE/false
alarms than LR490 but worse ranking and collapsing recall; ranking was the
gated metric, so it does not win by operating characteristics after the fact.
**CONFIRMED.**

## 4. Is risk largely separable or persistence-rewarded?

Both, with a sharp boundary:

- **Sustained risk:** largely persistence-rewarded and often linearly
  separable conditional on observed history, especially with full-coverage
  host features or in CIDDS portScan-dominated eval. Evidence: persistence
  F1 0.996 CSE test; LR490 exposed PR 0.811; CIDDS elastic-A PR 0.884;
  hybrid trajectory features add +0.0002 on CSE dev and lose on CIDDS.
  **STRONGLY SUPPORTED.**
- **Quiet unseen-family risk:** partially separable with host behaviour, not
  with aggregate volume alone. Full-coverage host features lift quiet h1 from
  about 0.21 to 0.62–0.67 for sequence ensembles (ADR-0037); LR490 quiet
  values are also strong under its protocol (ADR-0055). **CONFIRMED.**
- **Onset/early warning:** not separable on current evidence. Champion onset
  AUC 0.382, 0/5 onsets, flat pre-onset risk; precursor placebo invalidates
  apparent host/packet precursor hits; Stage 5/fresh onset PR-AUC ≈ prevalence
  for LR and generated-state arms alike. **CONFIRMED as a bound.**
- **Dynamics:** mostly linear/autocorrelated with a real nonlinear remainder.
  Ridge beats persistence on transitions; residual beats ridge; persistence
  beats both on quiet states. **CONFIRMED.**

The correct summary is not “the problem is linear.” It is: **the easy part
(sustained continuation) is linear/persistent; the valuable hard part
(emergence, calibration under shift, unseen-family quiet attacks) is where
linear baselines and deep models both fail or tie.**

## 5. Fair-comparison audit

| Dimension | Fair practice seen in programme | Remaining unfairness / caveat |
|---|---|---|
| Features | Matched LR490 uses same 49 schema/windows/labels as challengers; packet Stage 2 arms A/B/E/F/G share surfaces and GRU parameter counts are reported | Champion subset-host vs LR490/full-coverage host is not feature-matched; 2017 SentinelNet host-imputed vs GRU aggregate is degraded-mode comparison; CIDDS schema adapted |
| Labels | Binary sustained label and horizons fixed across arms in locked protocol | Any-attack label changes meaning with intensity/prevalence; DDoS2019 saturation; CIDDS attacker/victim definition differs from CSE flow labels |
| Windows | Day-level splits, no shared windows across partitions, sequences never cross days | Stride-1 overlap inside partitions; test reuse across ~69 configurations; validation used for thresholds/checkpoints/blends in earlier eras |
| Splits | Chronological family-disjoint split is hard and honestly labelled; LOFO inside train; fresh CIDDS frozen before load | Validation is one inverted regime; test is exposed; no sealed CSE partition exists; CIDDS eval only 4 attack-bearing days |
| Normalisation | Train-only scaler/standardisation in matched LR and dynamics; comparator reproduction checks in Stage 4 | Some historical arms differ in imputation/coverage; compact-state selection not code-auditable; external normalisation kept during W4 fine-tune by protocol |
| Thresholds | Later work gates on PR-AUC and reports fixed-0.5 operating characteristics; onset chance test matches alarm budget | Early F1 comparisons mix fixed, validation-FPR and alarm-rate rules; saturated LR thresholds; F1 without alarm price is misleading |
| Model selection | Predeclared ADRs, gates, no test tuning in later programmes; elastic C by train LODO | LODO regularisation did not transfer; V2-over-V3 was post-hoc on dev and needed fresh confirmation; hybrid gate passed against weaker elastic-A before honest LR490 reading |
| Ensembles/seeds | 5-seed ensembles for neural arms; per-seed spread reported in key reports | LR is deterministic single fit vs neural ensemble; standalone CIDDS readout tie is ensemble-dependent with per-seed 0.650–0.866; seed collapse can hide in ensemble means |
| Uncertainty | Per-day values, day-clustered CIs, placebo, chance nulls, reuse disclosure | 2–3 day CIs are degenerate/wide; pooled dev includes in-sample train; PR-AUC absolute values across prevalence regimes are not comparable |
| Compute/latency | Latency and episode costs reported for champion/challengers in several ADRs | Baseline dominance in ranking does not include serving contract, degraded mode, attribution, registry/shadow/rollback costs |

### Misleading comparisons to retire

1. **LR 0.012 vs any host/full-coverage model.** Different features and
   threshold regime. Retire as a comparator. **CONFIRMED.**
2. **F1 0.742 LR vs F1 0.707 champion without alarm/FPR/episodes.** Same test,
   different operating economy and host coverage. **CONFIRMED.**
3. **Pooled dev PR-AUC including train.** ProbGRU pooled-dev risk +0.078 vs LR
   is in-sample-train dominated and was correctly not credited (ADR-0078).
4. **Transition-subset dynamics without quiet cost.** The subset is future-
   selected; quiet/overall MAE must accompany it (ADR-0055). **CONFIRMED.**
5. **Compact-23 dynamics as full-state dynamics.** Only 23 of 48 dims, selected
   for movement/autocorrelation/relevance. Full-48 diagnostic mitigates but
   does not make them identical. **CONFIRMED.**
6. **Hybrid “PASS” against elastic-A when LR490 is stronger.** Stage 5 honest
   reading is tie vs strongest baseline; gate comparator weakness must be
   named (ADR-0082). **CONFIRMED.**
7. **Elastic-B packet recovery without elastic-A control.** Matched
   regularisation shows packet still hurts (Stage 2 §6). **CONFIRMED.**
8. **C-feasibility packet signal as incremental value.** About 1% biased host
   coverage, validity bound failed, A+C concat below A. Lead only.
   **CONFIRMED.**
9. **DANN DDoS gain on primary surface.** It rests on 29 benign windows and
   reverses on intensity surface (ADR-0069). **CONFIRMED.**
10. **Alarm-all F1 on saturated prevalence.** External local-train F1 0.992 at
    alarm/FPR 1.000 is a ceiling artefact (ADR-0069/0071). **CONFIRMED.**
11. **Onset counts without alarm budget.** LR 4/5 at 61% alarm rate is
    chance-consistent; 1/5 and 2/5 challenger counts likewise (ADR-0055).
12. **Cross-surface PR-AUC absolutes.** LR490 0.187 CSE dev vs 0.828 CIDDS
    fresh reflects prevalence/separability/schema change; only within-surface
    deltas count (`docs/research/model_comparison_report.md`). **CONFIRMED.**
13. **Per-seed best vs ensemble mean.** Several neural arms have seed collapse;
    selecting the best seed on exposed test would be winner's curse.
    **STRONGLY SUPPORTED.**
14. **Dynamics PASS as risk PASS.** Residual dynamics beat ridge on two
    surfaces while risk ties/fails matched LR. Separate claims, separate
    gates. **CONFIRMED.**

## 6. What a fair bar looks like after this programme

Derived from the failures above, not a new protocol authorisation:

- Dynamics: persistence, damped persistence, train-mean, time-of-day,
  ridge-direct **and** ridge-iterated; transition, quiet and overall MAE;
  compact and full state; per-day deltas; day-clustered CI only when enough
  days exist.
- Risk: LR490 and elastic-A both reported, gate against the stronger on the
  surface or state the caveat; PR-AUC primary only with prevalence, per-day/
  per-family values, false alarms/benign-hour, episodes, Brier/ECE at a fixed
  operating rule, and onset descriptives separated from sustained risk.
- Features: identical coverage/mask/imputation, or label degraded arms as
  degraded. Packet claims require matched-regularisation no-packet controls.
- Selection: thresholds, checkpoints, regularisation and variant choice frozen
  before the confirmation surface; post-hoc dev winners need fresh data.
- Uncertainty: cluster by day/episode/environment as appropriate; placebo or
  chance nulls for onset/precursor claims; reuse disclosure for exposed test.

## 7. Bottom line

Baseline dominance was diagnostic, not embarrassing. Ridge AR revealed that
state evolution is mostly smooth linear autoregression with a learnable
nonlinear remainder. LR490 revealed that sustained risk given observed history
is mostly a linear persistence/host-behaviour problem. Deep and generative
models earned value only where they respected those facts: host representation
for quiet attacks, delta/attention for episode economy, and ridge anchoring
for transition dynamics.

Where models tried to relearn the linear/persistent part through latent,
sampled, or generated-state machinery, variance and objective mismatch ate the
gain. The remaining hard problems—onset emergence, calibrated transfer,
unseen-family quiet attacks, and risk beyond observed-history linear
separability—were not solved by either baselines or challengers.
