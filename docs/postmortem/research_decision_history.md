# Research decision history — SentinelGraph postmortem

Status: read-only diagnostic synthesis of existing ADRs and reports. No
experiment was rerun for this document. “Keep” means the decision remains
supported as engineering/research substrate; it does not mean promotion,
serving, or a public claim.

Confidence vocabulary: **CONFIRMED** = directly recorded in a cited report/ADR;
**STRONGLY SUPPORTED** = several independent recorded results point the same
way; **PLAUSIBLE** = mechanism consistent with the record but not isolated;
**UNKNOWN** = the retained evidence cannot decide it.

## Headline findings

1. **The programme's best decisions were mostly constraint decisions:**
   forecasting rather than detection, day-level family-disjoint splits,
   persistence/onset reporting, predeclared gates, matched baselines, and
   recording negatives as bounds. Those constraints repeatedly prevented
   headline metrics from becoming false claims. **STRONGLY SUPPORTED.**
2. **The recurring failure was adding information or machinery before proving
   incremental value conditional on what was already present.** Packet24,
   latent RSSM capacity, sampled probabilistic rollout and generated-state
   risk all carried some signal, yet subtracted or tied once matched controls
   were applied. **STRONGLY SUPPORTED.**
3. **Proxy objectives were repeatedly mistaken—briefly—for forecasting
   evidence:** reconstruction/KL for dynamics, transition-subset MAE for
   overall dynamics, dynamics MAE for risk, onset counts for early warning,
   elapsed episode phase for MITRE stage, and F1 at unmatched alarm budgets
   for operating value. Each was eventually fenced by a control, placebo,
   chance test, or fresh gate. **CONFIRMED as pattern across cited ADRs.**
4. **The one dynamics form that reproduced was the least generative:**
   ridge-anchored residual transition, zero-initialised, rollout-loss trained,
   frozen before fresh CIDDS-001 confirmation. Its risk readout still did not
   beat matched LR. Dynamics and risk are separate claims. **CONFIRMED.**
5. **Technical debt is now mostly evidence debt, not code volume:** exposed CSE
   test, no sealed in-domain partition, compact-state selection not
   code-auditable, packet live extractor absent, sensor-health gaps, and
   multiple research branches that must stay labelled candidate/negative so
   they are not silently revived. **CONFIRMED.**

## 1. Chronology at a glance

| Phase | Decision | Evidence at the time | Actual outcome | Keep / debt |
|---|---|---|---|---|
| Framing | Forecast sustained risk at 30/60/120/300 s; persistence + onset subsets mandatory (ADR-0001) | Persistence F1 ~0.997 on sustained attacks; onset transitions scarce | Claim ceiling held through final reporting; early warning never demonstrated | **Keep.** Debt: headline F1 always needs persistence/per-day context |
| Splits | Whole-day chronological 5/2/3, family-disjoint (ADR-0002) | Random windows would leak episodes | Hard unseen-family test; validation regime inverted and threshold-hostile | **Keep** as stress split. Debt: no neutral validation or sealed CSE day remains |
| State v1 | 30 s states, 10-state history, aggregate24, no IP/port/label inputs (ADR-0003) | Raw flows invite testbed memorisation; graph prototype weak | Stable contract; quiet attacks drowned; onsets flat | **Keep** 30 s/10 as canonical grid. Debt: empty-bin zero assumption, flow-start label support |
| Timestamp repair | Correct 12 h CSV clock, retrain everything, retire old metrics (ADR-0019) | PCAP alignment proved afternoon recorded as 01–07 | Sequences 13,822→10,381; old F1 ~0.71 retired; threshold failure exposed | **Keep.** Debt: legacy scripts/metrics must stay labelled historical |
| Host representation | Add host24 from PCAP subset, then full coverage (ADR-0023/0030/0037) | Aggregate val ROC below chance; quiet F1 zero | Val ROC and quiet signal move; full coverage quiet h1 0.62–0.67; episodes/ECE cost | **Keep host24.** Debt: champion subset coverage vs full-coverage challengers; live parity/sensor health |
| 49-dim contract | Aggregate24 + host24 + coverage mask per state; 10×49 input (ADR-0026/0031) | Host signal real but unstable; mask needed for imputed days | SentinelNet champion F1 0.707, quiet 0.213, onsets 0/5, ECE 0.143 | **Keep contract.** Debt: registry gate historically did not check host schema hash; degraded mode must stay labelled |
| Packet added | Packet24 pooled header moments, second 353 GiB pass (ADR-0038/0042) | Problem statement required packet features; onset signal hypothesised | Both arms lose F1/ROC/quiet/onset vs host-only; seed variance large | **Do not keep packet24.** Debt: no live extractor; orphan-PCAP record corrected in ADR-0085 |
| RSSM v1 | Latent RSSM, reconstruction+KL+risk+rollout loss (ADR-0039/0040) | World-model requirement: learn P(S_t+1\|S_t), roll forward | Dynamics FAIL overall MAE ~0.56 vs persistence 0.32–0.40; risk F1 0.685 | **Keep only as negative/substrate.** Debt: latent quality never directly scored |
| RSSM v2 | 73-dim incl. packet, residual delta decoder, rollout state loss, KL balancing (ADR-0041/0043) | V1 gap diagnosed as decoder/objective weakness | Dynamics still FAIL every step, narrowly; risk F1 0.732 best at time | **Keep lesson:** risk can improve while dynamics fail. Debt: packet input inherited W1 weakness |
| RSSM v3 | Compact23 moving state, transition-weighted loss, mean rollout, near-persistence init (ADR-0044/0045) | Quiet steps dominate MAE; packet dims noisy; sampled-loss/eval mismatch | Transition dynamics still FAIL; damped persistence beats both | **Keep compact/transition diagnostics with quiet cost.** Debt: compact selection not code-auditable |
| RSSM v4 | Two-stage dynamics-only then frozen risk head; anchor-conditioned decoder (ADR-0046/0047) | Joint training let risk/reconstruction corrupt dynamics | Transition PASS vs persistence/damped/ridge controls; risk F1 falls to 0.566 | **Keep separation principle.** Debt: overall MAE still fails; quiet tax |
| RSSM v5 | Freeze v4 dynamics, richer readout + delta shrinkage (ADR-0048/0049) | Readout recovery hypothesised without harming dynamics | Dynamics PASS retained; risk F1 0.482, episodes 171 | **Keep as bound:** readout richness did not recover risk. Debt: blend/fixed-threshold variants multiply comparisons |
| Blend / operating point | Ensemble blend, fixed 0.5 exploration (ADR-0050–0053) | Champion thresholds may hide ranking value | Blend F1 0.794 same exposed test; onset counts chance-consistent later | **Keep only as same-test context.** Debt: winner's curse; alarm budget must be priced |
| Controls | Ridge/time-of-day/train-mean dynamics controls; matched LR490; onset chance test; reuse disclosure (ADR-0054/0055) | External review challenged proxy claims | V4/v5 transition claim stands with quiet cost; LR490 strong; onsets chance; ~69 configs disclosed | **Keep comparator set.** Debt: exposed test permanently spent |
| RSSM v6 | Detached dynamics/readout streams, LOFO selection, train-only threshold (ADR-0056/0057) | V4/v5 dynamics↔risk tension; validation selection poisoned | Transition PASS all controls on LOFO surface; LOFO mean/worst best but below bar; alarm 59.5% | **Keep detached topology lesson.** Debt: readout stream carries most cross-family signal; dynamics features secondary |
| Precursor/stage | W0 precursor existence with placebo; stage monotonicity/progression (ADR-0062–0067) | Host/packet tail AUCs looked suggestive | Placebo also positive; progression loses to persistence/base rate | **Keep negatives.** Debt: no stage telemetry; MITRE candidate+abstention only |
| External transfer | CIC-DDoS2019 W3, cross-dataset W4, adaptive calibration W5 (ADR-0068–0073) | Need generalisation beyond CSE | Ranking weak, operating point dead/asymmetric; adaptive threshold FAIL | **Keep local-label requirement.** Debt: saturated prevalence bounds identification |
| Final CSE reporting | Locked final test run, run-once guard (ADR-0074/0075) | Programme close needed reproducible headline | Champion reproduced F1 0.707; onsets 0/5; CIs restate per-day spread | **Keep as final reporting, not holdout.** Debt: no fresh CSE confirmation possible |
| ProbGRU | Observation-space probabilistic GRU, sampled rollout, generated-state readout (ADR-0076–0078) | RSSM latent space mapped; no sampled observation-space transition existed | INCONCLUSIVE/no promotion; dev dynamics −1.5% vs ridge, risk 0.160 vs LR 0.187 | **Keep engineering substrate only.** Debt: no sealed surface; uncertainty spread stationary |
| Packet removed | Stage 0–3 forensic audit, matched ablations, no packet stream (ADR-0079/0080) | ADR-0042 negative scope was narrow; packet exclusion needed re-examination | B−A negative all classes; elastic control resolves confound; C lead not incremental | **Keep no-packet-stream decision + reopening criteria.** Debt: C-form at proper coverage untested |
| Ridge-residual | Anchor to ridge AR, learn residual, rollout loss; generated-state/hybrid risk (ADR-0081/0082) | ProbGRU failure mode: relearning linear dynamics at higher variance | Dynamics +9.3/+10.0% dev; risk tie vs LR490; packet residual negative | **Keep candidate dynamics form.** Debt: no serving contract; quiet cost vs persistence |
| Fresh confirmation | Freeze V2 form, CIDDS-001 week1→week2 once (ADR-0083/0084) | Dev winner V2 was post-hoc; sealed/fresh evidence required | Dynamics PASS +8.0% CI excl. 0; risk FAIL; packet bound stands; reliability PASS | **Keep as validated dynamics form, candidate only.** Debt: adapted schema, one environment, risk head unresolved |

## 2. Decision-by-decision record

### 2.1 Thirty-second windows and ten states

- **Hypothesis:** 30 s aggregation balances noise, latency and campaign
  dynamics; ten states (5 min) give enough history for 30–300 s horizons
  without diluting recent signal (ADR-0003, ADR-0015).
- **Evidence at the time:** LSTM 10 steps beat 5/20/30 steps in the early
  ablation; GRU trailed LSTM then. Later temporal-resolution work found
  15 s×20 marginally best in screening, but validation-selected finer
  resolutions transferred poorly to test operating point and finer aggregate
  states revealed no onset precursor (ADR-0024).
- **Expected:** a stable state grid for flow, host, packet and dynamics work.
- **Actual:** the grid became the programme's common currency. It also imposed
  a ceiling: pre-onset risk flat, quiet web attacks diluted, packet order/IAT
  destroyed by pooling, and live emit lag 185 s before inference
  (`docs/research/scoped_gap_audit.md` §6).
- **Learned:** resolution is representation, not a neutral preprocessing
  choice. Finer aggregate states alone do not create precursor signal.
  **CONFIRMED.**
- **Keep/debt:** keep 30 s×10 for comparability and serving contract. Debt is
  explicit: empty bins as zero traffic, flow-start label support, and any
  sub-30 s claim requires new extraction rather than reinterpretation.

### 2.2 Forty-nine-dimensional contract

- **Hypothesis:** aggregate volume plus host behaviour, with an explicit
  coverage mask, would expose quiet attacks that volume drowns while honestly
  marking imputed host days (ADR-0023, ADR-0026).
- **Evidence at the time:** aggregate GRU val ROC 0.457 and quiet h1 0.000;
  GRU+host val ROC 0.576 and quiet h1 0.221 as ensemble, at episode/ECE cost
  (ADR-0024). SentinelNet delta/dual-stream/attention then produced the best
  operating point; delta removal halved quiet F1, attention controlled
  episodes, onset weighting did not help (ADR-0026).
- **Expected:** a servable contract with degraded aggregate-only mode.
- **Actual:** champion `sentinelnet-ens5-v1` F1 0.707, ROC 0.832, quiet h1
  0.213, ECE 0.143, onsets 0/5 (ADR-0031/0075). Full-coverage host challengers
  later reached quiet h1 0.62–0.67 and F1 0.739–0.757 on exposed test, but
  with 39–42 episodes and no promotion (ADR-0037).
- **Learned:** host behaviour is the real representation gain; mask/coverage
  features are not harmless metadata—dropping packet-shape/coverage group
  failed predeclared retest criteria and hurt GRU quiet signal (ADR-0027).
  **CONFIRMED.**
- **Keep/debt:** keep 49-dim contract and degraded labelling. Debt: champion
  trained on subset host coverage; full-coverage serving parity, sensor-death
  detection, mixed-mask windows and schema-hash registry checks are required
  before any challenger/live claim.

### 2.3 Packet features added, then removed

- **Hypothesis:** TTL, TCP window, fragmentation, payload distribution,
  scan signatures and retransmissions would add packet-level signal missing
  from flow aggregates, especially for quiet/onset behaviour (ADR-0038).
- **Evidence at the time:** flow+host existed; packet groups named in the
  problem statement had never been extracted. Full-coverage host streaming
  had just shown representation gains, making a second 353 GiB pass plausible.
- **Expected:** packet block appended to aggregate+host would improve F1,
  quiet-day and onset performance.
- **Actual:** GRU+host+packet F1 0.649 vs 0.757 host-only; SentinelNet+packet
  0.708 vs 0.739; quiet and onsets also worse; per-seed sd 0.204/0.146
  (ADR-0042). Programme 2 forensic audit then showed pooled moments duplicate
  flow/host, TTL/payload/window groups are redundant or harmful, retrans is a
  volume/duplication proxy, and matched ablations B−A are negative for
  LR/RF/XGB/GRU on both validation days (ADR-0080,
  `docs/research/packet_stage2_ablation_report.md`).
- **Learned:** existence/extraction/consumption of packet features is not
  incremental value. The negative is specific to globally pooled 30 s header
  moments conditional on flow+host; direction-split/per-host/sub-state C-form
  features remain a feasibility lead at ~1% biased coverage, not a result.
  **CONFIRMED.**
- **Keep/debt:** keep **no packet stream** and ADR-0080 reopening criteria:
  new predeclared ADR, sealed/fresh surface, coverage validity bound, C-form
  direction-split representation, concat before gating, matched-regularisation
  controls, per-day-consistent incremental gain. Debt: no live packet
  extractor; another full pass without that gate would repeat cost without
  evidence.

### 2.4 RSSM v1–v6: latent world-model programme

#### V1 — prove dynamics exist

- **Hypothesis:** RSSM prior/posterior latent dynamics plus decoder would learn
  state-transition structure and read risk off rolled-out latents (ADR-0039).
- **Evidence:** direct-head models forecast risk but do not simulate state;
  Dreamer-style RSSM separates deterministic memory and stochastic transition.
- **Expected:** free-running rollout MAE beats persistence; risk from rollout
  approaches direct heads.
- **Actual:** dynamics FAIL overall (MAE ~0.56 vs persistence 0.32–0.40);
  risk F1 0.685, ECE 0.263 (`docs/research/scoped_gap_audit.md` §3).
- **Learned:** reconstruction/KL/risk joint loss does not guarantee prior
  rollout accuracy. Teacher-forced/posterior fit is not dynamics evidence.
  **CONFIRMED.**
- **Keep/debt:** keep free-running observation-space scoring rule. Debt:
  latent quality itself was never directly scored.

#### V2 — residual decoder and packet input

- **Hypothesis:** per-block encoders, larger latent, residual-delta decoder,
  rollout state loss and KL balancing would close V1's dynamics gap; packet
  block would add state content (ADR-0041).
- **Evidence:** V1 learned corrections were net-negative; W1 packet extraction
  was completing.
- **Expected:** dynamics near or below persistence with better risk.
- **Actual:** dynamics still FAIL at every step, narrowly (step1 0.394 vs
  persistence 0.393; step10 0.523 vs 0.502); risk F1 0.732, quiet 0.656,
  onsets 1/5, 61 episodes (ADR-0043, scoped audit §3).
- **Learned:** risk improvement can coexist with failed dynamics; joint
  training can use latent as a classifier feature while prior rollout remains
  weak. **CONFIRMED.**
- **Keep/debt:** keep residual/anchoring intuition. Debt: 73-dim packet input
  and best-validation composite selection on inverted regime.

#### V3 — compact moving state and transition weighting

- **Hypothesis:** dynamics should be scored/trained where state changes;
  compact23 dims selected for movement/autocorrelation/relevance would remove
  noisy packet/static dims; mean rollout would match evaluation (ADR-0044).
- **Evidence:** quiet steps dominate overall MAE; packet lag-1 autocorrelation
  0.549 vs host 0.798; V2 sampled-loss/eval mismatch.
- **Expected:** transition-subset MAE beats persistence/damped persistence.
- **Actual:** transition FAIL (0.545/0.590/0.614/0.691 vs persistence
  0.544/0.589/0.613/0.688); damped persistence beat both; risk F1 0.685
  (ADR-0045).
- **Learned:** narrowing the target and weighting transitions does not by
  itself create dynamics; mean reversion is a strong control. **CONFIRMED.**
- **Keep/debt:** keep transition+quiet reporting. Debt: compact selection
  criteria are predeclared but selection code is not independently auditable;
  transition subset is future-selected.

#### V4 — protect dynamics from risk loss

- **Hypothesis:** two-stage training—dynamics-only, freeze, then risk head—
  plus anchor-conditioned decoder would stop risk/reconstruction gradients
  corrupting transition learning (ADR-0046).
- **Evidence:** V1–V3 joint objectives failed dynamics; V2 risk was best when
  dynamics failed.
- **Expected:** transition PASS with acceptable risk.
- **Actual:** transition PASS vs persistence, damped, train-mean, time-of-day
  and ridge AR controls; overall MAE still fails; risk F1 drops to 0.566
  (ADR-0047, ADR-0055).
- **Learned:** dynamics↔risk tension is empirical. Protecting dynamics costs
  risk unless readout/topology changes. **CONFIRMED.**
- **Keep/debt:** keep separation principle and control set. Debt: quiet-step
  noise tax and frozen-latent readout weakness.

#### V5 — richer readout on frozen dynamics

- **Hypothesis:** readout MLP on latent, last state, anchor, predicted state
  and delta, plus validation-chosen shrinkage, would recover risk without
  retraining dynamics (ADR-0048).
- **Evidence:** V4 dynamics passed; risk regressed.
- **Expected:** retain dynamics PASS, restore F1/episodes.
- **Actual:** dynamics PASS retained; risk F1 0.482, episodes 171, onsets 0/5
  (ADR-0049).
- **Learned:** readout capacity cannot recover information the frozen rollout
  representation does not expose for unseen regimes; shrinkage chosen on
  validation does not transfer as operating point. **STRONGLY SUPPORTED.**
- **Keep/debt:** keep as negative bound. Debt: blend/fixed-threshold follow-ups
  increased exposed-test comparison count.

#### V6 — detached streams and LOFO selection

- **Hypothesis:** detached dynamics encoder and readout encoder, selected by
  leave-one-family-out inside train with train-only threshold, would keep both
  dynamics and cross-family risk (ADR-0056).
- **Evidence:** validation selection was regime-poisoned; V4/V5 showed joint
  and frozen extremes both fail one side.
- **Expected:** transition PASS all controls and LOFO risk above prior
  architectures.
- **Actual:** transition PASS all controls on train-only-tau surface; LOFO
  mean/worst F1 0.499/0.152, best of four architectures but far below 0.73 bar;
  exposed-test F1 0.708 at 59.5% alarm rate (ADR-0057).
- **Learned:** detached topology is the only RSSM arrangement that kept both
  at champion level, but ablation shows readout stream carries most
  cross-family signal; dynamics features are secondary for risk.
  **CONFIRMED.**
- **Keep/debt:** keep LOFO/detachment lessons. Debt: alarm-rate threshold and
  LOFO surface are not comparable cell-for-cell with V4/V5; no promotion case.

### 2.5 Probabilistic GRU

- **Hypothesis:** observation-space transition distributions, sampled
  free-running rollout, uncertainty propagation and generated-state readout
  would succeed where latent RSSMs paid dynamics/risk trade-offs
  (ADR-0076/0077, `docs/research/probabilistic_gru_design.md`).
- **Evidence at the time:** no model had modelled P(S_t+1|history) in
  observation space with sampled trajectories; matched LR490 and ridge AR
  comparators were finally explicit; no sealed CSE data remained.
- **Expected:** dynamics ≥+5% vs strongest simple baseline and risk ≥ LR490
  +0.02 on sealed data.
- **Actual:** no sealed partition was designated, so verdict INCONCLUSIVE/no
  promotion. Dev evidence adverse: pooled dynamics −1.5% vs ridge AR
  (CI [−5.9%, +3.8%]), validation −7.3%; validation risk PR-AUC 0.160 vs LR
  0.187; predictive spread did not grow with horizon (step10/step1 ratio
  0.97) (ADR-0078, probGRU dev report).
- **Learned:** proper NLL/hurdle machinery and sampled rollout do not remove
  the need to anchor near-linear dynamics; uncertainty that reaches stationary
  spread in one step is not trajectory uncertainty evidence. **CONFIRMED.**
- **Keep/debt:** keep engineering substrate—schema hashing, rollout tests,
  stop-gradient readout, mixed-mask handling, registry refusal. Debt:
  candidate must not be described as validated; successor needs new amendment
  and sealed/fresh surface.

### 2.6 Generated-state readout

- **Hypothesis:** if dynamics generate plausible future states, risk read off
  generated states should beat or augment observed-history LR, and hybrid
  490+trajectory features should add incremental value (ADR-0081).
- **Evidence:** probGRU readout 0.160 trailed LR 0.187; residual dynamics then
  beat ridge, giving readout a better substrate.
- **Expected:** standalone approaches LR; hybrid exceeds LR by predeclared
  margin.
- **Actual:** CSE dev standalone 0.1801, hybrid 0.1873 vs LR490 0.1871
  (+0.0002). Fresh CIDDS standalone 0.8849 ties elastic-A 0.8843, hybrid
  0.8429 loses by 0.0414; standalone per-seed readout unstable 0.650–0.866
  (ADR-0082/0084).
- **Learned:** generated trajectory is largely a deterministic re-encoding of
  observed history for sustained risk; conditional on 490 observed features it
  adds about nothing. Better dynamics improves readout from probGRU level to
  LR tie, not beyond. **CONFIRMED.**
- **Keep/debt:** keep standalone/hybrid as diagnostic arms. Debt: no serving
  risk head earns complexity over matched LR on current evidence.

### 2.7 Ridge-anchored residual transition

- **Hypothesis:** zero-initialised nonlinear residual on ridge-AR anchor would
  model only what linear dynamics miss, avoiding probGRU variance; rollout
  loss would stabilise free-running steps; hurdle gate might reduce quiet tax
  (ADR-0081).
- **Evidence:** ridge was strongest dev baseline; residual/anchoring intuition
  from V2/V4; probGRU lost by relearning linear part.
- **Expected:** ≥5% transition-MAE improvement vs strongest baseline, per-day
  consistent, without quiet blow-up.
- **Actual:** dev V3 primary +9.3%, V2 rollout-loss +10.0%, V1 +9.4%, V4
  probabilistic +6.2%; hurdle bought no quiet gain. Fresh V2 frozen form
  +8.0% vs binding ridge-iterated, CI [+6.4%, +8.8%], all eval days positive;
  quiet cost vs persistence remains (ADR-0082/0084).
- **Learned:** anchoring is the mechanism that worked. Rollout loss small
  support; hurdle not supported; probabilistic residual worse on MAE.
  **CONFIRMED.**
- **Keep/debt:** keep V2 form as candidate dynamics. Debt: no serving contract,
  no calibrated risk head beating LR, quiet-state gate unresolved, promotion
  remains owner decision through registry/shadow/rollback.

### 2.8 Hybrid baseline-plus-world-model

- **Hypothesis:** LR on observed 490 features plus generated trajectory
  features would combine linear separability with dynamics information
  (ADR-0081/0083).
- **Evidence:** standalone readout approached LR; hybrid nominally passed dev
  gate against elastic-A.
- **Expected:** hybrid ≥ strongest matched LR +0.02 on fresh surface.
- **Actual:** dev +0.0002 vs LR490; fresh −0.0414 vs elastic-A and below
  standalone. Gate arm was hybrid, so risk FAIL; standalone tie cannot rescue
  it under no-arm-picking rule (ADR-0084).
- **Learned:** adding trajectory features to a strong linear observed-history
  model can add variance/collinearity rather than information. “Baseline plus
  world model” is not automatically incremental. **CONFIRMED.**
- **Keep/debt:** keep hybrid as a required control arm in future risk claims.
  Debt: do not revive hybrid by selecting standalone after the fact.

## 3. Repeated patterns

### 3.1 Reconstruction over discrimination / dynamics

V1–V3 optimised reconstruction, KL, risk and rollout losses jointly; posterior
fit and risk F1 looked respectable while free-running prior dynamics failed.
Only when dynamics were scored in observation space, free-running, against
persistence/damped/ridge controls did the claim become falsifiable
(ADR-0039–0045, ADR-0054/0055). ProbGRU repeated a softer version: proper NLL
and interval coverage looked healthy while MAE lost to ridge and spread did
not grow. **Pattern: a well-formed probabilistic objective is not evidence of
transition accuracy. CONFIRMED.**

### 3.2 Information added without increment proof

Packet24, host subset→full coverage, richer readout, trajectory features and
C-form packet summaries all “contain signal” in isolation. The decisive tests
were conditional: B−A packet ablations, elastic-A vs elastic-B, hybrid vs
LR490, A+C concat vs A, packet residual regression. Several additions
subtracted value through variance/redundancy (ADR-0042, ADR-0080, ADR-0082).
Host features are the counterexample that proves the rule: they survived
paired ablation and full-coverage retrain. **Pattern: signal existence ≠
incremental value. CONFIRMED.**

### 3.3 Proxy objective as forecasting evidence

- Transition-subset MAE → overall dynamics: quiet cost reverses the story.
- Dynamics MAE → risk: residual dynamics pass, risk ties/fails.
- Onset count → early warning: chance test shows alarm budget buys counts.
- Elapsed phase → MITRE stage: progression AUC exists, stage accuracy fails.
- F1 → operating value: threshold/alarm/FPR context reverses rankings.
- Validation ROC/checkpoint → test performance: inverted web regime breaks
  selection transfer.
- Day-bootstrap CI → episode evidence: precursor placebo fires on benign
  pseudo-onsets.

Each proxy is useful diagnostically. None is the claim. **CONFIRMED.**

### 3.4 Selection surface quietly becoming the result

Validation chose thresholds, checkpoints, blend/shrinkage and regularisation
in different eras; exposed test then judged about 69 configurations. Later
programme discipline—LOFO, predeclared gates, comparator reproduction,
placebos, fresh CIDDS freeze—was built to stop selection from masquerading as
confirmation (ADR-0055, ADR-0056, ADR-0065, ADR-0083). V2-over-V3 is the clean
example: post-hoc dev observation, frozen before fresh load, then validated.
**Pattern: a dev winner is a hypothesis until a fresh surface spends itself
once. CONFIRMED.**

### 3.5 Coverage and schema changes confounded with model changes

Subset host → full host, aggregate LR → LR490, CSE schema → CIDDS adapted
schema, host-imputed 2017, flow-derived DDoS host features: several apparent
model gaps are partly measurement gaps. The programme usually labelled these,
but headline comparisons still invite misreading. **Pattern: name the surface
in the same sentence as the number. STRONGLY SUPPORTED.**

## 4. Keep / discard ledger

| Keep | Discard / fence |
|---|---|
| Sustained-risk framing; persistence, per-day, quiet and onset reporting | Early-warning, MITRE-stage and zero-shot operating-point language |
| Day-level family-disjoint stress split; LOFO; predeclared gates; fresh confirmation | Exposed CSE test as holdout; validation as neutral selector |
| 30 s×10 grid and 49-dim aggregate+host+mask contract with degraded labelling | Packet24 pooled block and any packet stream without ADR-0080 reopening gate |
| Host behaviour features; delta channels; attention for episode economy | Onset weighting as onset fix; coverage-feature removal by test ablation |
| Matched LR490 + elastic-A, ridge-direct + ridge-iterated, persistence/damped controls | LR 0.012 comparator; F1 without alarm budget; pooled in-sample dev |
| Detached/separated dynamics-risk training principle | Joint reconstruction/KL/risk as dynamics proof |
| Ridge-anchored residual V2 dynamics candidate | ProbGRU/RSSM promotion claims; generated-state risk as serving head |
| Placebo, chance-null, reuse-disclosure and per-day uncertainty discipline | Day-bootstrap-only precursor claims at 1–2 days/family |

## 5. Remaining debt and open decisions

1. **Promotion/serving path for residual candidate:** successor ADR would need
   serving contract, risk head beating matched baselines by predeclared
   margin, quiet-state gate, calibration/false-alarm budget, shadow evaluation,
   registry gate and rollback (ADR-0084). None is authorised by the dynamics
   PASS alone.
2. **Packet C-coverage programme:** only under ADR-0080 reopening criteria;
   cost is extraction plus sealed/fresh surface. Current evidence does not
   earn it by default.
3. **Sensor health/live parity:** heartbeat, capture-drop, clock-skew,
   mixed-mask serving and full-coverage-equivalent live host extraction remain
   blockers for honest live challenger claims (`scoped_gap_audit.md` §§6–7).
4. **Evidence hygiene:** compact-state selection code, legacy pre-correction
   metrics, and research branches must stay labelled so future work does not
   cite them as settled positives.
5. **Dataset design:** any reopening needs independent benign regimes, strict
   onset episodes, repeated families across backgrounds, and a sealed/fresh
   partition designated before access. More stride-1 windows from the same
   campaigns would not retire the bounds recorded here.

## 6. Bottom line

The research history is not a straight line from LSTM to world model. It is a
sequence of increasingly honest constraints discovering which parts of the
problem are persistent, linear, representational, or simply unmeasured.
SentinelNet remains champion because its operating point survived those
constraints best. Ridge-residual dynamics is the one challenger form that
reproduced on fresh data. Packet, latent-RSSM, probGRU and generated-state
risk branches remain valuable as bounded negatives and substrate, not as
claims waiting for better wording.
