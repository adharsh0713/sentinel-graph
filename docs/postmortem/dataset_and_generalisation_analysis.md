# Dataset and generalisation analysis — SentinelGraph postmortem

Status: read-only diagnostic synthesis of existing reports and ADRs. No data
were reprocessed and no model was retrained for this document.

Confidence vocabulary: **CONFIRMED** = directly recorded in a cited report/ADR;
**STRONGLY SUPPORTED** = several independent recorded results point the same
way; **PLAUSIBLE** = mechanism consistent with the record but not isolated;
**UNKNOWN** = the retained evidence cannot decide it.

## Headline findings

1. **The binding sample size was never flows, packets, or windows. It was
   days, campaigns, families, and environments.** CSE-CIC-IDS2018 supplied
   16,232,929 processed flow rows, 10,571 thirty-second states and 10,381
   stride-1 sequences, but only 10 calendar days, one testbed, three training
   attack-family groups, two validation days from one web-attack regime, and
   five test onsets (`reports/milestone_1_day_summary.csv`,
   `reports/protocol_audit.json`, ADR-0002). **CONFIRMED.**
2. **The chronological 5/2/3 split is family-disjoint by construction, not a
   neutral time split.** Train contains brute force, DoS and DDoS; validation
   contains web attacks; test contains the 28 February quiet regime,
   infiltration and botnet. No test family was trained on (ADR-0014). This
   makes the split a hard unseen-family test and simultaneously makes
   validation a poor place to choose thresholds, checkpoints, calibration, or
   regularisation for test. **CONFIRMED.**
3. **There is no benign CSE day and almost no independent benign regime.**
   Every CSE day contains an attack campaign. Benign evidence is the
   pre-/post-campaign portion of the same ten emulated days. That is enough to
   estimate within-testbed false alarms, not normal behaviour on another
   network. **CONFIRMED.**
4. **Packet volume did not create packet information.** Two full-coverage
   passes each streamed 3,558 per-host entries / 353.41 GiB compressed;
   the packet pass observed 819,672,735 packets (ADR-0030, ADR-0042,
   `docs/packet-pipeline.md`). The tested packet representation was still one
   globally pooled 24-vector per 30 s state, with no direction, host
   conditioning, inter-arrival structure, or packet order. It subtracted
   value conditional on flow+host in every Stage 2 model class
   (`docs/research/packet_stage2_ablation_report.md`, ADR-0080).
   **CONFIRMED for that representation; UNKNOWN for packet information in
   general.**
5. **External evidence separates ranking transfer from operating-point
   transfer.** CIC-IDS2017 zero-shot ROC was 0.608–0.635 with 17–27% FPR
   (ADR-0029). CIC-DDoS2019 zero-shot ROC was 0.660, but F1 at 0.5 and alarm
   rate were both exactly zero (ADR-0069, ADR-0071). CIDDS-001 did not test
   zero-shot weights at all: it retrained the frozen form on week 1 and
   evaluated week 2, confirming dynamics (+8.0% vs binding ridge) while risk
   failed its gate (ADR-0083, ADR-0084). **CONFIRMED.**
6. **“More data” is an incomplete diagnosis.** More windows from the same
   campaigns would mostly add correlated sustained-attack examples. The
   scarce quantities are independent benign regimes, attack episodes/onsets,
   families seen under multiple normal backgrounds, capture-complete days,
   and environments. Several failures are also representation, label-support,
   threshold-transfer, or objective-mismatch failures that same-regime volume
   would not repair. **STRONGLY SUPPORTED.**

## 1. Dataset inventory: evaluated, adapted, and only considered

| Dataset | Role in programme | Environment / duration | Labels used | What it can and cannot prove |
|---|---|---|---|---|
| CSE-CIC-IDS2018 | Primary train/validation/exposed-test surface; flow CSVs all 10 days; PCAP host/packet extraction on 8 days | One emulated enterprise testbed; 10 capture days, mostly about 08:20–17:45 AST after timestamp correction, Tue 20 Feb 08:00–19:59 (ADR-0019) | Flow label collapsed to benign vs any attack; attack-flow fraction as intensity; family only diagnostically | Within-testbed sustained-risk and unseen-family behaviour. Cannot prove new-network, benign-regime, or early-warning generalisation |
| CIC-IDS2017 corrected release | Zero-shot cross-dataset test (R5); also an in-domain reference split | Similar CIC testbed lineage, 5 days, Monday benign, capture about 13:55–22:05 as recorded (ADR-0029, `reports/cross_dataset_r5.json`) | Same binary collapse; attempted-attack labels present in source | Weak ranking transfer and operating-point failure. Host block was imputed, so it is not a full-contract zero-shot test |
| CIC-DDoS2019 | External DDoS ranking/operating-point and adaptation tests (W3/W4) | Reflection/DDoS testbed, 2 days, about 09:18–17:36; 69.94M flows, attack-state prevalence 0.970 and 0.999 (ADR-0069) | DDoS subtype collapsed to any attack; intensity sensitivity analysis | Ranking under extreme prevalence/volume shift. Almost no benign-state identification: 29 benign h1 windows across both days |
| CIDDS-001 internal weeks 1–2 | Fresh form-and-protocol confirmation; all arms retrained on week 1, evaluated once on week 2 | OpenStack-emulated small business, four internal subnets, 7+7 calendar days on a 24 h grid; 8.45M + 10.31M flows (ADR-0083/0084) | Attacker/victim flows define attack state; portScan/pingScan/DoS/bruteForce families | Whether the residual-transition form and protocol reproduce in a second emulated environment. Not CSE weight, threshold, packet, or zero-shot transfer |
| CTU-13, UNSW-NB15, UGR'16, IoT-23, Bot-IoT, ToN_IoT, Edge-IIoTset, CICIoT2023, ISCX-2012, Kyoto, MAWI/CAIDA, DARPA | Considered from documentation only for fresh evaluation; not accessed | Various | Various | No empirical evidence. Rejection reasons are recorded in `docs/research/fresh_evaluation_stage6_assessment.md`; they must not be cited as evaluated negatives |

The distinction in the last row matters. Only CSE-CIC-IDS2018, CIC-IDS2017,
CIC-DDoS2019 and CIDDS-001 produced programme measurements. **CONFIRMED.**

## 2. CSE-CIC-IDS2018 anatomy

### 2.1 Days, campaigns, families and prevalence

The canonical split is train 14/15/16/20/21 February, validation 22/23
February, test 28 February and 1/2 March (ADR-0002, `docs/model-card.md`).
Sequences are 10 consecutive 30 s states at stride 1, never crossing a day;
targets are attack presence/intensity at +30/60/120/300 s.

| Partition/day | Dominant recorded family/regime | Flow rows | States | Sequences | h1 prevalence | h1 onsets | Empty states |
|---|---|---:|---:|---:|---:|---:|---:|
| Train 14 Feb | FTP/SSH brute force | 1,048,570 | 1,086 | 1,067 | 0.356 | 2 | 0 |
| Train 15 Feb | DoS GoldenEye/Slowloris | 1,048,575 | 1,144 | 1,125 | 0.105 | 5 | 0 |
| Train 16 Feb | DoS Hulk/SlowHTTPTest | 1,048,574 | 645 | 626 | 0.149 | 1 | 380 |
| Train 20 Feb | DDoS | 7,948,748 | 1,440 | 1,421 | 0.106 | 9 | 0 |
| Train 21 Feb | DDoS HOIC/LOIC-UDP | 1,048,575 | 722 | 703 | 0.151 | 2 | 414 |
| Val 22 Feb | Web brute force/XSS/SQLi | 1,048,566 | 1,097 | 1,078 | 0.120 | 103 | 0 |
| Val 23 Feb | Web brute force/XSS/SQLi | 1,048,575 | 1,112 | 1,093 | 0.179 | 90 | 0 |
| Test 28 Feb | Quiet regime | 613,071 | 1,138 | 1,119 | 0.238 | 2 | 0 |
| Test 1 Mar | Infiltration | 331,100 | 1,139 | 1,120 | 0.277 | 2 | 0 |
| Test 2 Mar | Botnet | 1,048,575 | 1,048 | 1,029 | 0.665 | 1 | 0 |

Sources: `reports/milestone_1_day_summary.csv`,
`reports/milestone_1_data_audit.md`, `reports/protocol_audit.json`, and the
family audit in `reports/data_quality_and_temporal_integrity_report.md`.
The early audit predates some canonical corrections and should be used for
campaign anatomy, not as the final metric surface.

Three structural facts follow:

- **Campaigns are day-confounded.** A family is not replicated across many
  independent normal backgrounds; in train, brute force has one day, DoS two,
  DDoS two. Family, date, benign background, capture artefacts and attack
  tooling move together. **CONFIRMED.**
- **Attack-state prevalence is not attack intensity.** Validation attack
  states have median 2–3 attack flows among roughly 800–1,000 flows (median
  intensity 0.003), whereas train attack-state intensity is about 0.11–1.0
  (ADR-0020). A binary “attack present” label therefore denotes a web-request
  trickle in validation and a flood or sustained compromise elsewhere.
  **CONFIRMED.**
- **Onset count is definition-sensitive.** There are 217 h1 benign→attack
  transitions in total, but 193 are validation web-attack flicker. Under the
  stricter precursor definition (first attack after at least 20 benign
  states), train+validation contain only 17 episodes: brute force 2, DoS 4,
  DDoS 4, web 7 (ADR-0065). The test surface has five onsets. Counting 193
  flicker transitions as 193 independent early-warning trials would be
  false precision. **CONFIRMED.**

### 2.2 Benign days, hosts and environment

- **Benign days:** none in CSE. Benign states are portions of attack days in
  one scripted/emulated environment. There is no held-out normal week, no
  second site, and no production background. **CONFIRMED.**
- **Hosts:** each PCAP day has roughly 440–450 per-host capture entries
  (ADR-0017). Full-coverage merging found 475 nodes: 474 internal hosts plus
  an external supernode (ADR-0037). The champion, however, was trained with
  subset host features from about 23 capture hosts/day plus peers; full
  coverage was a later challenger surface (ADR-0017, ADR-0023, ADR-0031,
  ADR-0037). Host identity itself is not a model input; host behaviour is
  summarised into 24 aggregate features.
- **Environment:** one address plan and capture arrangement. The offline
  host builder originally hardcoded the `172.31.` internal prefix; the live
  path is configurable, but a new network's offline features would have been
  silently misclassified before the later CIDR parameterisation
  (`docs/research/scoped_gap_audit.md` §6, ADR-0076). This is a concrete
  generalisation debt, not merely a modelling concern. **CONFIRMED.**
- **Duration:** ten partial capture days, not ten 24 h days. Diurnal normal
  behaviour, nights, weekends, maintenance, and long benign drift are largely
  outside the observed support. **CONFIRMED.**

### 2.3 Coverage: flow, host and packet are different surfaces

| Stream | Coverage actually obtained | Missing / imputed | Main validity limit |
|---|---|---|---|
| Flow aggregate24 | All 10 CSV days; 16.23M rows | Empty bins encoded as zero traffic; several files sit at the 1,048,575-row spreadsheet cap | Capture liveness in empty bins is assumed, not proven; flow-start binning misaligns long flows with packet presence |
| Host24, champion era | PCAP subset on 8/10 days, about 23 of ~440 capture hosts/day; median observed packet coverage 0.11–0.69 of flow-CSV volume by day (ADR-0023) | Tue 20/Wed 21 Feb train-mean imputed with mask 0 | Attacker/victim often outside subset; subset artefacts can masquerade as behaviour |
| Host24, full coverage | 3,558/3,558 entries over the same 8 days, coverage fraction 1.0 per processed day, ~820M packets (ADR-0030/0037) | Tue 20 (RAR) and Wed 21 still have no usable PCAP in the canonical surface | “Coverage 1.0” means entries processed, not proof of zero sensor packet loss; internal–internal packets are double-counted by design |
| Packet24 | Second 3,558-entry, 353.41 GiB pass; 819,672,735 packets observed (ADR-0042) | Same two DDoS train days constant-imputed; no live packet extractor | Global 30 s pooling destroys direction/order/IAT/per-host conditioning; several estimators are invalid or saturated (see §2.5) |
| Bounded C/D packet sample | 20 entries, ~1.46 GiB, 0.80–1.05% of capture packets/day (`docs/research/packet_stage2_ablation_report.md` §5) | About 4 of ~450 hosts/day, size-stratified but biased | Feasibility signal only; predeclared validity bound failed by about 10× |

The often-quoted “353 GiB processed” therefore needs three qualifiers:
compressed bytes streamed, eight rather than ten days, and extract-process-
discard aggregates rather than retained raw evidence. It does not imply
complete packet semantics. **CONFIRMED.**

### 2.4 Annotation and label support

- A state is attack-positive if at least one attack-labelled flow starts in
  that 30 s bin; intensity is the attack-flow fraction. Long attack flows
  label their start state, while packet/host features observe their packets
  in every state they span. This label/feature support mismatch is explicit
  in `docs/research/packet_research_forensic_audit.md` §4.9. **CONFIRMED.**
- Seven-plus attack families collapse to one binary target (ADR-0003). The
  family classifier trained on brute-force/DoS/DDoS had zero precision/recall
  for unseen infiltration/botnet and confidently labelled infiltration benign
  (mean confidence 0.996), so MITRE assignment correctly stayed candidate+
  abstention (ADR-0014). **CONFIRMED.**
- The precursor label audit found the first attack-labelled flow inside the
  onset state for all 17 strict episodes, with no labelled attack flow in the
  preceding 300 s (ADR-0065). That rules out one simple label-lag story for
  those episodes; it does not prove the underlying attacker action began at
  the label time, because unlabelled reconnaissance or packet activity could
  precede the first labelled flow. **STRONGLY SUPPORTED / UNKNOWN**
  respectively.
- Stage labels were never ground truth. The later stage work used elapsed
  episode-phase proxies; progression forecasting lost badly to persistence
  and base rate (ADR-0067). Treating elapsed time as MITRE stage would be an
  annotation-category error. **CONFIRMED.**

### 2.5 Capture and processing failures

1. **Twelve-hour timestamps.** Processed CSVs encode afternoon as 01:00–07:59.
   Before correction, afternoon preceded morning and false empty bins were
   inserted; sequences fell from 13,822 to 10,381 after the fix and the old
   LSTM headline F1 ~0.71 was retired (ADR-0019). Any pre-correction result is
   historical only. **CONFIRMED.**
2. **Spreadsheet-cap / truncation pattern.** Seven day files contain exactly
   or nearly 1,048,575 rows. Fri 16 Feb has 380 empty states among 645 and
   Wed 21 Feb 414 among 722 (`reports/milestone_1_day_summary.csv`;
   `docs/model-card.md`). Whether every such bin is true zero traffic,
   truncated export, or capture absence cannot be decided from the CSVs.
   Encoding them as observed zeros is an assumption with regime-specific
   impact. **CONFIRMED as artefact; UNKNOWN as cause per bin.**
3. **Missing PCAP days are not random.** The two days without usable PCAP are
   both DDoS train days. Packet/host models therefore learned those blocks
   from brute-force/DoS train days and were evaluated on web/infiltration/
   botnet regimes. Stage 2 later showed the packet negative survives on the
   clean covered surface, so imputation was a real defect but not the cause
   of that negative (ADR-0080). **CONFIRMED.**
4. **Capture-observed counting.** Internal–internal packets appear in two
   per-host captures and count twice; internal–external packets count once.
   Pooled packet/host statistics are topology-weighted. Scan and
   retransmission counters are within-entry only and undercount across
   captures (ADR-0038, forensic audit §4). **CONFIRMED.**
5. **Packet estimator defects.** Retransmission fraction median 6–8% is not
   credible as pure LAN retransmission; the estimator never expires seen
   sequence tuples and lacks ACK tracking. TCP window is unscaled, fragment
   payload can be parsed as transport header, VLAN/IPv6/non-IP packets are
   silently skipped, and truncated captures are not detected
   (`docs/research/packet_research_forensic_audit.md` §§3–4). **CONFIRMED.**
6. **Saturated/dead packet features.** `log_window_max` is at its ceiling in
   99.5% of dev states; fragmentation is zero in 73.6–84.4%; payload features
   correlate about ±0.87–0.90 with host `small_packet_frac`. The block added
   variance and redundancy more than conditional information. **CONFIRMED.**
7. **Retention-record failure.** ADR-0042 originally said no raw PCAP was
   retained; 267 orphaned `_tmp_*.pcap` files totalling 70.922 GiB in fact
   survived, were inventoried, and were deleted under ADR-0085. Derived
   results were unaffected, but provenance language had to be corrected.
   **CONFIRMED.**
8. **Sensor-death ambiguity in live use.** A covered-but-empty bin emits zero
   state with mask 1; dead capture, stalled Zeek, or silent exporter can look
   like a quiet network. No heartbeat/capture-drop/clock-skew signal is
   ingested (`docs/research/scoped_gap_audit.md` §7). This bounds any live
   generalisation claim independently of offline metrics. **CONFIRMED.**

## 3. External surfaces in detail

### 3.1 CIC-IDS2017: ranking weakens, threshold collapses

CIC-IDS2017 has a genuinely benign Monday and four attack days, 967–1,016
states/day, h1 prevalence 0.183 and 153 onsets; attacks toggle much more than
CSE's sustained blocks (ADR-0029). Zero-shot from CSE, with CSE validation
thresholds unchanged:

- GRU aggregate: F1 0.273, FPR 0.174, ROC 0.608, PR 0.232, ECE 0.122.
- SentinelNet with host block mean-imputed/degraded: F1 0.348, FPR 0.274,
  ROC 0.635, PR 0.275, ECE 0.186.
- Persistence h1 F1 was 0.826, again showing sustained-label autocorrelation
  rather than foresight.

The in-domain 2017 reference (train Mon–Wed, validate Thu, test Fri) also
failed (GRU F1 0.180, ROC 0.540), because Friday families were unseen and
Thursday validation was quiet web/infiltration. Cross-dataset weakness is
therefore partly the same family-disjoint split disease, not only domain
shift; the FPR blow-up is nevertheless a genuine transfer failure.
**CONFIRMED.**

### 3.2 CIC-DDoS2019: a prevalence-saturated ranking surface

The two days contain 19.88M and 50.06M flows but only 52,561 and 56,863 benign
flows. Attack-state prevalence is 0.970/0.999; benign h1 windows total 29.
Exact-duplicate flows dropped were 482,799 on the November day and zero on
December (ADR-0069, `reports/ddos_external.json`).

Zero-shot SentinelNet49 ROC was 0.577/0.821 by day, pooled 0.660, while
F1@0.5 = 0 and alarm rate = 0. On the better-identified intensity≥0.5 surface,
ROC was 0.690/0.767. Feature shift was large: median `byte_rate_mean`
4.96M/11.06M externally vs 0.19M in CSE train; median log distinct sources
about 2.2–2.3 vs 7.2, reflecting few reflectors rather than the CSE host
population (ADR-0069). W4 showed the asymmetry cleanly: CSE→external alarms
never; external→CSE alarms always; cross-fit alarm-rate thresholds fix
neither because target scores sit below the source 10% quantile in one
direction and source thresholds are saturated in the other (ADR-0071).

One labelled external day partially rescued the operating point (F1 0.265)
without improving ranking. That is evidence for local threshold/calibration
data, not for a general DDoS detector. **CONFIRMED.**

### 3.3 CIDDS-001: fresh environment, adapted schema, retrained form

CIDDS-001 internal week 1/week 2 gives 7+7 days, 20,027 windows each, four
documented subnets, scripted benign behaviour, and exact-by-construction
internal labels. Documented artefacts were retained as predeclared: OpenStack
failure on 22 March and DST gap on 26 March (ADR-0083,
`docs/research/fresh_evaluation_stage6_assessment.md`). Eval prevalence by day
was 0, 0.315, 0.289, 0, 0, 0.599, 0.599: only four attack-bearing eval days,
and portScan dominated positives (ADR-0084,
`reports/fresh_confirmation_stage67.json`).

Schema adaptation is material: unidirectional NetFlow direction replaces
bidirectional fwd/bwd split; OR-concatenated flag presence replaces flag
counts; host features are flow-derived; `coverage_ratio` is constant 1; there
is no PCAP. Therefore:

- Dynamics PASS (+8.0% vs ridge-iterated, day-clustered CI [+6.4%, +8.8%])
  validates the residual-transition **form** in a second emulated
  environment. **CONFIRMED.**
- Risk FAIL (hybrid 0.8429 vs elastic-A 0.8843; standalone 0.8849 tie) shows
  dynamics value does not automatically become risk value. **CONFIRMED.**
- Packet value remains a CSE bound, not a fresh result, because CIDDS has no
  PCAP. **CONFIRMED.**
- Zero-shot CSE weights/thresholds remain untested on CIDDS by design.
  **CONFIRMED.**

## 4. Effective sample size

### 4.1 Why nominal counts overstate evidence

Four dependence mechanisms stack:

1. **Window overlap.** Adjacent sequences share 9 of 10 history states. A
   20-state dynamics window shifted by one state shares 19 of 20 states.
   Horizons from the same origin share history and overlapping futures.
2. **Repeated flows and hosts.** Millions of flows are generated by the same
   tools, hosts, victims and campaign scripts. A flood flow is not an
   independent draw of “attack behaviour”; it is another packet/flow from the
   same episode.
3. **State autocorrelation.** Recorded lag-1 autocorrelation means are about
   0.699 aggregate, 0.798 host and 0.549 packet (ADR-0044). Sustained attack
   labels persist for hours; persistence h1 F1 on CSE test is 0.996
   (ADR-0075).
4. **Campaign/day/environment clustering.** Family, benign background,
   capture quality and date are confounded. Resampling windows while holding
   days fixed understates uncertainty; the precursor placebo proved this
   empirically when benign pseudo-onsets also produced “positive” day-
   bootstrap results (ADR-0065).

A useful mental model is hierarchical: environment → day → campaign/episode →
host/tool → state → flow/packet. Evidence about generalisation is limited by
the highest level relevant to the claim. Adding lower-level units improves
within-cluster precision, not across-cluster validity. **STRONGLY SUPPORTED.**

### 4.2 Estimated independent units by task

These are order-of-magnitude design units, not a single formal ESS statistic.
Where the record gives an exact cluster count, that count governs.

| Task / claim | Nominal units | More honest independent units | Basis and confidence |
|---|---:|---:|---|
| CSE sustained-risk ranking within same regimes | 10,381 sequences; 2,433 h1 positives | 10 days; about 17 strict train+val episodes plus 5 test onsets; benign stretches are day-bound | **CONFIRMED** counts; episode total is definition-dependent |
| CSE sustained-risk generalisation to unseen family | 3 test days / 3,268 windows | 2 quiet regimes + 1 loud botnet day; effectively 3 day-clusters, 2 of them quiet | Per-day F1 0.232/0.195/0.966 shows pooled headline is one loud day (ADR-0075). **CONFIRMED** |
| Threshold / calibration transfer | 2,171 validation windows | 2 validation days, 1 family regime, prevalence 0.150 vs test 0.386 | Threshold rules all failed predeclared criteria (ADR-0020). **CONFIRMED** |
| Early warning / onset | 217 h1 transitions | 17 strict train+val episodes (13 with host/packet); 5 test onsets | 193 validation transitions are flicker within web campaigns (ADR-0065). **CONFIRMED** |
| Family / MITRE classification | Thousands of attack windows | Train 3 family groups on 5 days; validation 1 group; test unseen groups | Zero test-family precision/recall (ADR-0014). **CONFIRMED** |
| Transition dynamics, CSE dev | 2,171 validation windows; transition subset is a fraction of them | 2 validation days in one inverted web regime; per-day consistency is the honest unit | Stage 2/4 reports explicitly call 2-day CIs degenerate. **CONFIRMED** |
| Transition dynamics, CIDDS fresh | 20,027 eval windows | 7 eval days, 4 attack-bearing; day-clustered CI is meaningful but still one environment | +8.0% CI [+6.4%, +8.8%] (ADR-0084). **CONFIRMED** |
| Quiet-state dynamics | Most windows | Benign stretches within 10 CSE days or 14 CIDDS days; no CSE benign day | Quiet MAE comparisons are precise within regime, weak across regimes. **STRONGLY SUPPORTED** |
| Packet incremental value | 819.7M packets; 5,084 dev covered states in forensic audit | 3 packet-covered train days, 2 validation days, no DDoS packet train support | Packet negative is strong for pooled block on that surface, weak as a universal packet claim. **CONFIRMED** |
| Cross-network generalisation | 4 datasets touched | 3 emulated environment lineages actually measured for transfer/form; only 2 zero-shot external surfaces, one prevalence-saturated | CSE→2017 and CSE→DDoS2019; CIDDS retrained form. **CONFIRMED** |
| Calibration on a new network | Thousands of scores | Zero labelled deployment-regime days in the zero-shot tests | Recalibrators fitted on validation failed adoption criteria (ADR-0028). **CONFIRMED** |

For a rough overlap-only correction, non-overlapping 10-state histories would
reduce 10,381 sequences to roughly one thousand history blocks before even
accounting for campaign autocorrelation; non-overlapping 20-state dynamics
spans would be roughly five hundred. Those are still optimistic because
adjacent blocks inside a multi-hour campaign are not independent. The
campaign/day counts above are the safer planning units. **PLAUSIBLE** as an
order-of-magnitude illustration, not a reported statistic.

### 4.3 Uncertainty consequences already observed

- Three test days give h1 F1 day-bootstrap CI [0.195, 0.966], which mostly
  restates per-day spread (ADR-0075).
- Two validation days make day-clustered CIs degenerate; Stage 2 and Stage 4
  reports therefore foreground per-day deltas.
- About 69 model/configurations, over 130 including threshold/calibration/
  operating variants, were evaluated on the same CSE test days. Winner gaps
  on that surface are upper-bound same-test comparisons (ADR-0055).
- Precursor day-bootstrap CIs excluded chance on benign placebos; episode-
  cluster intervals were materially wider (ADR-0065).

The programme's later discipline—predeclared gates, per-day reporting,
placebos, fresh CIDDS confirmation—was a direct response to these limits.
**CONFIRMED.**

## 5. Regime shifts

| Shift axis | Train → validation | Validation → test | CSE → external | Consequence |
|---|---|---|---|---|
| Family | Brute/DoS/DDoS → web | Web → quiet/infiltration/botnet | 2017 portscan/heartbleed; DDoS reflection subtypes; CIDDS scan/DoS/brute | Family-specific signatures do not transfer; MITRE/stage claims fail |
| Prevalence | h1 0.172 → 0.150 | 0.150 → 0.386; botnet day 0.665 | 2017 0.183; DDoS2019 0.970/0.999; CIDDS eval days 0–0.599 | F1, PR-AUC, ECE and alarm rate are not comparable without prevalence context |
| Intensity | Train attack intensity ~0.11–1.0 → validation median 0.003 | Quiet test days partially visible; botnet loud | DDoS2019 any-attack label saturates; intensity≥0.5 is better identified | Binary label changes meaning across regimes |
| Volume | DDoS days carry extreme flow counts; 20 Feb alone 7.95M rows | Botnet day dominates pooled test | DDoS2019 byte-rate medians 26–58× CSE train median | Volume features can drown quiet attacks or saturate scores |
| Host/protocol mix | Host block missing on DDoS train days; subset coverage in champion era | Full host coverage on test days in later arms | Few reflectors in DDoS2019; CIDDS flow-derived host features; 2017 host imputed | Host signal and coverage artefacts shift together |
| Normal background | Same testbed, different days/campaigns | Same testbed, later dates | Different testbeds, scripted users, capture hours | Benign score distribution moves; FPR/calibration fail first |
| Capture/schema | 12 h timestamps corrected; spreadsheet-cap days; PCAP gaps | Same CSE artefacts, different days | Older CICFlowMeter, rename-only mapping, unidirectional NetFlow, OR flags | Apparent model shift can be measurement shift |
| Temporal structure | Sustained blocks → web flicker (193 onsets) | Flicker → sustained quiet/loud blocks (5 onsets) | 2017 toggling (153 onsets); CIDDS portScan-dominated positives | Persistence reward and onset difficulty invert by regime |

Sources: ADR-0014, ADR-0019, ADR-0020, ADR-0029, ADR-0069, ADR-0071,
ADR-0083/0084, `reports/protocol_audit.json`.

The central pattern is **ranking transfers partially; score location does
not**. ROC often stays above chance while thresholds, ECE, FPR and alarm rate
collapse or explode. Adaptive unlabeled thresholding did not repair this
uniformly: no predeclared trailing-window rule stayed within 0.03 F1 of the
matched-alarm oracle on all LOFO folds, and realised alarm overshot target in
8 of 9 primary cells (ADR-0073). Calibration is therefore a local-data
requirement, not a post-processing trick. **CONFIRMED.**

## 6. Failure attribution

| Failure | Overfit / variance | Regime shift | Scarcity of independent units | Feature / representation loss | Objective or label mismatch | Annotation / capture artefact | Verdict |
|---|---|---|---|---|---|---|---|
| Quiet attacks missed by aggregate models | Secondary | Major: validation/test families unseen | Major: few quiet episodes | **Primary:** 10×24 volume aggregates drown 2–3 attack flows/state | Binary label treats trickle and flood alike | Flow-start support mismatch contributes | Representation + shift, not architecture size. Host features tripled quiet h1 at full coverage (ADR-0037). **STRONGLY SUPPORTED** |
| Onsets 0/5, no early warning | Not primary | Major | **Primary:** 5 test onsets, 17 strict dev episodes | **Primary:** 30 s pooled states show flat pre-onset risk; finer aggregate resolutions also failed | Sustained-risk loss rewards persistence, not emergence | Label audit rules out simple labelled-flow lag for strict episodes | No precursor established at this representation/episode count; existence in raw packets remains **UNKNOWN** |
| Threshold transfer failure | Checkpoint/threshold selection on 2 val days adds variance | **Primary:** prevalence, intensity, family all move | **Primary:** 2 validation days | Scores saturate / invert by regime | FPR-cap is an alert-budget policy, not a validated operating point | Coverage/mask differences contribute | Both model-ranking and threshold failure (ADR-0020). **CONFIRMED** |
| Calibration failure | Recalibrator overfits validation prevalence | **Primary** | No deployment-regime labels | Host features improve ranking but worsen ECE | BCE + class weighting does not guarantee calibrated probabilities under shift | — | Temperature/Platt/isotonic from validation failed criteria (ADR-0028). **CONFIRMED** |
| Packet block negative | **Major:** added-input variance, seed sd 0.15–0.20 in ADR-0042 arms | Major: no DDoS packet train support, web validation | 3 covered train days | **Primary:** pooled moments duplicate flow/host and destroy direction/order/IAT | Packet presence vs flow-start label support mismatch | Retrans/scan/window estimator defects; saturation/redundancy | Negative for pooled packet24 conditional on flow+host; not proof packet data are useless. **CONFIRMED** |
| GNN not earning place | Seed instability | Family-disjoint test | Subset hosts miss participants | 30 s graph snapshots may be too coarse; full coverage still failed | Risk objective dominated by loud sustained windows | Subset then full coverage; double-counting | Coverage was not the sole bottleneck: full-coverage GNN F1 0.134 (ADR-0037). **CONFIRMED** |
| RSSM v1–v3 dynamics failure | **Major:** latent/reconstruction variance | Validation selection regime | Few independent transitions | Latent bottleneck + broad decoder | **Primary:** reconstruction/KL/risk objectives competed with free-running transition MAE | Compact-state selection not independently auditable from code | Objective/representation mismatch before data scarcity. **STRONGLY SUPPORTED** |
| ProbGRU losing to ridge/LR | **Major:** sampled rollout variance, quiet tax | Validation inverted regime | Dev only; no sealed surface | Observation-space distribution still relearns near-linear dynamics | NLL + sampled rollout vs MAE/PR-AUC gates | Coverage-ratio degeneracy | Anchoring to ridge later removed the failure mode. **STRONGLY SUPPORTED** |
| Generated-state risk tie/fail | Readout seed instability on CIDDS | Fresh prevalence/separability differ sharply | 4 attack-bearing CIDDS eval days | Generated trajectory adds little conditional on observed 490 features | Dynamics MAE ≠ risk ranking | Adapted CIDDS schema | Dynamics value does not imply risk value. **CONFIRMED** |
| Cross-dataset operating-point death | Source-regime score saturation | **Primary:** volume, host, prevalence, normal background | 2 DDoS days / 29 benign windows; 5 2017 days | Host imputation or flow-derived host adaptation | Fixed threshold/F1 under prevalence saturation | Schema/capture differences | Local labelled data required. **CONFIRMED** |
| MITRE/stage failure | Family classifier memorises train families | **Primary:** unseen families | 1–2 days/family | Aggregate state lacks stage telemetry | Elapsed-phase proxy ≠ MITRE stage | No stage ground truth | Candidate+abstention is the honest ceiling. **CONFIRMED** |

### What more data would and would not fix

More of the **same** CSE windows would likely improve within-regime ranking
precision and seed stability. It would not, by itself, create benign regimes,
unseen-family support, packet direction/order, stage labels, deployment
calibration, or independent onsets. **STRONGLY SUPPORTED.**

Data that would change the evidence class are: multiple environments with
benign-only periods; repeated families across different normal backgrounds;
many strict onset episodes with packet/host coverage; capture-health and
drop counters; label support aligned to packet presence; and a sealed
partition designated before access. That is a different dataset design, not
a larger stride-1 window count. **PLAUSIBLE** as a design inference from the
failure modes above.

## 7. Bottom line

SentinelGraph's dataset evidence supports sustained-risk forecasting inside
emulated regimes, host-behaviour value for quiet attacks, and a
ridge-anchored residual transition form that reproduced on fresh CIDDS-001.
It does not support early warning, MITRE stage accuracy, zero-shot operating
points, transferable calibration, or a packet stream from the tested pooled
representation.

The generalisation failure is not a single cause. It is the compound of
family-disjoint day confounding, almost no independent benign/onset units,
prevalence and intensity shift, representation loss at 30 s pooling, label
support mismatch, capture artefacts, and objectives that reward persistence.
Any future claim should state which of those axes it has actually varied;
otherwise a larger nominal sample size will only make the same bound look
more precise.
