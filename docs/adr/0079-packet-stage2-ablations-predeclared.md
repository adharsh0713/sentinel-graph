# ADR-0079: Packet Research Programme 2, Stage 2 — predeclared ablation protocol

Date: 2026-12-26. Status: Accepted (predeclaration; written and committed
before any Stage 2 model was trained). Champion `sentinelnet-ens5-v1`
untouched, no promotion path in this stage. Builds on Stages 0+1
(`docs/research/packet_research_forensic_audit.md`,
`reports/packet_forensic_diagnostics.json`).

## Surfaces and hard rules

- Dev only. Exposed test days 28 Feb–2 Mar 2018 are never loaded for
  selection, confirmation, or any statistic in Stage 2/3.
- Primary matched surface: train = packet-covered train days
  14/15/16 Feb, validation = 22/23 Feb. Identical splits, windows
  (10 × 30 s states), targets (attack presence at +1/+2/+4/+10 steps =
  30/60/120/300 s) for every arm. This avoids the ADR-0042 defect in
  which 2/5 train days (incl. DDoS 20 Feb) contributed a constant
  imputed packet vector.
- Sensitivity surface (labelled, secondary): full 5-day train with
  20/21 Feb host+packet train-mean imputed + mask 0, exactly the
  ADR-0042 handling, LR and GRU arms A/B only. It measures the
  imputation effect; it is not the selection surface.
- Everything is exploratory: validation is 2 web-attack days, regime
  inverted vs train (ADR-0052), packet train support is 3 days with no
  DDoS/infiltration/botnet packet behaviour. No early-warning, MITRE,
  or calibration claim may be drawn. Negative results are preserved
  with the same prominence as positive ones.
- The 267 orphaned `_tmp_*.pcap` files (70.9 GiB) in
  `data/packet_features_full/` are not deleted and not used as a corpus
  (biased subset, owner decision pending). Noted here and in Stage 3
  docs only.

## Arms (identical windows/targets; channel blocks per 30 s state)

- A: flow aggregate 24 + host 24 + coverage mask = 49 channels
  (matched LR = 490 flattened features, ADR-0054/0055 representation).
- B: A + packet 24 = 73 channels.
- E: packet 24 only.
- F: flow 24 + packet 24 + mask = 49 channels (no host).
- G (context arm): flow 24 + mask = 25 channels, so F vs G isolates
  packet-without-host and A vs F isolates host-vs-packet at equal dim.

Model classes per arm where feasible: logistic regression, random
forest, XGBoost (flattened 10 × channels, one model per horizon), and
temporal GRU (multi-horizon heads, 5 seeds 42/1/7/123/2024, ensemble
mean reported with per-seed spread). GRU comparable-parameter rule:
learned linear projection of channels to 32, then identical 2-layer
GRU hidden 64 + heads for every arm; only projection parameters differ
and total parameter counts are reported per arm. Tabular hyperparameters
fixed across arms before running (LR C=1.0 balanced; RF 400 trees,
min_samples_leaf=5, balanced subsample; XGB 400 trees depth 4,
lr 0.05, subsample/colsample 0.8, scale_pos_weight from train
prevalence). No validation-driven tuning anywhere; the only tuned
probe (below) selects on train-internal leave-one-day-out CV.

## Metrics (predeclared)

- Primary: sustained-risk PR-AUC, mean over the 4 horizons, on
  validation. Reported per horizon and per validation day.
- Secondary: ROC-AUC, Brier, ECE (10 equal-width bins), FPR and false
  alarms per benign-hour at the fixed 0.5 threshold (benign-hour =
  benign sequences × 30 s; overlapping windows, so this is an
  alert-rate proxy, labelled as such), plus alarm rate.
- Uncertainty: day-clustered bootstrap over the 2 validation days is
  degenerate by construction; per-day values are primary and the
  degenerate interval (min–max of day-resampled means) is reported
  only to show that degeneracy. Paired per-day deltas B−A are the
  honest comparison unit. GRU: 5-seed mean ± sd per arm.

## Audit ranked probes

1. **Volume-residualised retransmission probe (decides H2).** Arms:
   A, A+raw retrans group (2 channels), A+residualised retrans group.
   Residualisation: ridge regression of each retrans feature on host
   volume features (`log_coverage_packets`, `log_distinct_src_all`,
   `log_active_src_hosts`, `log_edge_count`) + flow `total_packets_sum`
   (log1p), fit on covered train states only, applied to validation.
   H2 (retrans = volume/duplication proxy) is supported if raw adds
   value over A but residualised does not, or if neither adds; H2 is
   rejected only if residualised retains a per-day-consistent gain.
2. **Regularised/subset packet probe (decides H3).** (a) Elastic-net
   LR on B with C chosen by leave-one-train-day-out CV on covered
   train (never validation). (b) Mechanical subset rule computed on
   covered train only: drop packet features with zero-fraction > 0.5,
   modal mass > 0.9, or |Spearman vs any host feature| > 0.85; LR on
   A+surviving subset. H3 (added-input variance drove the drop) is
   supported if regularised/subset recovers to ≥ A while plain B < A;
   rejected if all variants degrade monotonically vs A.

## Group ablation / conditional permutation

Packet groups as in Stage 1: ttl(4), window(4), frag(3), payload(5),
scan(4), retrans(2), proto_mix(2). (a) Conditional permutation within
validation day (20 reps, joint 10-state block) on LR-B and on the
GRU-B seed ensemble. (b) Leave-one-group-out retrain, LR only.

## Transition ablations (scoring groups/weights predeclared here)

Windows are grouped by (attack in last observed state, attack at +1):
sustained-benign (0,0), onset (0,1), offset (1,0), sustained-attack
(1,1). Per group and horizon: n, prevalence, mean score, Brier for
arms A and B (LR and GRU ensemble). Composite transition score =
weighted mean Brier with weights fixed now: onset 0.40,
sustained-attack 0.30, offset 0.20, sustained-benign 0.10 (onset
weighted highest because it is the operationally decisive group; this
is a scoring convention, not an early-warning claim — onset group
here means attack starts in the next state, scored after observing
the current one). Error separation: A-group Brier = flow/host error;
(B−A) group Brier delta = packet-attributable error change. No group
or weight may be changed after seeing results.

## Arms C and D (bounded re-extraction; feasibility-capped)

C: 5 s subwindows within each 30 s state, 6 ordered summaries per
state (intensity, TCP flag/transition rates, IAT, burst, port/host
exploration, header moments). D: bounded packet-event sequence
(capped events per state, small GRU). Both only via targeted bounded
re-extraction from the official CSE-CIC-IDS2018 bucket for dev days,
extract-process-discard, smallest/representative entries, documented
manifest, effort capped. Predeclared validity bound: if the sampled
entries cover too small/biased a share of capture traffic for the
summaries to represent state-level behaviour (coverage fraction and
per-state packet counts reported), C/D are reported as feasibility +
temporal shuffle/reverse diagnostic on what exists, not as matched
ablations, and no incremental claim is made from them. Temporal
shuffle/reverse of subwindow order is run if C exists in any form:
if shuffling does not hurt, ordering carries no measured value at
this coverage.

## Stage 3 (architecture selection)

`docs/research/packet_aware_architecture.md` + ADR: representation and
fusion choice (gated/concat first; multi-rate only if C/D earns it),
coverage/degraded mode, latency/memory/missingness, complexity
retained only if it earns its place. If packet adds nothing on the
primary surface, the architecture decision is explicitly "no packet
stream", recorded honestly; champion unchanged either way.
