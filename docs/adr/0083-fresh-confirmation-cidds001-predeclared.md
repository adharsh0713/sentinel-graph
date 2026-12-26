# ADR-0083: Stages 6+7 predeclared — fresh confirmation on CIDDS-001

Date: 2026-12-26. Status: Accepted (protocol frozen and committed
**before first data load**; champion `sentinelnet-ens5-v1` untouched,
no promotion even on PASS — promotion is an owner decision after this
programme; no live change). Candidate identification and provenance:
`docs/research/fresh_evaluation_stage6_assessment.md` (documentation/
metadata only; one metadata HEAD against a stale cited URL, 404, no
body fetched). Exposed CSE test never loaded. CIC-IDS2017/CIC-DDoS2019
already examined, not fresh, not used.

## What is being confirmed (and what is not)

Dev evidence (ADR-0082): ridge-anchored residual transition V3
(hurdle, predeclared primary) transition MAE 0.3671 vs ridge-direct
0.4046 (+9.3%, gate ≥5% PASS on dev, per-day consistent); V2
(rollout-loss, no hurdle) 0.3642 (+10.0%) observed post-hoc; risk
standalone 0.1801, hybrid 0.1873 vs LR490 0.1871 (+0.0002) and
elastic-A 0.1639; packet gate FAIL bound (ADR-0080).

This ADR freezes a **form-and-protocol confirmation** on fresh data:
the successor candidate form and every training/evaluation choice are
fixed here; all arms are trained on the fresh train partition only and
evaluated **once** on the fresh eval partition. Zero-shot transfer of
CSE-trained weights is **not** gated and not run: the CIDDS schema is
an honest adaptation (below), so CSE weights/standardisation are not
commensurate, and prior zero-shot bounds (R5/W4/G3/G4: ranking
partially transfers, operating point does not) already cover that
claim. Comparator training is therefore **on fresh train**, identical
for candidate and baselines. No retuning, re-slicing, seed selection,
or threshold selection on eval, beyond the predeclared reporting
below. Interrupted-before-report reruns must be identical and are
disclosed; the runner refuses to overwrite an existing confirmation
report (run-once guard).

## Source, version, manifest, hashes

- Dataset: CIDDS-001 (Ring et al. 2017), official page
  https://www.hs-coburg.de/cidds/ , archive labelled "CIDDS-001
  (384 MB, ZIP)". Exact href resolved from that page at download time
  and recorded in the run manifest before parsing.
- Only two archive members are extracted and parsed: the OpenStack
  (internal) week1 and week2 traffic CSVs
  (`CIDDS-001-internal-week1.csv`, `CIDDS-001-internal-week2.csv` per
  technical-report naming; if member names differ, the internal
  week1/week2 members are identified by name pattern and recorded).
  External-server files, weeks3–4, attack logs, client confs/logs are
  **not extracted** (weeks3–4 internal are benign-only by documented
  design and stay untouched).
- SHA-256 of the archive and of each extracted CSV is computed on
  download/extraction **before any parsing or label inspection** and
  recorded in `reports/fresh_confirmation_stage67.json` manifest.
  Extract-process-discard: raw archive/CSVs deleted after state
  build; derived state arrays + hashes retained under
  `data/fresh_cidds001_cache/` (gitignored). Re-download for a
  diagnose-fix must hash-match the manifest or the run is void.
- Terms: openly available, cite Ring, Wunderlich, Grüdl, Landes,
  Hotho, "Flow-based benchmark data sets for intrusion detection",
  ECCWS 2017. Citation recorded in final reports.

## Partitions, days, labels

- Train = internal week1; eval = internal week2 (chronological;
  documented attacks in both). No other partition exists.
- States: 30 s bins on a full calendar-day grid (2,880/day), flow
  assigned by start time (`Date first seen`), empty bins are explicit
  zero states. Windows: 20 consecutive states within one calendar
  day, stride 1 (10 history + 10 future), exactly as Stages 4+5.
- Day inclusion rule (frozen, label-blind): a calendar date is
  included iff its first-to-last flow span that date is ≥20 h;
  excluded dates are counted and disclosed. Eval must retain ≥5
  included days or confirmation verdicts are INCONCLUSIVE by
  construction (documented artefacts 22 Mar failure / 26 Mar DST are
  kept as zero-state gaps if their dates pass the span rule; same for
  all arms).
- State label: attack present iff ≥1 flow starting in the state has
  Class in {attacker, victim}; intensity = attack-flow fraction.
  Sustained label at horizon k = attack presence in state end+k;
  onset = sustained and no attack in last observed state. Families:
  AttackType in {portScan, pingScan, dos, bruteForce} of attack flows
  in the target state (per-family risk = windows whose target is
  benign or that family).

## Feature builder (frozen adaptation, revision fresh-cidds001-v1)

Input per flow: Src/Dest IP token, Src/Dest Port, Proto, Date first
seen, Duration (s), Bytes, Packets, Flags (OR-concatenated TCP flag
string), Class, AttackType. Parser tolerances frozen now: column
names matched case/space-insensitively against the technical-report
names and nfdump variants (Src IP Addr/Dst IP Addr/Src Pt/Dst Pt);
Bytes/Packets accept plain numbers or K/M/G suffixes (×1e3/1e6/1e9);
Duration numeric seconds (if `mm:ss.sss`-style strings appear, parse
as minutes:seconds and disclose); unparseable rows dropped and
counted. Internal host = IP in 192.168.100.0/24, 192.168.200.0/24,
192.168.210.0/24, or 192.168.220.0/24; every other token (anonymised
public, OPENSTACK NET, DNS, EXT SERVER, ATTACKER*) is external.

Aggregate24: identical names/order/aggregation (mean/sum/max per
STATE_AGGREGATIONS) as CSE. Per-flow derivations: total_packets =
Packets; total_bytes = Bytes; avg_packet_size = Bytes/Packets;
fwd_packets = Packets if src internal else 0, bwd_packets = Packets
if src external and dst internal else 0 (direction-of-record
adaptation for unidirectional NetFlow; internal-internal and
external-external count as fwd); fwd_ratio = fwd_packets/Packets,
bwd_ratio likewise; byte_rate = Bytes/max(Duration,1e-3),
packet_rate = Packets/max(Duration,1e-3); syn/ack/rst_rate =
flag-presence(0/1)/Packets (OR-flags adaptation; CSE used counts);
flow_duration = Duration. Empty state = all-zero aggregate block.

Host24: identical names/order as CSE, computed from flow records:
active src/dst = distinct internal src/dst hosts; distinct src/dst
all = distinct tokens; new src/edges = first appearance within the
calendar day (per-day reset, state order); edge = distinct
(src,dst) token pair; fan-out/in max = max distinct dst per src /
src per dst; max_host_packet_share = max src packet sum / state
packet sum; syn/rst_ratio_host_max = max over src of
(flag-presence flow count)/(src packets+20), clipped [0,1];
external_peers_max = max over internal src of distinct external dst
(and symmetric external src per internal dst, max of both, mirroring
CSE); dst_port_entropy / distinct dst ports from flow counts per dst
port (port 0 excluded); rare ports = CSE RARE_PORTS set,
rare_port_packet_frac packet-weighted, rare_port_hosts distinct src;
small_packet_frac = packet-weighted share of flows with
Bytes/Packets < 128; burstiness_cv = CV of flow-start counts in 1 s
sub-bins; syn_noack_frac = packet-weighted share of flows with SYN
present and ACK absent; log_coverage_packets = log1p(state packets);
coverage_ratio = 1.0 constant (full flow coverage; degenerate,
disclosed). Mask = 1 for every state. Empty state = all-zero host
block except coverage_ratio=1.

Standardisation: train-day states mean/std (std<1e-6 → 1), unclipped
evaluation space, model inputs/targets clipped ±8 internally —
identical to Stages 4+5. Compact-23 indices unchanged.

## Frozen model config

- Candidate: **V2 form** — ridge-anchored residual, deterministic,
  rollout-loss, **no hurdle** (`ResidualTransition(hurdle=False,
  probabilistic=False)`, hidden 96, dropout 0.1, zero-init residual
  head, input state48+mask+delta48). Choice rationale, frozen now:
  Stage 4/5 report recommends V2-form successor; hurdle (V3) bought
  no quiet or transition gain on dev (0.3671 vs V2 0.3642; quiet
  0.2575 vs 0.2566) at extra mechanism cost. V2-over-V3 is a
  post-hoc dev observation; this fresh run is where that selection
  is validated or refuted. V3 is **not** run on fresh data (no
  winner-picking). Seeds (42,1,7,123,2024), ensemble mean; 40 epochs,
  batch 256, AdamW lr 1e-3 wd 1e-4, cosine schedule, smooth-L1 at
  rollout steps 1/2/4 weights 1/0.5/0.5, generated feedback
  stop-gradient, fixed-epoch final weights, no eval selection.
  Anchor = one-step full-48 ridge (alpha=1.0) fit on fresh train.
- Dynamics baselines (fresh train): persistence; ridge-direct
  (per-step, compact-fit + full, alpha=1.0, as Stages 4+5);
  ridge-iterated (anchor rolled). Transition/quiet split: tau =
  train q75 of mean |Δcompact| per step.
- Risk arms (fresh train): standalone generated-state readout
  (Stage 5 Readout architecture/recipe, 20 epochs, per seed, ensemble
  mean; trajectory from candidate ensemble-mean rollout per seed
  pairing as Stage 5); hybrid LR on flat490 + 57 trajectory features
  (C=1.0 lbfgs balanced); LR490 (C=1.0 lbfgs balanced); elastic-A
  (saga l1_ratio=0.5, C by leave-one-train-day-out over
  {0.01,0.03,0.1,0.3,1.0}, max_iter=1500, balanced — ADR-0080
  hygiene baseline). Horizons 30/60/120/300 s, sustained PR-AUC mean
  over horizons primary.

## Metrics and gates (verdicts PASS / FAIL / INCONCLUSIVE)

- **Dynamics gate**: candidate relative transition-MAE improvement
  (compact-23, mean steps 1/2/4, pooled eval) ≥5% against **every**
  baseline (persistence, ridge-direct, ridge-iterated — i.e. against
  the strongest), **and** day-clustered bootstrap CI (10,000 draws,
  seed 42, resampling eval days) of relative improvement vs the
  binding (lowest-MAE) baseline excludes 0. Point ≥5% with CI
  including 0, or <5 included eval days, or transition subset empty
  on ≥half the eval days → INCONCLUSIVE. Otherwise FAIL.
- **Risk gate**: hybrid **and** standalone each reported; gate arm is
  hybrid (baseline-plus-world-model, the Stage 5 nominal passer).
  PASS iff hybrid PR-AUC − max(LR490, elastic-A) ≥ +0.02 pooled and
  day-clustered CI of the per-day delta vs the binding baseline
  excludes 0. Point ≥+0.02 with CI including 0 → INCONCLUSIVE.
  Standalone is reported with the same delta; it cannot rescue a
  hybrid FAIL (no arm-picking).
- **Packet-value gate**: FAIL bound stands (ADR-0080; Stage 2 B−A
  negative all classes; Stage 4 packet residual −1.5/−2.2/−4.4%).
  CIDDS-001 has no PCAP, so no fresh packet test is predeclared or
  feasible here; gate verdict remains FAIL (bound), C-coverage
  reopening criteria unchanged and untested.
- **Reliability gate**: PASS iff all of: zero diverged rollouts
  (step-10 generated state norm > train q99.9 norm) across seeds;
  candidate step10/step1 overall compact MAE ratio ≤1.5; per-seed
  transition MAE (max−min)/mean ≤5%; no NaN/Inf in any reported
  metric; hybrid false alarms/benign-hour at fixed 0.5 ≤1.5× LR490
  (mean horizons). Any violation → FAIL with the violating quantity
  named. (Thresholds are stability bounds fixed here, not tuned.)
- Reporting regardless of verdict: per-day/per-family/per-horizon
  risk (PR-AUC, ROC, P/R/F1/FPR at 0.5, false alarms/benign-hour,
  Brier, ECE-10bin), onset descriptives (no early-warning claim),
  dynamics per step/group (A/B/C/D + aggregate/host)/quiet/transition,
  per-seed spread, prevalence per day/family, uncertainty statements.
  No calibration, MITRE, or early-warning claim from this run.

## Failure / bound clause

If download fails, hashes cannot be recorded, schema members are
absent, or <5 eval days survive the inclusion rule, Stage 7 does not
run (or runs only as labelled non-confirmatory descriptives if data
was already loaded), confirmation gates are INCONCLUSIVE, and the
final reports state exactly why. Fallback to CTU-13 requires a new
amendment ADR before any CTU-13 access; it is not authorised here.
