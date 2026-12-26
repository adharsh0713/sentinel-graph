# Packet research forensic audit — Programme 2, Stages 0+1

Date: 2026-12-26. Scope: forensic audit + diagnostics only. No model was
trained for promotion, no champion change (`sentinelnet-ens5-v1`
untouched), no new extraction, no full reprocess. Exposed test days
(28 Feb–2 Mar 2018) were not loaded for any statistic, selection or
confirmation in this stage; they appear only as artifact file
presence/size in the inventory. All numbers below are dev surfaces:
train 14/15/16/20/21 Feb + validation 22/23 Feb, of which packet-covered
days are 14/15/16/22/23 (20/21 have no usable PCAP). Diagnostics:
`scripts/packet_forensic_diagnostics.py` →
`reports/packet_forensic_diagnostics.json`,
`reports/packet_feature_quality.csv`,
`reports/packet_feature_correlations.csv`,
`reports/packet_redundancy_lr.csv`.

Status vocabulary used throughout: a feature can **exist** (defined),
be **extracted** (values in an artifact), be **consumed** (fed to a
model), carry **incremental** information (conditional on aggregate+host
blocks), and be **validated** (incremental gain on a surface not used
for selection). ADR-0042 established existence/extraction/consumption
for the 24-feature block and a negative incremental result for that
exact block/model/protocol. Nothing in Stages 0+1 upgrades any packet
feature to validated.

## 1. What ADR-0042 actually tested (exact config)

- Predeclared in ADR-0038 (2026-12-19, before extraction results),
  results ADR-0042 (2026-12-22). Runner `scripts/packet_feature_retrain.py`,
  report `reports/packet_feature_retrain.json`, coverage
  `reports/pcap_packet_coverage.json`.
- Extraction: second extract-process-discard pass over the 8 PCAP days
  (14/15/16/22/23/28 Feb, 1/2 Mar), 3,558/3,558 per-host entries,
  353.41 GiB compressed, 819,672,735 packets observed, coverage 1.0 per
  day. Tue-20/Wed-21 Feb: no usable PCAP (RAR/excluded); packet and host
  blocks train-mean imputed + coverage mask. Note this means **2 of 5
  train days — including the large DDoS day (20 Feb, 7,948,748 flows) —
  contributed a constant packet vector**; the model could only learn
  packet signal from 3 train days (brute force, DoS, DoS).
- Representation: 24 packet features per 30 s state, appended after
  aggregate 24 + host 24 + coverage mask (input dim 73), 10-state
  (5 min) sequences, horizons 30/60/120/300 s.
- Models: GRU (hidden 64, dropout 0.2) and SentinelNet
  (onset_weight=0), 5 seeds (42/1/7/123/2024), 20 epochs, chronological
  5/2/3 split, per-horizon thresholds on validation at FPR ≤ 5%
  (ADR-0020 alert-budget policy).
- Results (test, mean over horizons, 5-seed ensembles; historical,
  exposed surface): GRU+host+packet F1 0.649 / ROC 0.879 / quiet h1
  0.500 / ECE 0.115 / 40 episodes / onsets 0/5, vs GRU+host 0.757 /
  0.903 / 0.674 / 0.126 / 39 / 1/5. SentinelNet+packet 0.708 / 0.887 /
  0.481 / 0.233 / 46 / 0/5, vs SentinelNet 0.739 / 0.913 / 0.623 /
  0.163 / 42 / 1/5. Per-seed F1 spread was large (GRU arm sd 0.204,
  range 0.249–0.750; SentinelNet arm sd 0.146, range 0.414–0.805).
- Context from Programme 1: ProbGRU challenger INCONCLUSIVE
  (`docs/research/challenger_promotion_assessment.md`): dynamics dev
  −1.5% vs ridge AR, validation risk PR-AUC 0.160 vs matched
  490-feature LR 0.187 (ADR-0054/0055 representation: 10 × 49 channels
  flattened). The packet block was excluded from ProbGRU on the basis
  of ADR-0042. That exclusion inherited ADR-0042's scope limits below.

## 2. What "packet-level" meant — and what it discarded

"Packet-level" in ADR-0038/0042 meant: statistics computed from packet
headers, then **collapsed into one 24-vector per 30 s state** — the same
temporal resolution and pooling as the flow-aggregate block. It was not
a packet sequence model. Information destroyed by construction:

- **Ordering**: within-state packet order is discarded except for two
  counters (sequential-port pairs, repeated seq). Flag-transition
  structure (SYN→SYN-ACK→ACK→PSH→FIN/RST per connection), handshake
  completion, half-open state, and request/response alternation are
  invisible; only marginal fractions survive.
- **Inter-arrival structure**: no IAT features at all in the packet
  block (the host block has `burstiness_cv` over 1 s sub-bins). Burst
  shape below 30 s, periodicity/beaconing, and micro-burst timing are
  averaged away. A 100 ms flood and a uniform trickle with equal counts
  are identical.
- **Per-flow / per-host conditioning**: every feature pools all hosts,
  both directions, internal and external peers into one distribution.
  A single scanning host among ~440 is diluted by ~80k–110k
  capture-observed packets per state (median capture packets per state,
  dev: 65k–96k). Scan features partially escape this via per-source
  maxima; TTL/window/payload features do not.
- **Direction**: no internal/external or initiator/responder split.
  TTL mean/std therefore mixes OS-default populations (64/128/255 minus
  hops) from both sides; dev `ttl_std` median is 57.9, i.e. the feature
  mostly encodes population mix, not per-host TTL behaviour.
- **Payload content / sizes per connection**: payload size is pooled;
  per-flow size sequences (the classic C2/beacon signature) are lost.
- **Cross-state packet identity**: connections spanning states are not
  linked; a slow scan (1 port/minute) never reaches the ≥10 ports/30 s
  scan threshold in any state.

So ADR-0042 tested one representation: *globally pooled 30 s header
moments*. It did not test packet sequences, per-host packet features,
direction-split features, sub-state timing, or flow-conditioned packet
features. Section 8 states the inferential limit precisely.

## 3. Per-feature quality (dev, packet-covered days, 5,084 states)

Implementation: parser `src/pipeline/packet_features.py:43-105`
(manual Ethernet/IPv4/TCP/UDP fast path, dpkt fallback `:97-125`),
per-entry sufficient statistics `:135-207`, exact merge `:210-302`
(feature formulas `:280-298`). Resolution for every feature: one value
per 30 s state; empty state = all zeros (`:301`); denominators clamped
at 1, so fractions are 0 rather than NaN/missing — **missingness is
encoded as 0 and is indistinguishable from a true zero** except via the
coverage mask (which is per-day, not per-state). Live availability for
every feature: **none** — the packet block is not computed in
`src/pipeline/live_ingestion.py` or consumed by the champion; it exists
only in offline artifacts and the ADR-0042 challenger retrain. Any
future use requires new live extraction + parity work.

Label correlations are diagnostic only (Spearman vs same-state attack
presence; pooled / within-day-demeaned). They are not selection
evidence: attack presence is contemporaneous, day regime confounds the
pooled number, and validation days are web-attack regime (ADR-0052
inversion).

| Feature | Formula (input) | Zero % | p50 | p99 | Max | Modal mass | Label corr pool/within-day | Strongest agg/host corr |
|---|---|---:|---:|---:|---:|---:|---:|---|
| ttl_mean | mean IPv4 TTL, all IPv4 pkts | 0.1 | 108.3 | 127.8 | 213 | 0.001 | -0.186/-0.173 | +0.789 host:small_packet_frac |
| ttl_std | pop. std TTL | 0.1 | 57.93 | 68.44 | 84.95 | 0.001 | -0.018/-0.055 | -0.573 host:rare_port_packet_frac |
| log_ttl_distinct | log1p distinct TTL values | 0.1 | 4.337 | 4.477 | 4.564 | 0.086 | -0.047/+0.078 | -0.305 host:rare_port_packet_frac |
| ttl_low_frac | frac TTL<=32 | 0.8 | 0.0006415 | 0.02259 | 0.05158 | 0.008 | +0.019/-0.151 | -0.264 host:log_distinct_dst_all |
| win_log_mean | mean log1p(TCP window), TCP only | 0.2 | 6.985 | 7.715 | 8.108 | 0.002 | -0.178/-0.160 | -0.413 host:dst_port_entropy |
| win_log_std | pop. std log1p(window) | 0.2 | 2.386 | 2.867 | 4.718 | 0.002 | -0.107/-0.106 | +0.758 host:syn_noack_frac |
| zero_window_frac | frac TCP window==0 | 0.2 | 0.02411 | 0.04636 | 1 | 0.002 | +0.009/+0.037 | +0.826 host:syn_noack_frac |
| log_window_max | log1p max window | 0.2 | 11.09 | 11.09 | 11.09 | 0.995 | +0.034/+0.307 | +0.254 host:coverage_ratio |
| frag_frac | frac MF or offset>0 | 73.6 | 0 | 5.636e-05 | 1 | 0.736 | -0.014/-0.152 | -0.228 host:log_distinct_dst_ports |
| frag_mf_frac | frac MF set | 84.4 | 0 | 3.301e-05 | 0.0009276 | 0.844 | -0.017/-0.190 | +0.160 aggregate:ack_rate_max |
| log_frag_count | log1p frag count | 73.6 | 0 | 1.386 | 1.946 | 0.736 | +0.004/-0.108 | -0.221 aggregate:flow_duration_mean |
| payload_mean | mean payload bytes | 0.2 | 393.2 | 921.8 | 2218 | 0.002 | -0.029/-0.039 | -0.892 host:small_packet_frac |
| payload_std | pop. std payload | 0.2 | 634.3 | 905.4 | 5477 | 0.002 | -0.035/-0.127 | -0.721 host:small_packet_frac |
| payload_zero_frac | frac payload==0 | 0.1 | 0.3979 | 0.4841 | 1 | 0.001 | -0.013/-0.027 | +0.866 host:small_packet_frac |
| payload_large_frac | frac payload>1200 | 0.4 | 0.2155 | 0.5252 | 0.7795 | 0.004 | -0.019/-0.015 | -0.902 host:small_packet_frac |
| payload_size_entropy | Shannon (nats), 7 fixed bins | 0.2 | 1.508 | 1.56 | 1.6 | 0.002 | -0.035/-0.041 | +0.598 host:dst_port_entropy |
| log_max_dst_ports_per_src | log1p max distinct SYN dports per src | 0.2 | 2.833 | 3.401 | 5.775 | 0.105 | -0.029/+0.040 | +0.441 host:log_rare_port_hosts |
| log_scan_srcs | log1p srcs with >=10 dports | 2.8 | 1.386 | 1.946 | 2.197 | 0.317 | -0.010/+0.014 | +0.187 host:log_active_dst_hosts |
| scan_src_frac | scan srcs / attempt srcs | 2.8 | 0.005338 | 0.01153 | 0.01639 | 0.028 | -0.026/-0.015 | -0.115 aggregate:flow_duration_mean |
| seq_port_frac | frac consecutive attempts dport+1 (within entry) | 30.8 | 0.000458 | 0.00921 | 0.09988 | 0.308 | -0.086/+0.047 | -0.184 host:new_src_rate |
| retrans_frac | frac TCP payload pkts with repeated (4-tuple,seq) (within entry) | 0.4 | 0.06652 | 0.1425 | 0.2897 | 0.004 | -0.030/-0.079 | +0.725 host:small_packet_frac |
| log_retrans_count | log1p retrans count | 0.4 | 7.935 | 8.543 | 9.524 | 0.004 | +0.181/+0.161 | +0.559 host:log_distinct_src_all |
| tcp_frac | frac TCP | 0.2 | 0.9326 | 0.9819 | 1 | 0.002 | +0.048/+0.038 | -0.484 host:dst_port_entropy |
| udp_frac | frac UDP | 0.3 | 0.06623 | 0.1182 | 0.4646 | 0.003 | -0.040/-0.043 | +0.500 host:dst_port_entropy |

Reading of the table (dev only):

- **Dead/saturated**: `log_window_max` is at its ceiling
  log1p(65535)=11.09 in 99.5% of dev states (5,058/5,084). It carries
  almost no information; its within-day label correlation (+0.307) is
  driven by the 26 off-ceiling states and must not be read as signal.
- **Near-empty**: fragmentation group is zero in 73.6% (`frag_frac`,
  `log_frag_count`) to 84.4% (`frag_mf_frac`) of states; p99 of
  `frag_frac` is 5.6e-5. Seven dev states have `frag_frac` > 0.01
  (max 1.0, a near-empty state). On this dataset fragmentation is a
  rare-event indicator with almost no support — neither proven useful
  nor proven useless; it is unmeasured at this prevalence.
- **Sparse/noisy**: `seq_port_frac` zero in 30.8%, mean 0.001, p99
  0.009. Sequential scanning as defined barely occurs in dev states.
- **Benign-baseline scan features**: `log_scan_srcs` median is
  log1p(3) (typically ~3 sources/state attempt ≥10 ports benignly) and
  `log_max_dst_ports_per_src` median log1p(14). The ≥10-port threshold
  sits inside benign behaviour (servers/NAT/proxies), so the features
  measure baseline churn more than scanning.
- **Redundant payload group**: `payload_mean`/`payload_large_frac`
  correlate −0.89/−0.90 (Spearman) with host `small_packet_frac`, and
  0.988 with each other; `payload_zero_frac` +0.87 with
  `small_packet_frac`. This group largely re-encodes information the
  host block already carries.
- **Window group entangled with SYN behaviour**: `zero_window_frac`
  and `win_log_std` correlate 0.883 with each other and +0.83/+0.76
  with host `syn_noack_frac`. Much of the "window" signal is SYN/RST
  packet mix, not flow-control behaviour.
- **Retransmission level implausible as pure retransmission**:
  `retrans_frac` median 0.057–0.078 per dev day (p99 0.12–0.16). A
  sustained 6–8% true TCP retransmission rate on a LAN capture is not
  credible; see defect hunt (§4) — duplicate capture within an entry
  and seq-reuse counting inflate it. `log_retrans_count` label
  correlation +0.18/+0.16 is partly a volume proxy (corr +0.56 with
  host `log_distinct_src_all`).
- **TTL group**: `ttl_mean` corr +0.79 with host `small_packet_frac`
  and +0.72 (packet-packet) with `payload_large_frac` — again
  population-mix, not per-host TTL anomaly. `log_ttl_distinct` range is
  narrow (p1–p99 within ~4.1–4.5, i.e. ~60–90 distinct values).
- **Outliers**: `payload_mean` max 2,218 and `payload_std` max 5,477
  (7 dev states with mean >1,500) exceed Ethernet MTU payload; these
  come from IP total-length values on fragmented/jumbo/anomalous
  packets and are not clipped. `ttl_mean` max 213. No winsorisation
  exists anywhere in the block; normalisation is train-only in the
  retrain, so outlier states enter at full magnitude.
- **Missingness**: finite fraction 1.0 everywhere; packet-nonzero
  states 100% on 4/5 dev covered days, 640/645 on Fri-16 (5 all-zero
  states; Fri-16 also has 380 empty flow states — spreadsheet-cap /
  truncated day). Coverage by label: median capture-observed packets
  per state are higher in attack states on every dev covered day
  (e.g. 14 Feb 86.7k vs 66.9k benign; 22 Feb 96.4k vs 84.0k), so raw
  count-like packet features (`log_retrans_count`, `log_frag_count`,
  `log_scan_srcs`) inherit a volume confound. Packet-nonzero fraction
  is ~1.0 for both classes — no coverage gap by label at state level.

## 4. Extraction defect hunt (code-level, `packet_features.py`)

Confirmed by reading; severity = impact on feature validity, not on
ADR-0042's internal consistency (both arms used the same features).

1. **No direction attribution** (all features). No internal/external
   CIDR split, no initiator/responder. TTL/window/payload pool both
   sides of every connection. This is the single largest validity
   limit: e.g. zero-window from a victim under flood and zero-window
   from an attacker are indistinguishable.
2. **Bidirectional duplication / capture-observed counting** (by
   design, ADR-0017/0023/0030): internal–internal packets appear in two
   per-host captures and count twice in pooled statistics; internal–
   external count once. Pooled means/fractions are therefore weighted
   toward internal–internal traffic by an amount that varies with
   topology, and count features (`log_retrans_count` partially
   excepted, within-entry) scale with capture overlap, not wire volume.
3. **Retransmission estimate validity** (`:154,198-203`): a packet is a
   "retransmission" if `(src,dst,sport,dport,seq)` was seen earlier in
   the same entry, ever (set never expires over a day-long entry).
   False positives: duplicate capture of the same packet within an
   entry (mirroring/bridging), connection reuse of the same 4-tuple
   with overlapping seq space, seq wraparound, keepalive/probe segments
   with payload, repackaged overlapping segments. False negatives:
   retransmission whose original was in another entry; payload-length
   differences are ignored (same seq, different length still counts;
   partial overlap with shifted seq does not). No ACK tracking, so
   spurious retransmission vs loss recovery is indistinguishable. The
   observed 6–8% median rate (§3) indicates false positives dominate.
   `hash()` of a tuple containing strings is process-randomised;
   harmless within one entry/process, but partials are not
   reproducible across processes at the hash level (counts are).
   `seen_seq` grows unboundedly over an entry (memory, not validity).
4. **Fragment handling corrupts transport parsing** (`:71-88`):
   non-first fragments (offset > 0) have no TCP/UDP header, but if
   proto is 6/17 the parser reads fragment payload as sport/dport/
   flags/seq/window and subtracts a bogus transport header length from
   payload. First fragments with MF may truncate the TCP header
   similarly. Fragment prevalence is tiny (§3), so impact is small,
   but the frag features and the corruption co-occur exactly in the
   states where fragmentation matters.
5. **TCP window not scaled** (`:79`): advertised window is read raw;
   the SYN window-scale option is never parsed, so windows from
   connections with different scale factors are not comparable, and
   `win_log_mean/std` mix scale regimes. Zero-window detection is
   unaffected. TCP header length (`:80`) is unchecked (<20 or beyond
   segment) before payload subtraction; payload is clamped at 0.
6. **Scan counters** (`:155,186-196`): `last_attempt_port` persists for
   the whole entry with no time gap, so `seq_port_frac` pairs can span
   hours and land in a later state than the scan; retransmitted SYNs
   create pairs; UDP scans are invisible (SYN-only); per-source port
   sets are per-30 s-state, so low-and-slow scans never accumulate;
   sources include external hosts and benign infrastructure (§3
   baseline). Within-entry only: a scan split across captures
   undercounts (documented in ADR-0038).
7. **Parser coverage gaps, silently**: Ethernet/IPv4 only
   (`buf[12:14] != 0x0800` skipped, `:63`) — VLAN-tagged (802.1Q),
   IPv6 and non-IP packets are dropped with no counter, so their
   prevalence is unknown. Truncated captures (incl_len < orig_len) are
   not detected; payload uses IP total length (good), but header
   fields assume captured bytes exist. `total_len == 0` fallback
   (`:86`) mixes capture length into payload. dpkt fallback path
   (`:97-125`) computes payload differently (`len(ip.data.data)`) from
   the fast path, so pcapng entries and pcap entries are not strictly
   commensurable; which entries took which path is not recorded.
8. **Timestamp conversion / alignment**: `state_index`
   (`host_graph.py:249-258`) maps PCAP epoch → AST (UTC−4) time-of-day
   → 30 s grid from 08:00 AST, matching the corrected CSV grid
   (ADR-0019). Stage 1 lag check (dev): correlation of packet/host
   volume profile vs flow `total_packets_sum` profile peaks at lag 0
   on 14/15/22/23 Feb. Fri-16 is weak overall (peak corr ~0.13 at
   lag −1; payload_mean lag profile flat/negative) — consistent with
   the known Fri-16 flow-CSV truncation (380/645 empty states,
   1,048,574-flow cap), not evidence of a systematic offset. Residual
   risk: sub-30 s clock skew between capture hosts and flow exporter
   is unmeasurable from artifacts; boundary packets can land in the
   adjacent state. No per-entry clock-quality record exists.
9. **Flow timeouts / label alignment**: labels come from CICFlowMeter
   flow records binned by flow start into 30 s states; a long attack
   flow labels only its start state (and horizons), while packet
   features see its packets in every state it spans. Packet features
   can therefore be "attack-like" in states labelled benign and vice
   versa. This label/feature support mismatch applies to host features
   too, but packet features (finer-grained) suffer it more. Capture
   loss at the sensor (dropped packets under flood) is unrecorded;
   coverage fraction 1.0 means entries processed, not packets captured
   without loss.
10. **Coverage benign vs attack**: state-level packet coverage is
    ~complete for both classes (§3). The structural gap is at day
    level: 20/21 Feb (DDoS train days) have no packet data at all, so
    the packet block was never trained on DDoS packet behaviour, and
    validation (web attacks) is regime-inverted (ADR-0052). Whatever
    packet signal exists for flood/scan families was largely outside
    the training support.

## 5. Redundancy / conditional-information evidence (Stage 1, exploratory)

Plan (predeclared here for later stages): (a) univariate redundancy —
Spearman of each packet feature vs all 48 aggregate+host features and
vs other packet features (done, dev pooled; full matrix in
`reports/packet_feature_correlations.csv`); (b) conditional probe —
matched LR with/without packet block and group conditional permutation
on validation (done, exploratory, below); (c) later, if a candidate
representation survives (b)-style probes on dev, a predeclared
dev-only comparison with day-clustered CIs before any sealed/test use.
Day-clustered CIs on validation alone are degenerate (2 days); they are
reported as per-day values instead, and no CI claim is made.

Stage 1 probe (`packet_forensic_diagnostics.py`, h1/30 s label,
train = covered train days 14/15/16 only — differs from ADR-0042's
20/21 imputation, so numbers are not comparable to ADR-0042 or to the
ADR-0054/0055 matched LR mean-horizon 0.187):

- Matched LR490 (10×49): validation PR-AUC 0.229 (22 Feb 0.177,
  23 Feb 0.328), ROC 0.608.
- LR490 + packet (10×73): PR-AUC 0.217 (0.175 / 0.256), ROC 0.597.
  Adding the block as-is again does not help on validation.
- Group conditional permutation within validation day (20 reps,
  permuting each group's 10-state block jointly across sequences):
  mean PR-AUC drop — retrans +0.026 (sd 0.004), payload +0.004,
  window +0.003, frag +0.0002, proto_mix −0.0002, scan −0.0008,
  ttl −0.0047, ALL_PACKET +0.012 (sd 0.009).

Interpretation, carefully: the fitted +packet model leans on the
retransmission group (permuting it hurts), yet the +packet model is
still worse than matched LR — i.e. the model extracts *some*
validation-aligned structure from retrans features but pays more in
added variance elsewhere. This is exploratory, single-model-class,
2-validation-day evidence. It does not show retrans features are
incrementally validated; it shows where to look first if the block is
revisited, and it is consistent with §3/§4 (retrans features are
volume- and duplication-contaminated, so their apparent structure may
be proxy volume). TTL/scan/proto-mix permutation drops ≤ 0: as
constructed, they contribute nothing conditional on aggregate+host in
this probe.

## 6. Dataset limits and artifact inventory

What remains on disk (verified Stage 1):

- Merged packet arrays: `data/packet_features_full/<day>_packet_features.npy`
  for the 8 covered days (shapes match state rows; dev hashes in
  `reports/packet_forensic_diagnostics.json`). Host features
  `data/host_graph_full/<day>_host_features.npy`, states
  `data/states_unified/*.parquet` (10 days), flow CSVs `data/raw/`
  (7.8 GiB), host-graph subset captures `data/pcap_hosts/` (8.1 GiB).
- Per-entry partials: 3,558 pickle files under
  `data/packet_features_full/partials/<day>/` (862 MiB) — sufficient
  statistics, from which the 24 features (and some variants, e.g.
  re-binning is *not* possible below 30 s; denominators are retained)
  can be re-merged without re-download. Pickle loading is code
  execution; Stage 1 counted files only and did not load them.
- **Retained raw PCAPs contradict the discard record**: 267
  `_tmp_*.pcap` files totalling 70.9 GiB sit in
  `data/packet_features_full/` (all 8 covered days, 22–49 per day,
  timestamps 19–21 Dec 2026) — apparently temp files from killed
  stream chunks that were never cleaned (`scripts/pcap_packet_stream.py`
  deletes the temp only on success/failure paths it controls; a
  SIGTERM mid-entry orphans it). `docs/packet-pipeline.md` and
  ADR-0042 state raw PCAP was discarded; that is false for these 267
  entries. They were not parsed in Stage 1. Owner decision needed:
  delete (restore the documented state) or formally retain as a
  targeted-sample corpus (they are a biased subset — entries in flight
  when chunks were killed, skewing large). No conclusion in this audit
  depends on them.
- Re-download feasibility: source is the public CSE-CIC-IDS2018 AWS
  bucket; the stream scripts already implement Range-resume
  extract-process-discard. A targeted re-extraction (subset of entries
  or days, new feature definitions) is feasible at ~1–3 MiB/s observed
  aggregate; a full 353 GiB pass took days of hourly chunks and is out
  of scope unless a predeclared hypothesis requires it. Tue-20/Wed-21
  PCAP remains unusable (RAR/excluded) — the DDoS-train packet gap is
  structural to this dataset copy.
- Attack-scenario coverage (dev): brute force (14), DoS (15/16), DDoS
  (20/21, no packet data), web (22/23). Infiltration/botnet exist only
  on exposed test days. Low-and-slow: no dedicated slow-scan/slowloris
  scenario with packet coverage in dev; scan features' benign baseline
  (§3) suggests the dataset's benign churn swamps the ≥10/30 s
  signature. Flood: represented in flow data (20 Feb) but without
  packet features in train. Any packet claim about flood/scan families
  is therefore extrapolation, not measurement.

## 7. Hypotheses (ranked, falsifiable)

H1. The ADR-0042 negative is primarily a *representation* result:
globally pooled 30 s moments duplicate aggregate+host information
(payload/window/TTL redundancy, §3/§5) while diluting the per-host,
directional, sequential structure where packet data differs from flow
data. Falsifier: direction-split/per-host packet features also add
nothing conditional on aggregate+host in a dev probe.
H2. Retransmission-group structure is mostly volume/duplication proxy,
not loss signal. Falsifier: a corrected estimator (ACK-aware, expiry,
dedup) retains conditional value after volume residualisation.
H3. Added-input variance, not absent signal, drove part of the
ADR-0042 drop (per-seed sd 0.15–0.20; probe §5 same pattern).
Falsifier: regularised/selected packet subset still degrades dev
validation monotonically.
H4. Scan/TTL/frag groups as defined have no conditional value on this
dataset at 30 s pooling (permutation ≤ 0; saturation/sparsity).
Falsifier: per-host/direction variants of the same groups show
positive conditional value.

## 8. Why ADR-0042 cannot prove packet information is useless

ADR-0042 is a valid negative for exactly one cell of a large design
space: {24 pooled 30 s header moments} × {GRU, SentinelNet} ×
{20 epochs, FPR≤5% val thresholds} × {train packet support = 3 days,
no DDoS} × {exposed test}. It does not test: packet sequences or
sub-state timing; per-host or direction-split features; flow-conditioned
packet features; corrected retransmission/scan estimators; feature
selection/regularisation for the block; other model classes (the Stage 1
LR probe is a first, exploratory step); or families absent from packet
train support (DDoS, infiltration, botnet). "Packet block as defined
does not help" (ADR-0042's own wording) is the strongest supported
claim. "Packet-level information is useless" is not supported and
should not be cited as settled — including as the reason to exclude
packet features from future challengers without re-examination.

## 9. Candidate directions and recommended first experiments (ranked)

All dev-only, predeclared before running, day-clustered uncertainty,
matched LR490 as the bar, no test/sealed contact. Costs assume existing
artifacts first; targeted re-extraction only where stated.

1. **Volume-residualised retransmission probe** (existing artifacts,
   hours): residualise retrans group on host volume features; repeat
   §5 probe. Decides H2 cheaply. If value vanishes, drop the group.
2. **Regularised subset probe** (existing artifacts, hours): L1/elastic
   LR or group-sparse selection over packet block on covered train,
   evaluate validation. Decides H3. Predeclare subset rule; no
   validation-driven selection.
3. **Direction-split + per-host packet features on a targeted sample**
   (re-extraction of a bounded entry subset, e.g. 14/15/22/23 Feb
   smallest entries or the retained `_tmp` corpus *if* owner approves
   retention; days): internal/external TTL/window/payload, per-host
   max/quantile pooling, handshake-completion and flag-transition
   rates, IAT burst features at 1 s sub-bins. Decides H1/H4. This is
   the first experiment that actually tests packet-level structure
   rather than pooled moments.
4. **Corrected retransmission/scan estimators** (same targeted sample
   as 3): ACK-aware retransmission with expiry and dedup; scan
   accumulation over 5 min windows with benign-baseline calibration.
5. **Sub-state sequence model** (only if 3 shows conditional signal):
   1 s or packet-window encoder fused with aggregate+host; predeclared
   gate vs matched LR490 on dev, then sealed-data requirement as in
   ADR-0077 before any promotion claim.

Explicitly not recommended: another full 353 GiB pass with tweaked
pooled features; retro-selecting features from ADR-0042 test results;
any use of exposed test days for confirmation/selection.

## 10. Stage 0+1 deliverables and open items

- This audit; `scripts/packet_forensic_diagnostics.py`;
  `reports/packet_forensic_diagnostics.json`,
  `reports/packet_feature_quality.csv`,
  `reports/packet_feature_correlations.csv`,
  `reports/packet_redundancy_lr.csv`.
- Owner decisions: (a) delete vs formally retain the 267 orphaned
  `_tmp_*.pcap` (70.9 GiB) and correct `docs/packet-pipeline.md`;
  (b) whether Programme 2 proceeds to experiment 1/2 (cheap, existing
  artifacts) or stops at audit.
- Uncertainty: 2 validation days (web regime, inverted), 3 packet train
  days, no DDoS packet support, label/feature support mismatch (§4.9),
  and single-probe conditional evidence. Every Stage 1 number is
  exploratory.
