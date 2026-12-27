# SentinelGraph postmortem 1/4 — system and data-flow reconstruction

Status: read-only diagnostic. No training, download, reprocessing, model,
config, protocol, registry, tag or ADR change was made for this document.
Diagnostics below use existing code, contracts, reports and artifacts only.
No new exposed-evaluation access was performed: the only new arithmetic in
this investigation is over train/validation state artifacts
(`data/states_unified/*` for 14/15/16/20/21/22/23 Feb 2018) and the
train/validation family-label caches. Exposed-test numbers are quoted from
the champion manifest and prior reports, not recomputed.

Evidence grades used throughout both postmortem files:

- **CONFIRMED** — directly readable in code/contract, or arithmetic on an
  existing artifact reproduced in this investigation.
- **STRONGLY SUPPORTED** — multiple independent artifacts/reports agree, or
  a predeclared experiment measured it on a stated surface.
- **PLAUSIBLE** — consistent with the evidence but not isolated from
  confounders.
- **UNKNOWN** — not determinable from retained artifacts.

## 0. Headline reconstruction

**CONFIRMED.** The serving system is not one pipeline but three partially
overlapping ones sharing a 30 s state grid:

1. **Champion path (serving default).** CICFlowMeter flow CSVs → 24
   whole-network flow aggregates per 30 s state; a *subset* of per-host
   PCAP captures → 24 host-behaviour aggregates + 1 coverage mask per
   state; 10 consecutive states (300 s) → SentinelNet dual-stream
   delta-GRU with learned-query attention → four *direct* risk heads and
   four intensity heads at +30/60/120/300 s. There is no learned
   transition, no rollout and no generated state in the champion: the
   "forecast trajectory" is four separately parameterised linear heads on
   one pooled history embedding (`src/pipeline/sentinelnet.py`,
   `src/pipeline/champion.py`, `models/champion/manifest.json`).
2. **Packet path (research only, excluded).** Full-coverage PCAP
   extract-process-discard → 24 packet-header aggregates per state
   (TTL/window/fragment/payload/scan/retransmission/protocol). Tested in
   pooled, subwindow and event representations; no incremental value
   conditional on flow+host; no packet stream in the architecture
   (`src/pipeline/packet_features.py`, ADR-0038/0042/0079/0080).
3. **World-model path (research only, not promoted).** RSSM v2–v6,
   probabilistic GRU, and ridge-anchored residual transition models learn
   an explicit one-step transition over the same 49/48-dim state and roll
   it forward; risk is read off generated states. Dynamics gains on
   transition subsets are real on stated surfaces; generated-state risk
   never beat the matched direct baseline by the predeclared margin
   (ADR-0039–0049, ADR-0056/0057, ADR-0076–0084).

The single most consequential representational fact: **by the time any
model sees data, the network has been collapsed to one 49-vector per
30 s**. Host identity, edge identity, packet order inside 30 s, flow
identity, direction per host pair, payload content and label identity
have all been aggregated away before modelling, at different stages
detailed in §3–§5. Every downstream result — sustained-risk success,
onset failure, packet negative, dynamics/risk dissociation — is
conditional on that collapse. **STRONGLY SUPPORTED** as the framing;
which specific loss caused which specific failure is mostly **PLAUSIBLE**,
not isolated, except where an ablation varied exactly one stage.

### Verified headline numbers (quoted, not recomputed)

| Claim | Verified value | Source |
|---|---|---|
| Champion | `sentinelnet-ens5-v1`, 5 seeds, dual-stream delta-GRU attention, 24+24+mask, 10×30 s | `models/champion/manifest.json`; `src/pipeline/sentinelnet.py` |
| Champion exposed test | mean-over-horizons F1 0.707, ROC-AUC 0.832, PR-AUC 0.833, ECE 0.143, onsets 0/5, per-day h1 F1 0.232/0.195/0.966 | `models/champion/manifest.json` (`metrics_test`); ADR-0031; ADR-0075/`reports/final_test_run.json` |
| RSSM v4–v6 | transition-subset dynamics gains vs persistence/damped persistence, quiet-state penalty vs persistence; risk readout ranking-limited | `reports/world_model_v4.json`, `reports/world_model_v5.json`, ADR-0046–0049, ADR-0056/0057 |
| Probabilistic GRU | transition MAE (compact-23, mean steps 1/2/4) pooled-dev 0.425 vs ridge AR 0.418; validation 0.434 vs ridge 0.405; validation sustained-risk PR-AUC 0.160 vs matched LR 0.187; verdict INCONCLUSIVE (no sealed surface) | `docs/research/probabilistic_gru_dev_evaluation.md`; `docs/research/probabilistic_gru_experiment_report.md`; ADR-0078 |
| Residual transition, dev | V3 (primary) transition MAE +9.3% vs ridge-direct on validation; V2 +10.0% | ADR-0082; `docs/research/residual_transition_stage45_report.md` |
| Residual transition, fresh CIDDS-001 | V2 transition MAE +8.0% vs ridge-iterated, day-clustered CI [+6.4%, +8.8%]; quiet MAE 0.4844 vs persistence 0.2737; overall 0.5042 vs 0.3760 | ADR-0084; `reports/fresh_confirmation_stage67.json` |
| Fresh risk gate | FAIL: hybrid PR-AUC 0.8429 vs elastic-A 0.8843 | ADR-0084 |
| Packet value | FAIL/bound ≤ 0 conditional on flow+host in tested representations | ADR-0080; ADR-0082 |

Note the variant distinction the shorthand hides: **dev +9.3% is V3,
fresh +8.0% is V2** (CONFIRMED, ADR-0082/0084). They are the same model
form, not the same fitted variant selection.

## 1. Data-flow diagram

```mermaid
flowchart TD
  subgraph SRC["Sources (CSE-CIC-IDS2018, 10 days)"]
    CSV["Flow CSVs (TrafficForML)\n80 cols, NO IPs, 1 row/flow\nwhole-flow totals + Label"]
    PCAP["Per-host PCAP zips\n~440 captures/day, 8 days usable\nTue-20 RAR, Wed-21 excluded"]
  end
  CSV -->|"chunked read, 19 cols kept\n12h-clock correction"| CLEAN["clean_flows\nis_attack = label != Benign"]
  CLEAN -->|"bin by flow START\nmean/sum/max over flows in bin"| AGG["Flow aggregate state\n24 dims / 30 s"]
  CLEAN -->|"mean(is_attack), counts"| LAB["State labels\npresence, intensity"]
  PCAP -->|"subset: UCAP 69.* + 15 cheapest\n~23 hosts/day (champion)"| SUB["Subset captures"]
  PCAP -->|"full: 3,558 entries, 8 days\nextract-process-discard"| FULL["Full-coverage partials\n(sufficient statistics)"]
  SUB --> HG["Host graph snapshots\nnodes x 18, edges x 6 / 30 s"]
  HG --> HOST["Host features 24 / 30 s\n(max/entropy/frac over hosts)"]
  FULL -.->|"challengers only"| HOSTF["Host features 24 (full cov.)"]
  FULL -.-> PKT["Packet features 24 / 30 s\n(research, excluded ADR-0080)"]
  AGG --> SEQ["Sequence: 10 states x 49\n(24 agg + 24 host + mask)\nstride 1 state, within day"]
  HOST --> SEQ
  LAB --> TGT["Targets at t+1/2/4/10 states\npresence + intensity (point bins)"]
  SEQ -->|"train-mean/std, NaN->0"| CH["CHAMPION SentinelNet ens5\ndirect heads, no rollout"]
  CH --> RISK["Risk + intensity\n30/60/120/300 s"]
  RISK --> THR["Val FPR<=5% thresholds\n0.388/0.403/0.433/0.452"]
  THR --> ALERT["NORMAL/WATCH/ELEVATED/CRITICAL\n(from 30 s risk only)"]
  CH --> ATTR["grad x input attributions\ntop-5 per horizon (not SHAP)"]
  SEQ --> FAM["Family LSTM (agg 24 only)\ndominant family at +30 s"]
  FAM --> MITRE["MITRE candidate + confidence\nassignment always abstained"]
  SEQ -.-> WM["World models (research)\nRSSM / ProbGRU / residual\ntransition + rollout"]
  WM -.-> RISK2["Risk from generated states\nnever promoted"]
```

ASCII equivalent for the champion spine:

```
flow CSV --(19/80 cols, start-bin, mean/sum/max)--> agg24 --+
PCAP subset --(host graph -> max/entropy/frac)----> host24 --+--> 10x49
uncovered day / degraded request --(train mean, mask 0)------+      |
labels --(bin mean)--> presence/intensity at t+1,2,4,10 (targets)   v
                                              SentinelNet x5 -> risk/intensity
                                              -> thresholds -> alert level
                                              -> grad x input -> top drivers
                                              -> family LSTM -> MITRE abstention
```

## 2. Stage-by-stage reconstruction

Each stage: input → output, transform, temporal/spatial resolution,
retained vs discarded, missingness handling, label interaction, and the
information-loss markers **[T]** temporal, **[S]** spatial/host,
**[D]** directional, **[B]** behavioural/semantic.

### 2.1 Raw sources

- **Flow CSVs.** Input: 10 day files, `*_TrafficForML_CICFlowMeter.csv`,
  80 columns, one row per CICFlowMeter flow, whole-flow summary
  statistics, `Label` per flow. **CONFIRMED** from a train-day header:
  there are **no source/destination IP columns** in the TrafficForML
  variant — spatial identity is absent at source for this stream, not
  merely dropped later **[S]**. Ports survive only as `Dst Port` (no
  source port). Config: `config/pipeline.yaml` (window 30 s, sequence
  10, horizons 1/2/4/10 steps, chronological 5/2/3 day split).
- **PCAP archives.** Per-host captures inside daily `pcap.zip`
  (~440 entries/day; `reports/pcap_inventory.json`). Only 8 of 10 days
  are usable: Tuesday-20 is RAR-packaged and Wednesday-21 was excluded
  (ADR-0017/0023). Those two are *training* days, which matters in §2.5.
- Resolution at source: flow rows are event summaries with second-level
  start timestamps; packets have micro/nanosecond timestamps. Both are
  far finer than the 30 s grid everything is forced onto **[T]**.

### 2.2 Flow cleaning and column selection

Code: `src/pipeline/data_pipeline.py` (`COLUMN_MAP`, `clean_flows`,
`build_day_states_chunked`).

- Keeps 19 of 80 columns: dst port, protocol, timestamp, duration,
  fwd/bwd packets and bytes, byte/packet rate, flow IAT mean/std,
  SYN/ACK/RST/FIN counts, packet-length mean/std, label. The other
  ~61 columns (per-direction packet-length moments, IAT moments,
  PSH/URG/CWE/ECE flags, header lengths, subflow, active/idle,
  initial window bytes, bulk rates) are never read in the chunked path
  (`usecols` filter) **[B]**. Notably `Init Fwd/Bwd Win Byts` — a
  packet-level quantity already present in flow form — is discarded
  here, years of pipeline before the packet programme re-extracted
  window size from PCAP.
- Drops repeated-header rows, invalid labels/timestamps, out-of-range
  years (manifest counts: ≤33 rows/day; `artifacts/pipeline_manifest.json`).
- **12-hour clock correction (ADR-0019):** recorded 01:00–07:59 is
  shifted +12 h; 08:00–12:59 unchanged. Without it, afternoon attack
  blocks sort into the morning and sequences interleave attack/benign
  incorrectly. **CONFIRMED** in `correct_cic_12h_timestamps`; PCAP epoch
  alignment correlation 0.93–0.97/day is the stated evidence
  (STRONGLY SUPPORTED).
- Numerics coerced, ±inf → NaN. `is_attack = (label != "benign")`,
  case-insensitive; original label string retained at this stage but
  only the binary survives into state labels **[B]** (family identity
  is reconstructed separately, §2.10, with a defect found there — see
  companion file §7).
- Missingness: NaNs in populated windows are preserved through
  aggregation for train-only imputation in principle; in practice the
  champion training path standardises with train mean/std and
  `nan_to_num` (NaN → 0 after standardisation = train mean), with no
  missingness indicator for the aggregate block **[B]**. Measured on
  train/val state artifacts in this investigation: NaN fraction in the
  24 aggregate features is 0.0 on all seven days — the inf/NaN problem
  was already absorbed upstream (chunked merge, §2.3), so this is a
  latent, not active, loss on CSE data. **CONFIRMED** (artifact
  arithmetic); behaviour on other data **UNKNOWN**.

### 2.3 Flow aggregation to 30 s states

Code: `aggregate_network_states`, `engineer_flow_features`,
`STATE_AGGREGATIONS` in `src/pipeline/data_pipeline.py`.

- Per flow, 11 derived quantities: total packets, total bytes, average
  packet size, fwd ratio, bwd ratio, byte rate, packet rate, SYN rate,
  ACK rate, RST rate, flow duration. Ratios are per-flow
  (count/total packets), with 0/0 defined as 0.
- **Binning is by flow start timestamp**, left-closed 30 s bins aligned
  to day start. A flow's *entire* packet/byte totals and its label are
  attributed to its start bin, however long it runs **[T][D]**. Two
  consequences, both CONFIRMED from code:
  1. Traffic actually emitted during bin *t* by flows that started
     earlier is invisible in bin *t*; traffic emitted after bin *t* by
     flows starting in *t* is counted in *t*. The aggregate state is
     therefore not "what the network did in these 30 s" but "what
     flows *began* in these 30 s eventually did in total".
  2. Train/serve skew: offline features use completed-flow totals that
     are not knowable at bin close. Live ingestion
     (`src/pipeline/live_ingestion.py`) closes flows on RST/FIN-pair/
     120 s idle/active timeout and offers provisional partial-flow
     snapshots — a different quantity with the same name. Parity is
     claimed at the contract level (ADR-0032); numerical equivalence
     of offline vs live states on identical traffic is **UNKNOWN**
     from retained artifacts.
- Per bin: mean/sum/max for packets and bytes; mean/max for the other
  nine → 24 features. Mean and max are *per-flow* statistics: one huge
  flow and a thousand small flows can produce similar means; `max`
  preserves the single most extreme flow but not its identity, peer,
  port or label **[S][B]**. No quantiles, no variance, no count of
  flows as a model feature (`flow_count` is computed but excluded from
  the 24) — so "how many flows" is only recoverable indirectly via
  sum/mean ratios. No per-port, per-protocol or per-direction split
  survives: dst port, protocol, FIN count, IAT and packet-length
  moments, read in §2.2, are dropped here **[D][B]**. Direction
  survives only as fwd/bwd *ratios* averaged over flows — who sent to
  whom is gone **[D][S]**.
- Chunked merge exactness caveat: means are merged flow-count-weighted
  with NaNs filled 0 before weighting (`build_day_states_chunked`), so
  a bin containing NaN-valued flows (e.g. inf byte-rate) gets a mean
  diluted toward 0 rather than a mean over observed values. **CONFIRMED**
  code behaviour; magnitude on CSE data **UNKNOWN** (final NaN fraction
  is 0, so dilution, if any, is already baked in invisibly).
- Empty bins between first and last flow of the day become explicit
  zero-traffic states (`empty_window_policy: zero_traffic`), with
  `is_empty_window` retained in the state table but **not** passed to
  the model — an empty bin and a bin of genuinely zero-valued features
  are indistinguishable to the champion **[B]**. This is not rare:
  Friday-16 has 380/645 empty states, Wednesday-21 414/722 (manifest;
  reproduced from artifacts). Capture availability during those bins
  is assumed, not proven (manifest warning). The state grid also
  starts/ends at first/last flow, so day length varies (645–1440
  states) and "time of day" is not a feature **[T]**.

### 2.4 PCAP extraction: subset vs full coverage

- **Champion subset (ADR-0017/0023):** all `UCAP172.31.69.*`
  server-subnet captures + 15 cheapest host captures common to the 8
  usable days ≈ 23 of ~440 hosts/day (`scripts/pcap_extract_hosts.py`,
  `reports/pcap_extraction_manifest.json`). Selection is by subnet and
  *file size* (cheapest = least traffic), i.e. biased toward quiet
  hosts by construction **[S][B]**. Host features therefore describe
  an observed, non-random ~5% host sample; `coverage_*` features let
  the model discount thin states but cannot recover unobserved hosts.
- **Full coverage (ADR-0030/0037):** all 3,558 entries over 8 days,
  extract-process-discard streaming into mergeable sufficient
  statistics (`scripts/pcap_full_stream.py`, `scripts/pcap_full_merge.py`;
  `reports/pcap_full_coverage.json`: coverage fraction 1.0, 453–467
  active nodes/day, ~820M packets). Raw PCAP is deleted per entry;
  only partial aggregates survive. Any question not anticipated by the
  sufficient statistics is unanswerable without re-extraction — this
  bound bit repeatedly (packet features needed a second ~353 GiB pass,
  ADR-0038; sub-30 s host/packet precursor analysis impossible,
  ADR-0064).
- Counting is **capture-observed, no deduplication**: a packet between
  two captured hosts is counted twice (once in each host's capture).
  At subset coverage this mostly affects internal–internal traffic
  among the 23; at full coverage it systematically double-counts
  internal–internal packets relative to external ones **[S][D]**. The
  convention is documented and consistent across arms, so comparisons
  are fair, but feature values are not physical packet counts.
- Parsers (`src/pipeline/host_graph.py: iter_packets`,
  `src/pipeline/packet_features.py: iter_packets_packetlevel`) accept
  Ethernet/IPv4 only; non-IPv4 frames are skipped silently. Extracted
  per packet: timestamp, src, dst, sport, dport, protocol, frame
  length, TCP flags, seq — and for the packet path additionally TTL,
  fragment field, window, payload length. Payload content, DNS/TLS
  metadata, TCP options, IP ID, checksums: never extracted **[B]**.
- Time alignment: PCAP epoch → AST (UTC−4) time-of-day → 30 s grid
  index (`state_index`). Flow states use corrected naive timestamps.
  The two streams are aligned by clock arithmetic, verified by
  profile correlation, not by a shared clock source; sub-bin
  misalignment up to the correction's accuracy is **UNKNOWN** **[T]**.

### 2.5 Host-graph and host-feature aggregation

Code: `src/pipeline/host_graph.py` (`build_day`),
`src/pipeline/host_packet_features.py` (`build_day_features`).

- Intermediate graph snapshot per state: nodes = internal hosts
  (172.31.0.0/16 default CIDR; configurable since ADR-0076) + one
  EXTERNAL supernode collapsing *all* external addresses into a single
  node **[S][D]**; 18 node features (in/out packets/bytes/peers/
  external peers/ports, SYN/RST/ACK in/out, mean packet size in/out);
  directed edges internal↔internal and external↔internal with 6
  features. This is the only place true topology exists.
- **The champion never sees the graph.** Host features collapse each
  snapshot to 24 scalars: log active/distinct/new hosts and edges,
  new-host/edge rates (novelty vs all previous states that day — a
  within-day cumulative memory that resets daily **[T]**), log max
  fan-in/fan-out, max host packet share, max per-host SYN/RST ratios
  (shrunk by +20 denominator), log max external peers, dst-port
  entropy, log distinct dst ports, rare-port fraction/hosts (fixed
  11-port list), small-packet fraction (<128 B frame), burstiness CV
  over 1 s sub-bins (the only sub-30 s temporal shape retained
  anywhere in the champion input **[T]**), SYN-no-ACK fraction,
  log coverage packets, coverage ratio (clipped [0,2]).
  Max-over-hosts preserves "the most extreme host" but not which host,
  whether it is the same host across states, or whether extremes in
  different features come from the same host **[S][B]**. A single
  compromised host among 440 and a botnet-wide pattern can produce
  similar maxima; conversely a quiet 2–3-flow attack (the ADR-0020
  failure mode) is exactly what max/entropy features were designed
  a priori to surface.
- The temporal GNN challenger did consume graph snapshots and failed
  at both subset (F1 0.161) and full coverage (F1 0.134, botnet day
  ~0.009; ADR-0037). Whether graph structure is uninformative at 30 s
  or that architecture/recipe could not use it is **UNKNOWN** — the
  ADR states both readings.
- Missingness: Tuesday-20/Wednesday-21 (2 of 5 training days,
  including a DDoS day) have no host stream. Their host block is
  train-mean imputed with coverage mask 0 for every state
  (`scripts/programme_gru_host_own.py: host_block`;
  `scripts/benchmark_quiet_features.py`). The model thus learns host
  features from 3 training days and must learn to ignore a constant
  block on 40% of training sequences. Validation/test days are all
  covered, so the mask is 1 throughout evaluation — train/eval
  missingness regimes differ **[B]**. Serving degraded mode reuses the
  same imputation+mask contract and labels the response degraded
  (`src/pipeline/champion.py`).
- Full-coverage host features (same 24 definitions, all hosts) roughly
  tripled quiet-day h1 F1 (0.213 → 0.62–0.67) and moved onsets 0/5 →
  1/5 for both sequence arms, at 2.4–2.6× alert episodes (ADR-0037).
  **STRONGLY SUPPORTED**: subset coverage, not the feature definitions,
  was starving the quiet-attack signal. The champion nevertheless
  remains the subset-trained model; full-coverage arms were not
  promoted (owner decision, registry gate).

### 2.6 Packet features (research path)

Code: `src/pipeline/packet_features.py`; definitions predeclared
ADR-0038; verdict ADR-0042/0079/0080.

- 24 per-state scalars in six groups named by the problem statement:
  TTL mean/std/distinct/low-fraction; TCP window log-mean/std/
  zero-fraction/max; fragment fraction/MF/count; payload
  mean/std/zero/large/entropy over 7 bins; scan signatures (max dst
  ports per src, scan-source count/fraction at ≥10 ports, sequential-
  port fraction); retransmission fraction/count; TCP/UDP fraction.
- All are **pooled over all hosts and both directions** in the state
  **[S][D]**: e.g. TTL moments mix attacker, victim and benign stacks;
  window moments mix directions. Sequential-port and retransmission
  detection are within-capture-entry only (undercount across entries,
  never invented); the retransmission estimator was later shown to be
  substantially a volume proxy (ADR-0080, H2 supported), because
  capture-observed duplicates and repeated seq under flood mimic
  retransmission **[B]**.
- Empty state → all zeros, denominators clamped; no missingness
  indicator distinct from a genuinely zero-valued state **[B]**.
  Tue-20/Wed-21 packet block train-mean imputed + mask, same as host.
- Result: adding packet24 hurt every model class on validation
  (B−A PR-AUC −0.010 LR, −0.021 RF, −0.014 XGB, −0.030 GRU);
  packet-only and flow+packet arms also lost; bounded 5 s-subwindow
  and packet-event re-extractions did not earn a stream (ordering
  shuffle/reverse ~valueless). **STRONGLY SUPPORTED** for these
  representations on this surface; **UNKNOWN** for direction-split,
  per-host, or payload-aware packet representations, which were never
  tested (reopening criteria frozen in ADR-0080).

### 2.7 State/sequence construction and targets

Code: `build_temporal_sequences` (`src/pipeline/data_pipeline.py`);
champion training uses the equivalent `sequences()` in
`scripts/programme_gru_host_own.py`.

- Input tensor: 10 consecutive states × 49, stride 1 state (30 s),
  within-day only; anchors require the +10-step target to exist, so
  the last 10 states of each day never anchor a sequence and the first
  9 never end one. Consecutive sequences share 9/10 states — nominal
  sample counts (train 4,942; val 2,171) overstate independent
  evidence by roughly an order of magnitude **[T]**. Day is the
  effective independent unit (5/2/3), a fact the precursor placebo
  later made vivid (companion file §9).
- No time-of-day, day-of-week, elapsed-since-day-start, or
  time-since-last-attack feature **[T]**. Novelty features (§2.5)
  implicitly encode day progress for the host block only.
- Targets are **point bins**, not windows: presence/intensity of the
  single state at t+1, t+2, t+4, t+10 (see companion file §2 for the
  full audit). Labels never enter inputs; label interaction is only
  through loss weighting (class pos-weight per horizon, clipped
  [1,100]) and threshold selection.
- Standardisation: train-split mean/std per channel (window-weighted,
  i.e. states in longer days count more), NaN→0 after standardisation.
  No log transform of the heavy-tailed aggregate block: e.g.
  `total_bytes_sum` train mean ~1.28e7, std ~4.99e7 (manifest), so
  flood states are many-sigma outliers and quiet-attack variation is
  compressed near the mean **[B]**. Host count features are log1p by
  definition; aggregate volume features are not. Whether this scale
  asymmetry contributes to quiet-day weakness is **PLAUSIBLE**, never
  isolated by ablation.

### 2.8 Champion model: transition and rollout that are not there

Code: `src/pipeline/sentinelnet.py`; training
`scripts/programme_gru_host_own.py: train_model`; packaging
`scripts/train_champion.py`.

- Architecture: aggregate 24 and host 25 (24+mask) streams separately
  delta-augmented ([x, Δx], Δ first step = 0), linear projection to
  48, one GRU layer (hidden 64) per stream, per-step concatenation,
  learned-query attention pooling over the 10 steps, MLP fusion
  (128→64, ReLU, dropout 0.2), four independent linear risk heads and
  four sigmoid intensity heads. ~49×2 input channels; parameters
  order 10^5.
- **There is no transition model and no rollout.** Horizon risks are
  four heads on one pooled embedding; nothing enforces consistency
  across horizons (monotonicity diagnostic: raw risk decreases on
  39.8% of adjacent horizon pairs, ADR-0063), nothing generates a
  future state, and "rollout-change attribution" in serving is a
  difference of two heads' gradients, not a simulated trajectory
  (`src/pipeline/champion.py`). Any reading of champion output as
  P(S_{t+1}|S_t) dynamics is a category error — **CONFIRMED** from
  code.
- Attention pooling over GRU outputs can in principle weight early
  states, but the pooled vector is the only history summary; there is
  no explicit state, episode, or time-since-event memory beyond what
  the GRU carries **[T]**.
- Loss: class-weighted BCE (pos-weight from train prevalence per
  horizon) + 2·L1 intensity, 20 epochs, AdamW lr 1e-3, batch 256,
  checkpoint = best validation composite loss. The promoted variant
  has **no onset weighting** (`onset_weight=0.0`); the onset-weighted
  sibling was ablated in ADR-0026 and not chosen. Checkpoint selection
  on validation loss + threshold selection on validation + architecture
  selection on validation means validation is a selection surface, not
  a clean estimate — disclosed in the programme protocol.
- Ensemble: mean of sigmoid probabilities over 5 seeds. No calibration
  layer; ECE 0.143 on exposed test, probabilities are ranking scores
  with a probability costume **[B]**.

### 2.9 World-model challengers: transition, rollout, readout

For contrast, the research path does implement the missing pieces:

- **RSSM v2–v6** (`src/pipeline/world_model*.py`): per-state encoder,
  deterministic GRU state h, stochastic latent z (32–64), prior
  p(z_t|h_t) as learned transition, posterior q(z_t|h_t,x_t), decoder
  to reconstructed state (v4+: residual decoder over a compact
  23-dim subset, near-persistence init, anchor-conditioned), risk
  readout MLP on [h,z]. Forecast = observe 10 states (posterior
  means), roll prior mean 10 steps, read risk per generated latent.
  v5 froze v4 dynamics and widened the readout; v6 detached dynamics
  from a supervised GRU readout. Transition-subset MAE beat
  persistence/damped persistence; quiet MAE worse than persistence;
  readout F1 regressed (v4 0.566, v5 0.482) despite ROC 0.84–0.87 —
  ranking survived, operating point did not.
- **Probabilistic GRU** (`src/pipeline/probabilistic_gru.py`):
  observation-space distributional transition p(x_{t+1}|history) over
  48 generated features (mask conditioned, never generated), grouped
  hurdle likelihoods (zero-inflated Student-t / inflated Beta),
  free-running sampled rollout (32 trajectories/member), risk readout
  trained on generated states with stop-gradient. Dynamics lost to
  ridge AR (−2.0% pooled-dev, −7.3% validation); risk lost to matched
  LR; INCONCLUSIVE for lack of a sealed surface (ADR-0078).
- **Ridge-anchored residual** (`src/pipeline/residual_transition.py`):
  S′ = ridge1(S) + g·r(history), GRU residual zero-initialised at the
  anchor, optional change-gate/hurdle and probabilistic variant;
  free-running rollout feeds generated states back. The one validated
  dynamics result (+9.3% dev V3, +8.0% fresh V2, CI excluding 0), with
  a quiet-state cost vs persistence on both surfaces and no validated
  incremental risk value (dev hybrid +0.0002 vs LR490; fresh hybrid
  FAIL vs elastic-A). **STRONGLY SUPPORTED**: dynamics value ≠ risk
  value in this representation — better next-state prediction of the
  49-vector does not convert into better attack-presence ranking,
  because presence is dominated by persistence/continuation
  (companion file §4) while transition MAE is dominated by volume
  dynamics on changing states.
- Common limitation: all world models predict the *same collapsed
  49/48-vector*. A perfect transition model of this state still cannot
  represent which host is compromised, which edge is new, or what
  stage an intrusion is in, because the state does not contain it
  **[S][B]**. Rollout compounds this: generated states are
  unconstrained vectors (probGRU projects to feature ranges; residual
  clamps inputs at ±8σ) with no guarantee of joint consistency
  (e.g. sum vs mean vs max relations, host maxima from one host).

### 2.10 Thresholding, alerting, explainability, MITRE

- Thresholds: per horizon, chosen on validation ensemble scores to
  maximise recall then F1 subject to FPR ≤ 5%
  (`scripts/benchmark_challengers.py: choose_threshold`); champion
  values 0.388/0.403/0.433/0.452 (manifest). Validation is two
  web-attack days with flickering singleton attack states
  (companion file §4) — the alert budget is calibrated on the regime
  least like the sustained test days, and threshold transfer was a
  recurring failure (ADR-0020). **STRONGLY SUPPORTED.**
- Alert level uses **only the 30 s risk**: NORMAL < thr ≤ WATCH <
  max(0.5,thr) ≤ ELEVATED < max(0.85,thr) ≤ CRITICAL
  (`src/pipeline/champion.py`). The 60/120/300 s risks, intensity,
  uncertainty and degraded status do not affect the level. There is
  no alert-episode logic, hysteresis, cooldown or deduplication in
  serving; episodes are an evaluation construct (contiguous alert
  runs; false = no attack target in run or 10 steps after,
  `scripts/benchmark_multiseed.py: alert_episodes`). Onset "caught"
  in evaluation means alert at the single anchor whose next state is
  the onset — despite the `caught_at_or_before` name, earlier anchors
  are not credited in `evaluate()` (**CONFIRMED** code reading;
  trajectory offsets are reported separately).
- Explainability: gradient×input on standardised inputs, absolute,
  averaged over time and ensemble members, top-5 per horizon;
  signed 300 s−30 s difference as "rollout change". Labelled not-SHAP.
  Limits: attribution is to *channels of a collapsed state*, not to
  hosts/flows/packets; absolute value destroys sign in the headline
  list; mean over time destroys *when* in the 300 s history mattered
  **[T][S]**; gradient×input on correlated volume features spreads
  credit arbitrarily among near-duplicates (mean/sum/max of the same
  quantity). ProbGRU attribution adds a perturbation sanity check
  (`src/pipeline/probabilistic_gru_explain.py`); champion attribution
  has no equivalent faithfulness check in serving. **CONFIRMED**
  method; faithfulness **UNKNOWN**.
- Family/MITRE: separate LSTM on aggregate-24 only (no host block),
  target = dominant attack family in the +30 s bin, 7 classes,
  abstention threshold 0.95 from validation
  (`scripts/train_family_classifier.py`, `src/pipeline/mitre.py`,
  `src/pipeline/m2_inference.py`). Serving always abstains from
  technique assignment and returns candidate + confidence + top
  attribution feature names as "evidence" (ADR-0014): test families
  are unseen under the chronological split, per-family precision 0
  for infiltration/botnet (`reports/family_mitre_metrics.json`).
  The mapping family→technique is a hand-written table, not learned
  or validated against tactic ground truth. A label-mapping defect in
  this path (unmapped `DDOS attack-LOIC-UDP`) is documented in the
  companion file §7.
- Stage proxy: risk digitised at 0.20/0.40/0.60/0.80 into
  Recon/Initial Access/Lateral-C2/Impact-Exfiltration names for a
  monotonicity consistency diagnostic only
  (`src/pipeline/stage_monotonicity.py`, ADR-0062/0063). It is a
  renaming of risk magnitude, not a stage estimate (companion §11).

### 2.11 Live/offline serving path

`src/pipeline/live_ingestion.py`, `src/pipeline/live_pipeline.py`:
packet/Zeek/CIC adapters → same 30 s builder, epoch-aligned bins,
watermark emission with allowed lateness + emit grace, provisional
partial-bin states with completeness/revision, sensor-health and
missing-telemetry semantics distinct from zero activity, abstention
with reasons. This is materially better missingness handling than the
offline training path (where empty = zero and mask exists only for
the host block), which is itself a train/serve semantic gap:
**CONFIRMED** as code divergence; operational impact **UNKNOWN**
(no enterprise deployment; ADR/architecture doc).

## 3. Information-loss ledger

Every place temporal/spatial/directional/behavioural information
disappears, in pipeline order. "Recoverable?" means from retained
artifacts without re-extraction/reprocessing.

| # | Stage | Loss | Type | Recoverable? |
|---|---|---|---|---|
| 1 | Flow CSV source | No IPs, no src port, no payload; flow = whole-life summary | S,B | Only via PCAP |
| 2 | Column selection | 61/80 flow columns never read (IAT, PSH/URG, active/idle, init window, subflow…) | B,T | Yes, raw CSVs retained |
| 3 | Binary label | Attack family/tool identity collapsed to is_attack for state labels | B | Partly, via family cache (defective, §2.10) |
| 4 | Start-bin attribution | Whole-flow totals/label in start bin; in-bin emission by older flows invisible; completed-flow totals not knowable at bin close | T,D | No, needs packet-time re-aggregation |
| 5 | 30 s binning | Packet/flow order, inter-arrival, burst shape inside bin (except host burstiness CV) | T | Flow: partly (5 s states exist); host/packet: no (extract-discard) |
| 6 | Mean/sum/max | Distribution shape, quantiles, flow count as feature, which flow was extreme | B,S | No from states; yes from raw |
| 7 | No port/protocol split | Service identity of aggregate traffic | B,D | No from states; yes from raw |
| 8 | Direction as ratios | Who→whom; per-host in/out in aggregate block | D,S | Host block partly (maxima only) |
| 9 | Empty = zero | Capture outage vs true silence; is_empty not a model input | B | Flag retained in states, not in tensor |
| 10 | PCAP subset selection | ~95% hosts unobserved, biased to server subnet + quiet hosts (champion) | S,B | Full-coverage features exist; champion not retrained on them |
| 11 | Capture-observed counting | Internal–internal double count; counts not physical | S,D | No (dedup never done) |
| 12 | EXTERNAL supernode | All external identity/topology collapsed | S,D | In graph snapshots only |
| 13 | Graph → 24 scalars | Node/edge identity, persistence of same host across states, joint extremes | S,B,T | Graph snapshots retained (subset + full) |
| 14 | Novelty reset daily | Host/edge history before day start; cross-day campaigns invisible | T,S | No |
| 15 | Packet pooling | Direction/host mixing in TTL/window/payload moments; within-entry-only scan/retrans | D,S,B | No without re-extraction |
| 16 | 10-state window | History >300 s; episode age; time since last attack; time of day | T | States retained; tensor contract fixed |
| 17 | Stride-1 sequences | Independence illusion: 9/10 overlap between samples | T | Accounting issue, not data loss |
| 18 | No log transform (agg) | Quiet variation compressed by flood-scale variance | B | Yes, modelling choice |
| 19 | Attention pooling | Which state drove the forecast (serving attribution re-derives it approximately) | T | Partly via gradients |
| 20 | Direct horizon heads | Cross-horizon consistency; generated future state; uncertainty growth | T,B | World models address, not promoted |
| 21 | Alert from h1 only | Longer-horizon risk, intensity, degraded status ignored in level | B | Serving choice |
| 22 | Attribution top-5 | Sign (headline), timing, host/flow identity, correlated-feature credit | T,S,B | Method choice |
| 23 | Family→MITRE table | Technique/tactic ground truth; multi-technique reality | B | No ground truth exists in dataset |

## 4. PS 26153 representation

The originating problem statement is recorded in-repo only in summary
form: "AI-based network attack forecasting from network traffic data"
(SIH PS 26153; `docs/architecture-document.md`,
`docs/submission/final_submission_checklist.md`), with two elaborations
preserved in ADRs: flow-level **and** packet-level features are required
(packet groups named: TTL values/variance, TCP window size, IP fragment
flags, payload size distribution, port-scan signatures, retransmission
counts — ADR-0038), and the core deliverable is a learned model of
network state-transition dynamics P(S_{t+1}|S_t) with K-step forward
simulation, not a static classifier (ADR-0039). The full original
statement text is **not in the repo** — **UNKNOWN** beyond these
recorded fragments; the table below maps only what is recorded.

| PS element (as recorded) | Represented? | Where / verdict |
|---|---|---|
| Attack forecasting (future, not detection) | Yes | Direct multi-horizon risk/intensity; sustained-risk claim only; onset early warning not demonstrated (0/5 champion) |
| Flow-level features | Yes, serving | 24 aggregates (§2.3), with the losses in ledger #2/#4–#8 |
| Packet-level features (6 named groups) | Extracted + evaluated, **not in final architecture** | 24 packet features full-coverage (§2.6); excluded by ADR-0080 negative bound |
| State-transition dynamics P(S_{t+1}\|S_t) | Research only | RSSM/ProbGRU/residual (§2.9); champion has no transition; residual form validated for dynamics, not promoted |
| K-step forward simulation / rollout | Research only | Prior-mean/sampled/generated-state rollouts; champion horizon heads are not a rollout |
| Attack progression / MITRE stage | Proxy only | Candidate+abstention; weak episode-phase labels; risk-digitisation diagnostic; no stage ground truth (companion §11) |
| Explainability | Partial | Gradient×input top drivers; no host/flow-level evidence; faithfulness unchecked for champion |
| Live/operational forecasting | Implemented, undeployed | Live ingestion + provisional emission + abstention; no enterprise deployment, transfer requires local labels |

**CONFIRMED** summary: the submission architecture satisfies the
forecasting + flow-feature reading of PS 26153, documents a bounded
negative for the packet-feature requirement as implemented, and
contains the transition/rollout core as validated-but-unpromoted
research rather than as the serving model. Whether that satisfies the
statement's intent is a judgement for the owner/judges, not determinable
from artifacts.

## 5. What this reconstruction does and does not establish

Established (**CONFIRMED/STRONGLY SUPPORTED**):

- The champion is a direct multi-horizon classifier/regressor over a
  collapsed 49-dim state; dynamics/rollout claims belong to separate
  research models.
- Information loss is front-loaded: identity, order, direction and
  semantics are removed by aggregation long before modelling, and
  several losses (start-bin attribution, subset host coverage,
  empty=zero, pooled packet moments) are structural, not tuning
  failures.
- Host coverage was a binding constraint (full coverage tripled
  quiet-day F1); packet pooling as implemented was not merely useless
  but harmful conditional on flow+host; transition-dynamics gains do
  not convert to risk gains in this state representation.

Not established (**PLAUSIBLE/UNKNOWN**):

- Which single loss caused onset failure. Onset scarcity, label
  definition, aggregation and coverage are confounded; the precursor
  test (companion §8–§9) bounds signal in window summaries without
  identifying a mechanism.
- Whether a host/edge/event-level state (rather than network-level
  scalars) would forecast onsets or stages. The GNN negative is one
  architecture at 30 s snapshots, not a bound on graph representations.
- Live numerical parity with offline states, and any operational
  alert quality. No deployment evidence exists.

Cross-reference: label/target definitions, horizon semantics, onset
representation, placebo scope and stage ground-truth requirements are
audited in `docs/postmortem/label_target_audit.md`.
