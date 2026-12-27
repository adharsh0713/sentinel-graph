# Packet failure analysis — SentinelGraph postmortem 2/4

Read-only diagnostic synthesis. No training, extraction, reprocessing, or
protocol/registry/ADR change was performed for this document. Every number
below is traced to an existing report, ADR, or code path in this repo;
interpretations are labelled with a confidence level
(CONFIRMED / STRONGLY SUPPORTED / PLAUSIBLE / UNKNOWN).

Primary sources: `docs/adr/0038-packet-level-features-w1-predeclared.md`,
`docs/adr/0042-packet-feature-w1-results.md`,
`docs/research/packet_research_forensic_audit.md` (Stages 0+1),
`docs/adr/0079-packet-stage2-ablations-predeclared.md`,
`docs/research/packet_stage2_ablation_report.md`,
`docs/research/packet_aware_architecture.md`, `docs/adr/0080-packet-architecture-no-packet-stream.md`,
`docs/research/residual_transition_stage45_report.md` (ADR-0081/0082),
`docs/research/packet_value_assessment.md`,
`docs/research/packet_aware_experiment_report.md`, and the code cited inline.

## Headline findings

1. **The negative result is real but narrow.** The pooled 30 s packet24 block
   hurt every model class tested, on both validation days, with and without
   the host block, under matched regularisation, and as a dynamics-residual
   input (B−A PR-AUC −0.010 LR / −0.021 RF / −0.014 XGB / −0.030 GRU;
   residual transition-MAE −1.5% to −4.4%). That is a CONFIRMED bound on
   *that representation, consumed that way, on that surface*. It is not
   evidence that packet-level information is universally useless, and this
   document never claims that (audit §8).
2. **"Packet-level" mostly meant pooled header moments at flow resolution.**
   Packet24 collapses ~65k–110k capture-observed packets per 30 s state into
   24 global moments: no order, no flag transitions, no inter-arrival
   structure, no direction split, no per-host conditioning, no flow
   association. The structure that distinguishes packet data from flow data
   was destroyed before any model saw it (CONFIRMED by construction,
   `src/pipeline/packet_features.py`).
3. **The conditioning set already contained packet-derived information.**
   The host24 block (H) is itself computed from PCAP
   (`src/pipeline/host_packet_features.py`: fan-in/out maxima, SYN/RST host
   ratios, rare-port and small-packet fractions, 1 s-bin burstiness CV,
   coverage). So the tested question was never "packets vs no packets"; it
   was "does a second, globally pooled packet summary add anything over flow
   aggregates *plus* a per-host packet summary" — a much harder bar, and the
   payload/window/TTL groups largely re-encode H (Spearman |ρ| up to 0.90).
4. **Several packet24 groups were dead, saturated, or invalid as measured**:
   `log_window_max` at ceiling in 99.5% of dev states; fragmentation zero in
   74–84%; the retransmission estimator reports a non-credible 6–8% median
   rate and behaves as a volume/duplication proxy; TTL moments encode
   bidirectional population mix, not per-host behaviour (audit §3–§4).
5. **The one representation lead (C, 5 s subwindows) is unvalidated, not
   refuted.** C reached PR-AUC 0.229 alone from ~1% sampled-host coverage vs
   0.159 for full-coverage packet-only GRU, but coverage failed its
   predeclared validity bound by ~10×, hosts were size-stratified and
   biased, per-day results were unstable (0.141 / 0.297), A+C concat was
   below A, and subwindow ordering carried ~no measured value. C-form
   content (direction flags, flag transitions, IAT, burst) is PLAUSIBLY
   better aligned than pooled moments; nothing stronger is supported.
6. **Coverage gaps are structural, not incidental.** 2 of 5 ADR-0042 train
   days (including the large DDoS day, 20 Feb) had no usable PCAP and were
   constant-imputed; packet train support is brute-force + DoS only, with
   web-attack validation regime-inverted; infiltration/botnet exist only on
   exposed test days; CIDDS-001 has no PCAP, so no fresh packet test exists
   (ADR-0083/0084). Flood/scan/lateral/C2 packet value was largely never
   measured, in either direction.

Notation: Y = attack presence at horizons +1/+2/+4/+10 states
(30/60/120/300 s) unless stated; F = flow aggregate24; H = host24
(packet-derived, see above); P = a packet representation (which one matters —
§1). All Stage 2/4/5 numbers are dev-exploratory: train 14/15/16 Feb 2018,
validation 22/23 Feb, exposed test (28 Feb–2 Mar) never loaded in
Programme 2. ADR-0042 numbers are the historical exposed-test surface.

## 1. Exact configurations — five non-equivalent experiments

These representations differ in extraction, resolution, coverage, fusion,
objective, and split. Their results cannot be pooled into one statement
about "packet features".

### 1.1 Pooled 30 s packet24 (ADR-0038/0042; reused in Stage 2 arms B/E/F and Stage 4)

- **Fields (24/state):** TTL mean/std/log-distinct/low-frac (≤32); TCP window
  log-mean/log-std/zero-frac/log-max (unscaled advertised window); fragment
  frac/MF-frac/log-count; payload mean/std/zero-frac/large-frac (>1200 B)/
  7-bin size entropy; scan: log max distinct SYN dports per src, log count
  of srcs with ≥10 dports, scan-src frac, sequential-port frac;
  retransmission frac + log count; TCP/UDP frac.
  (`src/pipeline/packet_features.py:25-33,280-298`; ADR-0038.)
- **Extraction:** second extract-process-discard pass over 8 PCAP days,
  3,558/3,558 per-host entries, 353.41 GiB compressed, 819,672,735 packets,
  coverage 1.0 per covered day (`reports/pcap_packet_coverage.json`).
  Parser is manual Ethernet/IPv4/TCP/UDP fast path with dpkt fallback for
  pcapng (`packet_features.py:43-125`); the two paths compute payload
  differently and which entries took which path is unrecorded. VLAN-tagged,
  IPv6, and non-IP packets are silently dropped with no counter
  (`packet_features.py:63`). Non-first fragments have no transport header
  but are parsed as if they do (`:71-88`). TCP window scale option never
  parsed (`:79`); TCP header length unchecked before payload subtraction
  (`:80`, payload clamped at 0).
- **Resolution:** one vector per 30 s state on the corrected grid
  (state 0 = 08:00 AST, `state_index` in `src/pipeline/host_graph.py`);
  consumed as 10-state (5 min) sequences. Sub-30 s timing does not exist in
  this representation.
- **Direction:** none. No internal/external CIDR split, no
  initiator/responder split; both sides of every connection pool together.
- **Host attribution:** none retained. Per-entry sufficient statistics are
  merged globally; the only per-source structure surviving is the scan
  maxima/counts. Capture-observed counting with no dedup: internal–internal
  packets appear in two per-host captures and count twice, internal–external
  once, so pooled moments are topology-weighted (ADR-0038; audit §4.2).
- **Flow association:** none. Packets are never joined to CICFlowMeter flow
  records; labels are binned by flow *start*, so a long attack flow labels
  its start state while its packets appear in every state it spans
  (audit §4.9).
- **Missingness:** empty state = all zeros; denominators clamped at 1, so
  missing is indistinguishable from true zero except via a per-day coverage
  mask in fusion arms (`packet_features.py:301`; audit §3). Packet-only arm
  E has no mask at all. Tue-20/Wed-21 Feb have no usable PCAP.
- **Sampling:** none on covered days (full pass), but see duplication above;
  coverage 1.0 means entries processed, not packets captured without sensor
  loss (unrecorded).
- **Normalisation:** train-only mean/std for neural arms (ADR-0042: over the
  full 5-day train *including* the two constant-imputed days; Stage 2:
  covered train only), `StandardScaler` for LR, none for RF/XGB. No
  clipping/winsorisation anywhere in the block; outlier states
  (e.g. `payload_mean` max 2,218 B, above MTU payload) enter at full
  magnitude (audit §3).
- **Consumption / objective / split — two different experiments:**
  - *ADR-0042:* appended after F24+H24+mask (73 ch) into GRU (hidden 64,
    dropout 0.2, direct 73→64 input) and SentinelNet (packet channels
    lumped into the "host" stream, since the split is first-24 vs rest,
    delta-augmented; `scripts/programme_gru_host_own.py:233-293`). 5 seeds,
    20 epochs, best-validation-loss checkpoint, class-weighted BCE
    (pos_weight clipped 1–100) + 2×L1 attack-intensity loss, per-horizon
    thresholds on validation at FPR ≤5%. Chronological 5/2/3 split; 20/21
    Feb host+packet train-mean imputed + mask 0
    (`scripts/packet_feature_retrain.py`). Result (test, mean horizons,
    5-seed ensembles): GRU+host+packet F1 0.649 / ROC 0.879 vs GRU+host
    0.757 / 0.903; SentinelNet+packet 0.708 / 0.887 vs SentinelNet
    0.739 / 0.913; onsets 0/5 both packet arms vs 1/5 both comparators;
    per-seed F1 sd 0.204 (GRU) / 0.146 (SentinelNet) (ADR-0042).
  - *Stage 2 (ADR-0079):* same features, clean covered-train surface
    (14/15/16 Feb, 2,818 sequences; validation 22/23 Feb, 2,171), arms
    A=F+H+mask (49 ch), B=A+P (73), E=P (24), F=F+mask+P (49), G=F+mask
    (25). LR/RF/XGB on flattened 10×channels, one model per horizon
    (LR balanced, RF 400 trees, XGB 400/depth-4); GRU arms share
    projection-to-32 + identical 2-layer GRU-64, 5 seeds, fixed 25 epochs,
    no validation checkpoint, BCE with pos_weight
    (`scripts/packet_stage2_ablations.py:152-231`). Primary metric PR-AUC
    mean over horizons (h1 prevalence 0.150). B−A: LR −0.010, RF −0.021,
    XGB −0.014, GRU −0.030, both validation days, nearly every horizon.
    Full-5-day imputed sensitivity: B<A again (LR 0.178 vs 0.187; GRU
    0.174 vs 0.184), so the ADR-0042 negative is not explained by the
    imputation defect alone (Stage 2 report §1).

### 1.2 C — 5 s subwindow summaries (Stage 2 feasibility, ADR-0079)

- **Fields (24 per 5 s bin, 6 ordered bins per 30 s state):** log count,
  log payload bytes, SYN / SYN-ACK / ACK / PSH / FIN / RST fractions,
  flag-transition rate, SYN-ACK-per-SYN handshake proxy, IAT mean (log ms)
  and CV, max-100 ms-bin burst share, log distinct dports/srcs/dsts,
  TTL mean, window log-mean, payload mean (log) and zero-frac, TCP/UDP
  frac, internal-src frac, external-dst frac
  (`scripts/packet_stage2_cd_feasibility.py:54-61,185-203`).
- **Extraction / sampling:** bounded targeted re-extraction, dev days only;
  per day the 4 entries nearest the 20/40/60/80th compressed-size
  percentiles, ≤128 MiB each, 20 entries total, ~1.46 GiB, extract-process-
  discard, manifest in `reports/packet_stage2_cd.json`. Coverage
  0.80–1.05% of capture packets/day; median 225–426 sampled packets/state;
  25–41% of states ≥500 sampled packets; 92–100% subwindows non-empty.
  Predeclared validity bound (≥10% packets and ≥80% states ≥500, every day)
  **failed by ~10×** — feasibility diagnostic only, by precommitment.
- **Resolution:** 5 s bins; consumed as 60-step sequences (10 states × 6).
- **Direction:** partial only. `internal_src_frac` / `external_dst_frac`
  use a hard-coded `172.31.` prefix (`:69-70`); TTL/window/payload moments
  are still pooled across directions. No initiator/responder split.
- **Host attribution:** sampled entries are per-host captures (4 of ~450
  hosts/day) but merged anonymously — no per-host identity, maxima, or
  quantiles retained; attacker/victim inclusion unknown and not selected
  on. Distinct dport/src/dst counts are *summed across entries* (upper
  bound; sets capped at 4,096/bin, do not merge exactly; `:155-157,286-288`).
  Flag-transition and IAT statistics are within-entry only (previous-flag /
  previous-timestamp state per entry, IAT gaps ≥5 s discarded, attributed
  to the current bin; `:141-154`).
- **Flow association:** none, same as §1.1.
- **Missingness:** empty bin = zeros via clamped denominators; no coverage
  mask or coverage-fraction channel is fed to the model.
- **Normalisation / consumption / objective / split:** train mean/std;
  projection-to-32 + 2-layer GRU-64 (dropout 0.2), 5 seeds, 20 epochs,
  BCE pos_weight, Adam lr 1e-3 (`:220-255`); covered train 14/15/16,
  validation 22/23. Result: PR-AUC 0.229 ens5 (per-seed 0.194–0.246;
  22 Feb 0.141 / 23 Feb 0.297), vs E packet-only GRU 0.159 and A GRU 0.268.
  Eval-time shuffle of subwindow order within states: 0.225 (−0.003);
  reverse: 0.228 (−0.000) (`reports/packet_stage2_cd.json`).

### 1.3 D — bounded packet-event sequence (Stage 2 feasibility)

- **Fields (14/event):** log IAT ms, log payload, SYN/ACK/PSH/FIN/RST
  flags, is-TCP, TTL/255, log-window/11.09, internal-src, external-dst,
  dport-wellknown (<1024), dport-ephemeral (≥49152)
  (`packet_stage2_cd_feasibility.py:63-65`). No src/dst identity, no sport,
  no exact dport, no seq/retransmission, no fragmentation, no flow key.
- **Extraction / sampling:** same 20 sampled entries as C (~1% coverage).
  Per entry per state, only the **first 4,096 events** are stored
  (chronological truncation, not reservoir sampling; `:162`), then
  evenly-spaced subsample to ≤128 (`:170-173`), concatenated across the 4
  entries, then evenly-spaced subsample to ≤64 in `event_tensor`
  (`:379-387`). Because concatenation is entry-major and the final
  subsample does not re-sort by time, the consumed "sequence" is blocks of
  per-entry subsequences, not a globally time-ordered packet stream
  (verified in code; not noted in the Stage 2 report). IAT is computed
  within entry *after* the 128-subsample, so gaps are inflated by
  subsampling; first event IAT = 0.
- **Resolution:** event-level within state, capped at 64 events/state
  against a true ~65k–110k packets/state — a >1000:1 reduction before the
  encoder.
- **Direction / host / flow:** two binary direction flags per event; no
  host identity; no flow association.
- **Missingness:** zero-padding to 64 with **no length mask**; the event
  GRU's last hidden state is read after padding steps, and normalisation
  mean/std include the padding zeros (`:405-434`).
- **Consumption / objective / split:** event GRU (14→32) per state →
  2-layer GRU-64 over 10 states, 3 seeds, 8 epochs (effort cap; C got
  5 seeds × 20), BCE pos_weight, same covered split. Result: PR-AUC 0.188
  ens3 (per-seed 0.179–0.185) — above E, below C, far more compute/state.

### 1.4 Packet-only (arm E; C-alone and D-alone are its analogues)

E is packet24 alone (24 ch, no mask) under the Stage 2 protocol: LR 0.173,
RF 0.139, XGB 0.142, GRU 0.159 PR-AUC vs prevalence 0.150. Operating
characteristics are poor: E-LR h1 FPR at 0.5 is 0.341 (40.9 false
alarms/benign-hour proxy), ECE 0.266; E-GRU FPR 0.225 (Stage 2 report §1).
C-alone (0.229) and D-alone (0.188) are packet-only in content but at ~1%
biased coverage with different resolution/fusion — not comparable to E as
"the same experiment with better features", because coverage, hosts,
epochs (D), and sequence length all differ simultaneously.

### 1.5 Flow/host + packet fusions (B, F, A+C, Stage 4 residual)

- **B (F+H+mask+P, concat):** §1.1 Stage 2. Hurts in all four classes.
- **F (F+mask+P, no host):** LR 0.188 / GRU 0.206 — below A at equal
  dimension (49 ch) in all classes, and below G flow-only (LR 0.195 /
  GRU 0.214) in all classes. Packet24 hurts even where host redundancy
  cannot be blamed.
- **A+C pooled concat (post-hoc control):** C collapsed to state mean+max
  over its 6 subwindows (48 ch — order and 5 s resolution discarded at
  fusion), appended to A (97 ch), plain LR + GRU ens5
  (`scripts/packet_stage2_controls.py:82-97`). LR 0.199, GRU 0.236, both
  below A (0.215 / 0.268); GRU per-day 0.183/0.343 vs A 0.250/0.339.
- **Stage 4 packet residual diagnostic (ADR-0081/0082):** linear ridge
  (α=10, intercept unpenalised) from packet24 last-state + 10-state mean
  (48 dims), C-pooled last + mean (96), or both (144), to the direct-ridge
  compact-23 transition residual at steps 1/2/4, covered surface,
  transition subset (train-q75 τ) (`scripts/residual_transition_stage45.py:498-579`).
  The anchor conditions on last-state F+H only; packet regressors are not
  jointly fit with F+H history. Relative transition-MAE improvement:
  packet24 −1.5%, C-pooled −2.2%, packet+C −4.4%, negative at every step,
  both days, every arm.
- **Regularised/subset variants:** mechanical subset (drop 5 dead/redundant
  features, keep 19) LR 0.207 — recovers part of B's drop, still below A.
  Elastic-net B (C=0.03 by leave-one-train-day-out) 0.226 pooled, but the
  matched elastic-A control is 0.234 and beats it on both days: the
  "recovery" is a regularisation effect on F+H, not packet-attributable
  (Stage 2 report §2, §6). Volume-residualised retransmission: raw +0.003
  vs A pooled, residualised −0.002, neither per-day consistent (§2 probe 1).
- **No gated fusion was ever tested.** ADR-0080 explicitly rejected gating
  an input with no demonstrated incremental value; concat-first was the
  predeclared order and concat failed. Any claim about gated/attention
  fusion of packet input is UNKNOWN, not negative.

## 2. Information-loss analysis

Each row: mechanism → what is destroyed → which attack pattern that
structure would matter for → whether this dataset/surface could have shown
it. Pattern relevance is stated as *what the representation cannot express*;
dataset support is verified from audit §6 (dev packet-covered families:
brute force 14 Feb, DoS 15/16 Feb, web 22/23 Feb validation; DDoS 20/21 Feb
without PCAP; infiltration/botnet only on exposed test days). There is no
labelled lateral-movement or C2 family in the dev packet surface, and no
dedicated slow-scan/slowloris scenario with packet coverage — claims about
those patterns are unmeasured here, in either direction.

| Mechanism | Destroyed / distorted | Pattern it blinds | Verified support here |
|---|---|---|---|
| Global aggregation (packet24: one moment vector per 30 s over ~65k–110k packets, ~440 hosts) | Per-host/per-flow deviation; a single scanning or beaconing host is diluted ~1:440 in every moment except scan maxima | Recon (single scanner), lateral movement (one host fanning out internally), C2 (one host's periodic small packets) | Scan features' benign baseline already swamps the ≥10-ports/30 s signature (median ~3 benign scan-srcs/state; audit §3). Lateral/C2: no dev family — UNKNOWN |
| Bidirectional pooling (no internal/external or initiator/responder split in packet24; C splits only two fraction channels) | Who sent what to whom; TTL/window/payload mix both OS populations and both connection sides (`ttl_std` median 57.9 ≈ population mix) | Recon (inbound SYN vs outbound), DDoS (victim zero-window vs attacker), C2 (request/response asymmetry), lateral (internal→internal) | CONFIRMED as construction; TTL group actively harmful when permuted/removed (Stage 2 §3). DDoS direction value unmeasured (no train PCAP) |
| Identity erasure (no src/dst/sport/flow key in any consumed representation; D keeps only dport class) | Connection linkage across states; handshake completion per connection; per-flow size/IAT sequences | C2/beaconing (per-flow periodicity + size sequence), slow recon (1 port/min never reaches ≥10/30 s), lateral (same host, many internal dsts over minutes) | CONFIRMED absent. Cross-state identity was never represented, so its value is UNKNOWN, not negative |
| Per-host conditioning absent (packet24 global; C/D merge 4 sampled hosts anonymously) | Host-level maxima/quantiles for TTL/window/payload; which host is anomalous. (H retains some of this: fan maxima, max host share, SYN/RST host ratios — one reason P adds little over H) | All single-host patterns above | STRONGLY SUPPORTED as a redundancy explanation: H already carries per-host packet structure; P's global moments duplicate it worse |
| Flow–packet association absent (packets never joined to flow records; labels binned by flow start) | Packet behaviour *within* labelled flows vs background; long-flow packets appear in benign-labelled states and vice versa | Any pattern where flow label support ≠ packet support (long DoS/web flows, slow C2) | CONFIRMED mismatch (audit §4.9); magnitude unquantified — PLAUSIBLE contributor, not measured |
| Order destruction (packet24: only seq-port pairs + repeated-seq counters survive; A+C mean+max pooling; D entry-block ordering) | Flag-transition structure (SYN→SYN-ACK→ACK→PSH→FIN/RST), half-open state, request/response alternation | Recon (half-open scans), C2 (alternation), lateral (SMB/RDP handshake shape) | C retains a flag-transition *rate* (not per-connection transitions) and showed the only feasibility signal; ordering of C bins itself measured ~valueless (§4.4) |
| Window/resolution (30 s states; 10-state context; scan threshold per-30 s; seq-port `last_attempt_port` never expires within an entry, pairs can span hours) | Sub-30 s burst shape in packet24 (100 ms flood ≡ uniform trickle at equal counts); slow accumulation across states; correct state attribution of seq-port pairs | DDoS/DoS burst shape, beacon periodicity <30 s or ≫30 s, low-and-slow recon | C's 100 ms burst share + IAT at 5 s is the partial remedy tested; full-coverage version never run |
| Clipping/saturation (by construction, not winsorisation: `log_window_max` ceiling log1p(65535) in 99.5% of states; payload 7 fixed bins; scan threshold inside benign churn; D dport→2 classes, 64-event cap; C distinct-set cap 4,096) | Dynamic range exactly where the feature was supposed to discriminate | Window-based DoS/evasion signatures; payload-size C2 signatures; scan detection | CONFIRMED for `log_window_max` (5,058/5,084 dev states at ceiling; its +0.307 within-day label corr is driven by 26 off-ceiling states — audit §3) |
| Imputation / missingness-as-zero (empty state = 0 vector; 20/21 Feb constant train-mean packet vector + mask; E/C/D no mask or coverage channel) | Distinction between "no packets", "no capture", and "true zero"; DDoS packet behaviour in training; per-state coverage quality | DDoS above all (its train days are the imputed ones); any family concentrated on uncovered days | CONFIRMED defect; Stage 2 covered-surface + sensitivity runs show it is not the sole cause of the negative |
| Coverage (C/D ~1% of packets, 4 size-stratified hosts/day, attacker/victim inclusion unknown; packet24 full entries but capture-observed duplication, silent VLAN/IPv6 drop, unrecorded sensor loss) | Representativeness: C/D summaries describe a biased host subset, not the state; packet24 moments are topology-weighted | Any pattern whose actor is outside the sampled hosts (C/D) — i.e. most single-actor patterns | CONFIRMED bound failure (~10×); C/D results are feasibility-only by precommitment |
| Estimator invalidity (retransmission = repeated (4-tuple, seq) ever seen in entry, no expiry/ACK/dedup; window unscaled; fragment payload parsed as transport header; dpkt vs fast-path payload mismatch) | The measured quantity is not the named quantity: retrans median 6–8% is not credible LAN retransmission; window mixes scale regimes | Loss/congestion signatures (DoS), evasion (fragmentation, window) | CONFIRMED by code reading + observed levels (audit §4.3–4.5); frag prevalence too low to measure (74–84% zero) |

Net reading: packet24 destroyed, by construction, most of what packet data
has that flow data does not (order, timing, direction, identity, per-host
deviation), kept mainly what F+H already encode (volume, size mix, SYN
mix), and measured several of the remainder invalidly. C restored a subset
(direction fractions, transition rate, IAT, burst) at 5 s but at ~1%
biased coverage with identity/host/flow linkage still absent. D restored
event order in name but capped, truncated, entry-blocked, and unmasked it.

## 3. I(Y;P) vs I(Y;P | F,H) — where the conditional value went

Packet-only results show I(Y;P) > 0 for every representation tried: E-LR
0.173 vs prevalence 0.150; C-alone 0.229; D-alone 0.188 (all PR-AUC,
validation). Fitted B models also *use* P (ALL_PACKET conditional
permutation drop +0.012 LR / +0.026 GRU) yet rank worse than A. So the
failure is specifically conditional: I(Y;P | F,H) as *realised by these
estimators, fusions, and surfaces* is ≤ 0 net of estimation cost. That
decomposes into distinct, separately-evidenced causes — they should not be
collapsed into "packets are redundant":

- **Redundant with F+H (STRONGLY SUPPORTED for payload/window/TTL groups).**
  Payload group vs host `small_packet_frac`: ρ = −0.89 / −0.90 / +0.87 /
  −0.72 (four of five features |ρ| 0.72–0.90); payload features correlate
  0.988 with each other. `zero_window_frac` / `win_log_std` vs host
  `syn_noack_frac`: +0.83 / +0.76 — mostly SYN/RST mix, not flow control.
  `ttl_mean` vs `small_packet_frac` +0.79. LOGO removal of TTL or payload
  recovers B-LR 0.205 → 0.213 (near A 0.215); TTL permutation *improves*
  both LR and GRU. H being packet-derived (§1, headline 3) makes this
  unsurprising: the conditional question was P-over-(F + packet-derived H).
- **Poorly measured (CONFIRMED for retransmission, window-max, frag, scan
  thresholds).** Retransmission value collapses under volume
  residualisation (raw +0.003 → residualised −0.002 pooled, per-day
  inconsistent either way) and `log_retrans_count` correlates +0.56 with
  host distinct-src volume: H2 (volume/duplication proxy) supported.
  `log_window_max` is a constant in 99.5% of states. Frag is zero in
  74–84% — unmeasured at this prevalence, neither useful nor useless.
  Scan thresholds sit inside benign churn.
- **Poorly aligned (CONFIRMED construction; PLAUSIBLE magnitude).**
  30 s global pooling vs single-host/sub-second patterns (§2); flow-start
  label support vs packet presence support; seq-port pairs attributed to
  the wrong state; A+C fusion pooling away the 5 s resolution that was
  C's point; D's entry-block event order. Alignment failures mean even a
  real conditional signal would be attenuated before estimation.
- **Noisy / variance cost at this train size (STRONGLY SUPPORTED as
  mechanism, rejected as rescue).** 2,818 covered train sequences; adding
  24–48 channels (240–480 flattened tabular features) costs more variance
  than the signal repays: per-seed sd 0.15–0.20 in ADR-0042, subset/LOGO
  partial recovery, elastic recovery fully explained by the matched
  elastic-A control (0.234 > elastic-B 0.226, both days). Regularisation
  reveals no hidden packet signal; it removes F+H variance.
- **Under-covered (CONFIRMED).** No DDoS packet training data at all;
  brute-force/DoS train vs web validation (regime-inverted, ADR-0052);
  C/D at ~1% biased hosts; infiltration/botnet never in a packet training
  or validation surface; CIDDS-001 has no PCAP so the fresh confirmation
  could not retest packets (ADR-0083:184, ADR-0084). Conditional value for
  flood/scan/infiltration/botnet families is UNKNOWN, not measured-zero.
- **Poorly fused (PLAUSIBLE; largely untested).** Only concat fusion was
  tried: packet channels appended (GRU/LR/RF/XGB), lumped into SentinelNet's
  host stream, mean+max-pooled for A+C, last+mean linear residual for
  Stage 4. No coverage-aware gating, no per-host packet encoder, no
  flow-conditioned packet features, no multi-rate model earned by evidence.
  ADR-0080's reopening criteria (concat first, gating only after concat
  succeeds, coverage mask + quality channel mandatory) remain the frozen
  order. Fusion is an open variable, but current evidence gives no reason
  to expect gating to rescue an input with no concat-level signal.

**What would need a new PCAP dataset vs re-extraction vs existing artifacts:**

- *Existing artifacts suffice* (already done): subset/regularisation/
  residualisation/permutation probes on packet24; any reweighting of the
  24 pooled features. Further work here has no identified upside.
- *Re-extraction from the same CSE-CIC-IDS2018 bucket* (feasible, costly;
  full pass ~353 GiB over days, bounded passes ~1.5 GiB): C-form features
  at validity-bound coverage (≥10% packets, ≥80% states ≥500 sampled
  packets, every day — realistically far more than 4 hosts/day, chosen
  without label leakage), direction-split moments, per-host packet
  maxima/quantiles, corrected ACK-aware retransmission, handshake-
  completion rates. This tests H1 properly but inherits the dataset's
  limits: no DDoS PCAP on 20/21 Feb (structural), no lateral/C2 family,
  web-regime validation, flow-start labels.
- *New PCAP dataset required* for: DDoS/flood packet training support with
  direction attribution; labelled recon/lateral/C2/beaconing families;
  per-flow packet–label association (packet-level or flow-keyed ground
  truth); capture-loss and clock-quality records; a sealed/fresh surface
  with PCAP (CIDDS-001 cannot serve). Without these, claims about packet
  value for those patterns remain UNKNOWN regardless of modelling effort
  on CSE-CIC-IDS2018.

## 4. Why each failure mode occurred

### 4.1 Why packet24 hurt (not merely failed to help)

Four compounding causes, in evidenced order: (1) **redundancy + variance**:
24 extra channels (240 flattened) mostly re-encode H, at 2,818 train
sequences, under regime shift — B<A in LR/RF/XGB/GRU, both days, and F<G
shows it is not only host redundancy (packet24 is worse than nothing even
next to F alone). (2) **Actively harmful groups**: TTL permutation improves
both classes; LOGO TTL/payload removal recovers most of the LR drop —
bidirectional population-mix moments shift between train (brute/DoS) and
validation (web) regimes and the model leans on them. (3) **Score-shift
without rank gain**: transition analysis shows B raises scores broadly —
better Brier on sustained-attack/onset groups, worse on sustained-benign,
higher FPR (B-GRU h1 0.031 vs A-GRU 0.012; 3.8 vs 1.5 false
alarms/benign-hour) and worse PR-AUC. Packet input behaves like a volume/
attack-presence prior, not a discriminator. (4) **Invalid/dead features**
(retrans proxy, saturated window-max, sparse frag) add estimation noise
with no compensating signal. The 20/21 imputation defect (ADR-0042) is
real but exonerated as sole cause by the covered-surface and sensitivity
runs. Confidence: STRONGLY SUPPORTED as a joint explanation; the exact
share per cause is UNKNOWN (no factorial decomposition was run).

### 4.2 Why packet-only is insufficient

E carries signal (0.173 vs 0.150 prevalence) but with unusable operating
characteristics (FPR 0.341 at 0.5, ECE 0.266) and below every F/H arm.
Pooled moments lack the volume/host context F+H provide and the identity/
direction/order structure that would make packet data self-sufficient;
what remains is a noisy attack-presence correlate. C-alone (0.229) shows
content/resolution matter more than coverage for raw signal, but at ~1%
biased coverage with per-day spread 0.141–0.297 it is not a deployable or
validated standalone either. Existence of signal ≠ incremental value ≠
validated value (audit status vocabulary).

### 4.3 Why the C-form result is unreliable (in both directions)

Coverage failed the predeclared bound by ~10× (0.8–1.05% vs ≥10% packets;
25–41% vs ≥80% states ≥500); 4 size-stratified hosts/day with unknown
attacker/victim inclusion; distinct counts are summed upper bounds;
direction is two fraction channels, moments still pooled; no host identity
or flow linkage; no coverage channel fed to the model; per-day PR-AUC
0.141 vs 0.297 and per-seed 0.194–0.246. A+C concat below A further shows
the content does not survive naive fusion at this coverage. C is therefore
neither validated incremental value nor a refutation of 5 s direction/
transition/IAT features at proper coverage — it is a feasibility lead
whose error bars are dominated by sampling bias, exactly as ADR-0079
precommitted to report it.

### 4.4 Why shuffle/reverse are null

Eval-time permutation of subwindow order within each state: 0.229 → 0.225
(shuffle), 0.228 (reverse). Supported readings: (a) at ~1% coverage the
summaries' *content* (levels of SYN/IAT/burst/direction fractions) carries
the signal, not their 5 s ordering; (b) adjacent 5 s bins within a state
are highly correlated, so permutation is a weak perturbation; (c) the GRU
trained on this surface may have learned an approximately order-invariant
pooling, and eval-time shuffle of a trained model cannot detect value that
training never extracted (no retrain-under-shuffle control was run).
The null therefore bounds *ordering value as realised by this model at
this coverage* — sufficient, with A+C, to deny a multi-rate/sequence
architecture (ADR-0080) — but does not prove sub-state temporal structure
is valueless at proper coverage. Confidence: STRONGLY SUPPORTED for the
bounded claim; UNKNOWN beyond it.

### 4.5 Why packet residuals are negative

Stage 4 asked a different question — can P predict the *dynamics residual*
of F+H state transition (compact-23, steps 1/2/4, transition subset) —
and got −1.5% (packet24), −2.2% (C-pooled), −4.4% (both), every step and
day. Consistent causes: the residual target is what last-state F+H cannot
linearly predict; packet24 last+mean is largely a redundant/noisy function
of that same state (§3), C-pooled is ~1%-coverage and mean/max-collapsed,
and a linear ridge on 48–144 such dims at this train size pays variance
for no conditional structure — note both-blocks (−4.4%) is worse than
either alone, the signature of added-input variance, not of two
independent negative signals. The diagnostic also conditions only on
last-state anchor (not F+H history) and is linear-only, so it bounds
*linear residual* value, not all dynamics value. Within those bounds it
tightens the Stage 2 conclusion in an independent framing (risk ranking
and transition dynamics agree).

## 5. Hypothesis table

| Hypothesis | Evidence | Confidence | Unknown | Falsifier |
|---|---|---|---|---|
| Pooled 30 s packet24 has no incremental value over F+H on this dev surface, any tested class/fusion | B−A −0.010…−0.030 PR-AUC, both days; F<G; elastic-B<elastic-A; residual −1.5% | CONFIRMED (bounded to representation/surface) | Other surfaces, families, fusions | Per-day-consistent B>A under matched regularisation on a sealed surface |
| Failure is primarily representation: pooling destroys order/direction/identity/per-host structure where P differs from F | Construction audit §2; C content at 1% coverage (0.229) > full-coverage E-GRU (0.159); H (per-host packet) already in conditioning set | STRONGLY SUPPORTED | Whether restored structure adds value at proper coverage | Direction-split/per-host/flow-conditioned features at bound coverage also add nothing conditional on F+H |
| Payload/window/TTL groups are redundant with H | ρ up to 0.90 vs `small_packet_frac`/`syn_noack_frac`; LOGO TTL/payload recovery 0.205→0.213; TTL permutation improves | STRONGLY SUPPORTED | Non-linear conditional value beyond Spearman/LOGO probes | Group shows per-day-consistent conditional gain in a predeclared probe |
| Retransmission group is volume/duplication proxy, not loss signal | 6–8% median rate non-credible; estimator has no expiry/ACK/dedup; residualisation removes pooled gain; +0.56 volume corr | STRONGLY SUPPORTED | Corrected estimator's value | ACK-aware, expiry, dedup estimator retains conditional value after volume residualisation |
| Added-input variance at 2,818 train sequences drove much of the drop | Per-seed sd 0.15–0.20; subset/LOGO partial recovery; both-blocks residual worse than either | STRONGLY SUPPORTED (mechanism) | Share vs redundancy/regime shift | Regularised/selected packet subset beats matched no-packet control per-day (already failed for elastic/subset) |
| Scan/TTL/frag groups as defined have no conditional value at 30 s pooling | Permutation ≤0 (TTL harmful); frag 74–84% zero; scan threshold inside benign churn | STRONGLY SUPPORTED (TTL/frag); PLAUSIBLE (scan, class-mixed) | Per-host/direction variants; frag at higher prevalence | Per-host/direction variants show positive conditional value |
| C-form (5 s direction/transition/IAT/burst) carries conditional signal | 0.229 alone from ~1% coverage vs E 0.159; but A+C<A, per-day 0.141/0.297, bound failed ~10× | PLAUSIBLE | Everything at proper coverage; fusion form | Predeclared bound-coverage C test: A+C ≤ A per-day under matched controls |
| Subwindow ordering carries no value | Shuffle −0.003, reverse −0.000 (eval-time, trained model, ~1% coverage) | STRONGLY SUPPORTED (bounded); UNKNOWN beyond | Retrain-under-shuffle; proper coverage; finer bins | Ordered model beats shuffle-retrained control per-day at bound coverage |
| Packet value for DDoS/recon/lateral/C2/infiltration/botnet | No DDoS train PCAP; no lateral/C2 dev family; infiltration/botnet test-only; CIDDS-001 no PCAP | UNKNOWN | All of it | New PCAP dataset with labelled families + sealed surface (ADR-0080 reopening criteria) |
| Gated/coverage-aware fusion would rescue packet input | Never tested; concat failed in B and A+C; ADR-0080 froze concat-first order | UNKNOWN | Gate behaviour with coverage/quality channels | Concat succeeds first, then gated > concat per-day on sealed surface |
| Packet-level information is universally useless | Contradicted by I(Y;P)>0 in E/C/D and by untested structure/families above | UNKNOWN — explicitly not claimed | — | Would require bound-coverage, identity/direction/flow-conditioned tests across families, all negative |

**Bottom line:** SentinelGraph's packet programme produced a well-bounded
negative for globally pooled 30 s header moments consumed by concat over
flow + (packet-derived) host features, a feasibility lead for 5 s
direction/transition/IAT content that failed its coverage bound, and no
measurement at all for several families where packet structure is most
plausibly decisive. The no-packet-stream architecture (ADR-0080) is the
correct decision on this evidence. Reopening requires the frozen ADR-0080
criteria — predeclared ADR, sealed/fresh PCAP surface, validity-bound
coverage, C-form representation, concat-before-gated fusion, matched
controls, per-day-consistent incremental gain — and, for flood/lateral/C2
claims, a dataset this repo does not contain.
