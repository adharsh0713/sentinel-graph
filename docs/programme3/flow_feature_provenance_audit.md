# Flow feature provenance audit (Programme 3, additional investigation A)

Date: 2026-12-27. Branch `research/programme3-phase1`. Read-only audit of the
original schema: header of `data/raw/CIC-IDS2018/*_TrafficForML_CICFlowMeter.csv`
(80 columns, verified identical field list on the Wednesday-14 file; pipeline
reads by normalised name) traced through `src/pipeline/data_pipeline.py`
(`COLUMN_MAP`, `NUMERIC_FLOW_COLUMNS`, `engineer_flow_features`,
`STATE_AGGREGATIONS`), `config/pipeline.yaml`, `src/pipeline/m2_inference.py`
(`FEATURES`), host24 (`src/pipeline/host_packet_features.py`) and packet24
(`src/pipeline/packet_features.py`).

## Headline findings (CONFIRMED from code)

1. **Only 19 of 80 raw fields are even mapped** in `COLUMN_MAP`. 61 fields are
   discarded at read time (`usecols` in chunked build), before any feature
   selection could occur.
2. **Of the 19 mapped, only 10 raw fields reach flow24** (duration, fwd/bwd
   packets, fwd/bwd bytes, byte rate, packet rate, SYN/ACK/RST counts),
   expanded by derivation + mean/sum/max aggregation into 24 channels.
   Six mapped fields are silently dropped at state aggregation:
   `dst_port`, `protocol`, `fin_count`, `flow_iat_mean`, `flow_iat_std`,
   `packet_length_mean`, `packet_length_std` (seven counting both pkt-len).
   They are cleaned, typed, carried through interim data, then never used.
3. flow24 therefore contains **no port behaviour, no protocol mix, no
   inter-arrival timing, no FIN/PSH/URG/ECE termination behaviour, no
   direction-specific packet-size shape, no header/window behaviour, and no
   active/idle burst structure**. Port/protocol information reaches the
   champion only through host24 (packet-derived: dst-port entropy, distinct
   ports, rare-port fraction) and packet24 (tcp/udp fraction) in research
   arms. This is a genuine representation gap, not a tuning gap.
4. No identifiers exist in this schema beyond Dst Port (no IPs in the
   TrafficForML files). Label is target-only. Leakage risk in omitted fields
   is low; the main artefact risks are CICFlowMeter bulk-transfer fields
   (mostly zero), subflow duplicates of totals, and completed-flow semantics
   (Active/Idle, IAT totals, header lengths are only final at flow end, so
   live partial-flow values differ from training semantics).
5. Near-duplicates of existing channels: Pkt Len Mean / Pkt Size Avg vs
   avg_packet_size; Subflow Fwd/Bwd Pkts/Byts vs totals; Fwd/Bwd Seg Size Avg
   vs direction packet-size means. These are excluded from F-expanded or
   represented once.

## Provenance table

| Raw field | Currently used? | Derived feature | Aggregation | Exclusion reason | Potential research value |
|---|---|---|---|---|---|
| Dst Port | mapped, dropped | none in flow24; host24 has port entropy/rare frac | none | ADR-0003 identifier-memorisation concern | HIGH: port behaviour only via host24 packet pass |
| Protocol | mapped, dropped | none in flow24; packet24 tcp/udp frac | none | undocumented | HIGH: protocol mix absent from flow24 |
| Timestamp | index only | 30s binning (12h corrected) | bin key | not a feature by design | temporal alignment |
| Flow Duration | yes | flow_duration | mean/max | - | already in |
| Tot Fwd Pkts | yes | total_packets,fwd_ratio | mean/sum/max via derived | - | already in |
| Tot Bwd Pkts | yes | total_packets,bwd_ratio | mean/sum/max via derived | - | already in |
| TotLen Fwd Pkts | yes | total_bytes,avg_packet_size | mean/sum/max via derived | - | already in |
| TotLen Bwd Pkts | yes | total_bytes,avg_packet_size | mean/sum/max via derived | - | already in |
| Fwd Pkt Len Max | no | none | none | never mapped in COLUMN_MAP; undocumented | direction packet-size shape; partly duplicate |
| Fwd Pkt Len Min | no | none | none | never mapped in COLUMN_MAP; undocumented | direction packet-size shape; partly duplicate |
| Fwd Pkt Len Mean | no | none | none | never mapped in COLUMN_MAP; undocumented | direction packet-size shape; partly duplicate |
| Fwd Pkt Len Std | no | none | none | never mapped in COLUMN_MAP; undocumented | direction packet-size shape; partly duplicate |
| Bwd Pkt Len Max | no | none | none | never mapped in COLUMN_MAP; undocumented | direction packet-size shape; partly duplicate |
| Bwd Pkt Len Min | no | none | none | never mapped in COLUMN_MAP; undocumented | direction packet-size shape; partly duplicate |
| Bwd Pkt Len Mean | no | none | none | never mapped in COLUMN_MAP; undocumented | direction packet-size shape; partly duplicate |
| Bwd Pkt Len Std | no | none | none | never mapped in COLUMN_MAP; undocumented | direction packet-size shape; partly duplicate |
| Flow Byts/s | yes | byte_rate | mean/max | - | already in |
| Flow Pkts/s | yes | packet_rate | mean/max | - | already in |
| Flow IAT Mean | mapped, dropped | none | none | undocumented | HIGH: timing distribution absent |
| Flow IAT Std | mapped, dropped | none | none | undocumented | HIGH: burstiness |
| Flow IAT Max | no | none | none | never mapped; undocumented | HIGH: direction timing/burst |
| Flow IAT Min | no | none | none | never mapped; undocumented | HIGH: direction timing/burst |
| Fwd IAT Tot | no | none | none | never mapped; undocumented | HIGH: direction timing/burst |
| Fwd IAT Mean | no | none | none | never mapped; undocumented | HIGH: direction timing/burst |
| Fwd IAT Std | no | none | none | never mapped; undocumented | HIGH: direction timing/burst |
| Fwd IAT Max | no | none | none | never mapped; undocumented | HIGH: direction timing/burst |
| Fwd IAT Min | no | none | none | never mapped; undocumented | HIGH: direction timing/burst |
| Bwd IAT Tot | no | none | none | never mapped; undocumented | HIGH: direction timing/burst |
| Bwd IAT Mean | no | none | none | never mapped; undocumented | HIGH: direction timing/burst |
| Bwd IAT Std | no | none | none | never mapped; undocumented | HIGH: direction timing/burst |
| Bwd IAT Max | no | none | none | never mapped; undocumented | HIGH: direction timing/burst |
| Bwd IAT Min | no | none | none | never mapped; undocumented | HIGH: direction timing/burst |
| Fwd PSH Flags | no | none | none | never mapped; undocumented | flag behaviour beyond SYN/ACK/RST |
| Bwd PSH Flags | no | none | none | never mapped; undocumented | flag behaviour beyond SYN/ACK/RST |
| Fwd URG Flags | no | none | none | never mapped; undocumented | flag behaviour beyond SYN/ACK/RST |
| Bwd URG Flags | no | none | none | never mapped; undocumented | flag behaviour beyond SYN/ACK/RST |
| Fwd Header Len | no | none | none | never mapped; undocumented | header overhead ratio |
| Bwd Header Len | no | none | none | never mapped; undocumented | header overhead ratio |
| Fwd Pkts/s | no | none | none | never mapped; undocumented | direction rates |
| Bwd Pkts/s | no | none | none | never mapped; undocumented | direction rates |
| Pkt Len Min | no | none | none | never mapped in COLUMN_MAP; undocumented | direction packet-size shape; partly duplicate |
| Pkt Len Max | no | none | none | never mapped in COLUMN_MAP; undocumented | direction packet-size shape; partly duplicate |
| Pkt Len Mean | mapped, dropped | avg_packet_size is bytes/packets, not this | none | undocumented; near-duplicate of avg_packet_size | low, duplicate |
| Pkt Len Std | mapped, dropped | none | none | undocumented | packet-size dispersion |
| Pkt Len Var | no | none | none | never mapped in COLUMN_MAP; undocumented | direction packet-size shape; partly duplicate |
| FIN Flag Cnt | mapped, dropped | none | none | undocumented | termination behaviour |
| SYN Flag Cnt | yes | syn_rate | mean/max of per-flow ratio | - | already in |
| RST Flag Cnt | yes | rst_rate | mean/max of per-flow ratio | - | already in |
| PSH Flag Cnt | no | none | none | never mapped; undocumented | flag behaviour beyond SYN/ACK/RST |
| ACK Flag Cnt | yes | ack_rate | mean/max of per-flow ratio | - | already in |
| URG Flag Cnt | no | none | none | never mapped; undocumented | flag behaviour beyond SYN/ACK/RST |
| CWE Flag Count | no | none | none | never mapped; undocumented | flag behaviour beyond SYN/ACK/RST |
| ECE Flag Cnt | no | none | none | never mapped; undocumented | flag behaviour beyond SYN/ACK/RST |
| Down/Up Ratio | no | none | none | never mapped; undocumented | direction asymmetry, complements fwd/bwd ratio |
| Pkt Size Avg | no | none | none | never mapped in COLUMN_MAP; undocumented | direction packet-size shape; partly duplicate |
| Fwd Seg Size Avg | no | none | none | never mapped in COLUMN_MAP; undocumented | direction packet-size shape; partly duplicate |
| Bwd Seg Size Avg | no | none | none | never mapped in COLUMN_MAP; undocumented | direction packet-size shape; partly duplicate |
| Fwd Byts/b Avg | no | none | none | never mapped; bulk-transfer fields mostly zero in CICFlowMeter | low, sparse/artefact-prone |
| Fwd Pkts/b Avg | no | none | none | never mapped; bulk-transfer fields mostly zero in CICFlowMeter | low, sparse/artefact-prone |
| Fwd Blk Rate Avg | no | none | none | never mapped; bulk-transfer fields mostly zero in CICFlowMeter | low, sparse/artefact-prone |
| Bwd Byts/b Avg | no | none | none | never mapped; bulk-transfer fields mostly zero in CICFlowMeter | low, sparse/artefact-prone |
| Bwd Pkts/b Avg | no | none | none | never mapped; bulk-transfer fields mostly zero in CICFlowMeter | low, sparse/artefact-prone |
| Bwd Blk Rate Avg | no | none | none | never mapped; bulk-transfer fields mostly zero in CICFlowMeter | low, sparse/artefact-prone |
| Subflow Fwd Pkts | no | none | none | never mapped; undocumented | subflow share; near-duplicate of totals |
| Subflow Fwd Byts | no | none | none | never mapped; undocumented | subflow share; near-duplicate of totals |
| Subflow Bwd Pkts | no | none | none | never mapped; undocumented | subflow share; near-duplicate of totals |
| Subflow Bwd Byts | no | none | none | never mapped; undocumented | subflow share; near-duplicate of totals |
| Init Fwd Win Byts | no | none | none | never mapped; undocumented | TCP window behaviour, packet-complementary |
| Init Bwd Win Byts | no | none | none | never mapped; undocumented | TCP window behaviour, packet-complementary |
| Fwd Act Data Pkts | no | none | none | never mapped; undocumented | data-bearing fwd packets |
| Fwd Seg Size Min | no | none | none | never mapped in COLUMN_MAP; undocumented | direction packet-size shape; partly duplicate |
| Active Mean | no | none | none | never mapped; undocumented | burst/idle structure; needs completed flow live |
| Active Std | no | none | none | never mapped; undocumented | burst/idle structure; needs completed flow live |
| Active Max | no | none | none | never mapped; undocumented | burst/idle structure; needs completed flow live |
| Active Min | no | none | none | never mapped; undocumented | burst/idle structure; needs completed flow live |
| Idle Mean | no | none | none | never mapped; undocumented | burst/idle structure; needs completed flow live |
| Idle Std | no | none | none | never mapped; undocumented | burst/idle structure; needs completed flow live |
| Idle Max | no | none | none | never mapped; undocumented | burst/idle structure; needs completed flow live |
| Idle Min | no | none | none | never mapped; undocumented | burst/idle structure; needs completed flow live |
| Label | target only | is_attack / family | future target | leakage if feature (ADR-0003) | none as feature |

## Information-loss assessment by behaviour class

- **Port behaviour:** absent from flow24 (ADR-0003 identifier concern);
  present only as host24 entropy/rare-port summaries from the packet pass.
  Flow-side port composition (entropy, distinct, rare fraction) is computable
  without memorising individual ports. Loss: CONFIRMED.
- **Protocol-specific:** absent from flow24; packet24 tcp/udp fraction only.
  Loss: CONFIRMED.
- **IAT timing distributions:** mapped then dropped; no timing channel at
  all in flow24. Loss: CONFIRMED, largest single gap vs packet timing claims.
- **Forward/backward characteristics:** only packet-count ratios; no
  direction packet-size, rate, header, or window asymmetry. Partial loss.
- **Establishment/termination:** SYN/ACK/RST rates present; FIN/PSH/URG/ECE/CWE
  absent. Partial loss.
- **Burstiness:** no Active/Idle, no IAT dispersion; host24 burstiness_cv is
  packet-count based. Partial loss.
- **Peer/connection diversity:** no flow-side peer fields exist in schema
  (no IPs); host24 covers this from packets. Not a flow-schema loss.
- **Direction-aware change:** ratios only; Down/Up and direction rates absent.

## Live-pipeline availability

Dst Port/Protocol/flag counts/init-window are available early in a flow.
IAT, Active/Idle, header lengths, subflow and bulk fields are
completed-flow statistics: live partial-flow values are systematically
smaller/undefined, so any F-expanded win is an offline-representation result
until live parity is separately proven. This mirrors the existing flow24
caveat (duration/rates also finalise at flow end) but is stronger for
Active/Idle.

## Conclusion

flow24 is a volume/rate/direction-ratio summary, not a comprehensive flow
representation. Whether the omitted information is *incrementally predictive*
is an empirical question for the preregistered complementarity experiment; this
audit establishes only that the information was never tested in flow form.
