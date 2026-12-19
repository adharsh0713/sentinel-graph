# ADR-0038: Phase W1 packet-level features — definitions predeclared

Date: 2026-12-19
Status: Accepted (predeclared before extraction results; no promotion)

## Context

Owner directed Phase W1 on 2026-12-19 after reviewing the originating
problem statement (AI-based network attack forecasting): both flow-level
and packet-level features are required. Flow-level aggregates (24) and
host features (24, ADR-0023) exist. The packet-level groups named in the
statement — TTL values/variance, TCP window size, IP fragment flags,
payload size distribution, port-scan signatures, retransmission counts —
were never extracted. The full-coverage PCAP pass (ADR-0030/0037) was
extract-process-discard and its aggregates do not contain these fields,
so W1 is a second extraction pass over the same 8 days / 3,558 entries
(~353 GiB compressed), same extract-process-discard streaming, raw never
retained. Tue-20/Wed-21 have no usable PCAP (RAR / excluded as before);
their packet block is train-mean imputed + coverage mask, exactly the
ADR-0023 host-block handling. No feature is faked for uncovered days.

## Decision: packet feature block (24 features per 30s state)

Aligned to the corrected 30s grid (ADR-0019; state 0 = 08:00 AST,
`state_index`), capture-observed counting with no dedup, consistent with
ADR-0017/0023/0030 (internal-internal packets seen in two host captures
count twice). All definitions below are fixed before any test evaluation.
Empty state (no observed packets): every feature 0. Denominators are
clamped at 1; fractions are therefore 0, never NaN.

TTL (IPv4 header TTL, all IPv4 packets):
1. `ttl_mean` — mean TTL.
2. `ttl_std` — population std of TTL (variance via sum/sum-of-squares).
3. `log_ttl_distinct` — log1p of distinct TTL values in state.
4. `ttl_low_frac` — fraction of packets with TTL <= 32.

TCP window (TCP packets only; advertised window field, unscaled):
5. `win_log_mean` — mean of log1p(window).
6. `win_log_std` — population std of log1p(window).
7. `zero_window_frac` — fraction of TCP packets with window == 0.
8. `log_window_max` — log1p of max window in state.

IP fragmentation (all IPv4 packets; flags/offset field):
9. `frag_frac` — fraction with MF flag set or fragment offset > 0.
10. `frag_mf_frac` — fraction with MF flag set.
11. `log_frag_count` — log1p of fragmented packet count.

Payload size (IP total length - IP header - TCP/UDP header, >= 0;
non-TCP/UDP payload = IP total length - IP header):
12. `payload_mean` — mean payload bytes.
13. `payload_std` — population std of payload bytes.
14. `payload_zero_frac` — fraction with payload == 0.
15. `payload_large_frac` — fraction with payload > 1200 bytes.
16. `payload_size_entropy` — Shannon entropy (nats) over 7 fixed bins:
    0, 1-64, 65-256, 257-512, 513-1024, 1025-1460, >1460 bytes.

Port-scan signatures (SYN set, ACK clear = connection attempts):
17. `log_max_dst_ports_per_src` — log1p of max, over source hosts, of
    distinct destination ports attempted in state.
18. `log_scan_srcs` — log1p of source hosts attempting >= 10 distinct
    destination ports in state.
19. `scan_src_frac` — those scan sources / distinct attempt sources.
20. `seq_port_frac` — among consecutive connection attempts from the
    same (src, dst) pair within one capture entry (time order), fraction
    where destination port increments by exactly 1. Pairs are counted
    within-entry only (merge sums numerators/denominators); a scan split
    across captures is undercounted, never invented.

Retransmissions (TCP packets with payload > 0):
21. `retrans_frac` — fraction whose (src, dst, sport, dport, seq) was
    already seen earlier in the same capture entry. Within-entry only,
    same undercount caveat as (20); capture-observed duplicates across
    entries are not retransmissions and are not counted as such.
22. `log_retrans_count` — log1p of retransmission count.

Protocol mix (all IPv4 packets):
23. `tcp_frac` — fraction TCP.
24. `udp_frac` — fraction UDP. (Remainder is ICMP/other.)

## Extraction plan

- `src/pipeline/packet_features.py`: packet parser (manual Ethernet/
  IPv4/TCP/UDP fast path, dpkt fallback for pcapng) + per-entry partial
  sufficient statistics (sums, sums of squares, counts, bin counts, TTL
  value sets, per-src attempted-port sets, within-entry seq/port-order
  counters) + exact merge to per-day `(n_states, 24)` arrays aligned to
  `data/states_unified` rows by grid offset, as in `pcap_full_merge.py`.
- `scripts/pcap_packet_stream.py`: resumable extract-process-discard
  over the 8 days using the existing inventory and Range-resume fetch;
  smallest-first, previously-failed entries deferred, atomic manifest,
  single-instance lock, time budget — the ADR-0030 lessons applied from
  day one. Partials in `data/packet_features_full/partials/<day>/`.
- Proof before full launch: cheapest entries end-to-end, feature sanity
  ranges, grid alignment, determinism (same entry twice -> identical
  partial), merge of proof partials.
- Full stream runs in hourly foreground chunks via keeper cron
  `sentinelgraph-packet-stream` (detached processes die in this VM).
  Expected duration days at observed ~1-3 MiB/s aggregate.

## Predeclared evaluation (on stream completion)

Locked protocol unchanged: chronological 5/2/3, 10x30s states, 5 seeds
(42, 1, 7, 123, 2024), 20 epochs, per-horizon thresholds on validation
at FPR<=5% (alert-budget policy, ADR-0020), horizons 30/60/120/300s.
Arms: GRU + aggregate + host + packet; SentinelNet + packet block.
Comparators: GRU+host full-coverage F1 0.757 / quiet h1 0.674 /
onsets 1/5 / 39 episodes; SentinelNet full-coverage 0.739 / 0.623 /
1/5 / 42; champion 0.707 / 0.213 / 0/5 / 16 (ADR-0037/0031).
Report mean-over-horizons F1, ROC, PR, val ROC, per-day h1 (28 Feb /
1 Mar infiltration / 2 Mar botnet), quiet h1, ECE, alert episodes
(total/false), onsets x/5. Sustained-risk language only; onsets 1/5 is
not early warning. No threshold/seed/feature retro-selection from test;
any feature-group ablation is a new predeclared hypothesis, not a
post-hoc edit. Results in a follow-up ADR + Evaluation view + issue
comment. NO champion promotion: owner decision via registry gate
(ADR-0033), including serving-contract work for live packet extraction.

## Consequences

- W1 closes the packet-level feature gap; W2 (world-model transition
  dynamics + rollout) and W3 (MITRE stage progression) remain separate
  phases and are not claimed by W1.
- Serving contract unchanged in W1: champion still consumes aggregate +
  host blocks; packet block is challenger evidence until promoted.
