# Packet-level feature pipeline

Standalone summary of the packet-level work (ADR-0038 predeclared,
ADR-0042 results). Flow-level features capture aggregate behaviour;
packet-level features were built to expose timing and sequencing patterns
that flow aggregates hide, such as a slow reconnaissance scan.

## What was built

A 24-feature packet block computed per 30-second state on the corrected
grid, from raw PCAP:

- TTL: mean, std, distinct count (log), low-TTL fraction
- TCP window: log mean, log std, zero-window fraction, log max
- IP fragmentation: fragment fraction, MF-flag fraction, log count
- Payload size: mean, std, zero fraction, large fraction, size entropy
- Port-scan signatures: max destination ports per source (log), scan
  source count (log) and fraction, sequential-port fraction
- Retransmissions: fraction and log count
- Protocol mix: TCP and UDP fractions

Empty states are explicit zeros, never NaN. Sequential-port and
retransmission features are computed within each per-host capture entry,
so they undercount across captures; that caveat is documented in
ADR-0038 and the values are never invented to compensate.

Code: `src/pipeline/packet_features.py` (parser, mergeable sufficient
statistics, exact merge), `scripts/pcap_packet_stream.py` (resumable
extract-process-discard streaming), `scripts/pcap_packet_merge.py`.

## Scale processed

The full pass streamed all 8 selected days of CSE-CIC-IDS2018 per-host
captures: 3,558/3,558 entries, 353.41 GiB compressed, coverage fraction
1.0 on every day, 819,672,735 packets observed. Raw PCAP was meant
to be discarded after aggregation; peak disk was the largest single
entry plus aggregates. An earlier host-graph pass processed the same
corpus for host features (ADR-0030/0037).

Correction (2026-12-27, ADR-0085): 267 temporary per-entry captures
(`_tmp_*.pcap`, 70.922 GiB) in fact survived the original
extract-process-discard pass under `data/packet_features_full/`,
contrary to the discard claim above. They were discovered by the
Programme 2 forensic audit, not used in Programme 2, inventoried
with SHA-256 hashes
(`reports/cleanup/tmp_pcap_deletion_manifest.json`) and deleted on
2026-12-27. Raw temporary captures have now been removed; derived
packet features and experiment artifacts remain.

## Result: documented negative

Both predeclared arms lost against their non-packet counterparts under
the locked protocol (5/2/3, 5 seeds, validation FPR at most 5%):

| Model | F1 | Quiet h1 | Onsets | Episodes |
|---|---:|---:|---:|---:|
| GRU+host+packet | 0.649 | 0.500 | 0/5 | 40 |
| GRU+host | 0.757 | 0.674 | 1/5 | 39 |
| SentinelNet+packet | 0.708 | 0.481 | 0/5 | 46 |
| SentinelNet | 0.739 | 0.623 | 1/5 | 42 |

At 30-second state resolution, this packet block adds noise rather than
signal for sustained-risk forecasting on this dataset. Per-seed stability
also worsened. The block was not adopted into the champion, and no
feature subset was retro-selected from test results.

## Why it is retained

- Evasion analysis: TTL, window, fragmentation and scan signatures are
  the features an evasion-aware deployment would monitor even when they
  do not improve this forecast target.
- Critical-infrastructure and enterprise telemetry often arrives as
  PCAP first; the extractor is a tested, offline, resumable path from
  capture to state features.
- The negative result is itself evidence: it bounds what packet-level
  aggregation at 30 s can add over flow + host features, and any future
  packet claim must beat this recorded baseline under a predeclared
  protocol.

## Limits

Two training days (20/21 Feb) have no usable PCAP in the selected set;
their packet block is train-mean imputed with a coverage mask, never
faked. Cross-dataset transfer of the packet block was not measured and
is not claimed.
