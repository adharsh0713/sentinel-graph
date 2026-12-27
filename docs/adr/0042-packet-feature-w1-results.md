# ADR-0042: Phase W1 packet-feature results — packet block does not help

Date: 2026-12-22
Status: Accepted (results recorded; no champion promotion — owner decision)

## Context

ADR-0038 predeclared the 24-feature packet block (TTL, TCP window,
IP fragmentation, payload size, port-scan signatures, retransmissions,
protocol mix) and a second extract-process-discard pass over the same
8 days / 3,558 per-host entries. That stream finished 2026-12-22:
3,558/3,558 entries, 353.41/353.41 GiB compressed, coverage fraction
1.0 on every day, 819,672,735 packets observed
(`reports/pcap_packet_coverage.json`). Merge
(`scripts/pcap_packet_merge.py`) produced per-day `(n_states, 24)`
arrays on the corrected 30s grid; no raw PCAP was retained.

Both predeclared arms were retrained under the locked protocol,
unchanged: chronological 5/2/3, 10x30s states, 5 seeds
(42, 1, 7, 123, 2024), 20 epochs, horizons 30/60/120/300s,
per-horizon thresholds on validation at FPR<=5% (alert-budget policy,
ADR-0020). Only change vs the ADR-0037 full-coverage arms: the
24-feature packet block appended after aggregate 24 + host 24 +
coverage mask (input dim 73). Tue-20/Wed-21 packet and host blocks are
train-mean imputed + coverage mask, exactly as ADR-0038 declared; no
feature is faked for uncovered days. No test tuning, no
threshold/seed/feature retro-selection. Runner:
`scripts/packet_feature_retrain.py`; report:
`reports/packet_feature_retrain.json`.

## Results (5-seed ensembles, test, mean over horizons)

| Model | F1 | ROC | PR | Val ROC | Quiet h1 | ECE | Episodes | Onsets |
|---|---|---|---|---|---|---|---|---|
| GRU+host+packet full-coverage | 0.649 | 0.879 | 0.852 | 0.586 | 0.500 | 0.115 | 40 (5 false) | 0/5 |
| SentinelNet+packet full-coverage | 0.708 | 0.887 | 0.863 | 0.589 | 0.481 | 0.233 | 46 (6 false) | 0/5 |
| GRU+host full-coverage (ADR-0037) | 0.757 | 0.903 | 0.869 | 0.582 | 0.674 | 0.126 | 39 (14 false) | 1/5 |
| SentinelNet full-coverage (ADR-0037) | 0.739 | 0.913 | 0.876 | 0.589 | 0.623 | 0.163 | 42 (13 false) | 1/5 |
| Champion SentinelNet subset (ADR-0031) | 0.707 | 0.832 | 0.833 | 0.597 | 0.213 | 0.143 | 16 (4 false) | 0/5 |

Per-day h1 F1 (28 Feb / 1 Mar infiltration / 2 Mar botnet):
GRU+host+packet 0.665/0.336/0.788; SentinelNet+packet
0.634/0.328/0.878. Comparators: GRU+host full 0.783/0.566/0.848;
SentinelNet full 0.763/0.484/0.841.

Per-seed stability is poor in both packet arms: GRU+host+packet mean
test F1 0.514 (sd 0.204, range 0.249-0.750), SentinelNet+packet 0.654
(sd 0.146, range 0.414-0.805). Onsets caught per seed: GRU arm
[1, 0, 0, 0, 1], SentinelNet arm [0, 0, 1, 0, 0]; both ensembles
0/5. Ensemble false-episode counts fell (5-6 vs 13-14) only because
recall fell with them; total episodes did not improve (40/46 vs
39/42).

## Decision

- **The packet block, as defined in ADR-0038, does not help.** Both
  arms lose F1, ROC, quiet-day h1 and the single caught onset against
  their ADR-0037 full-coverage counterparts, at similar or higher
  episode counts. SentinelNet+packet (0.708) only matches the
  champion's F1 (0.707) while firing 46 episodes against the
  champion's 16 and with far worse calibration (ECE 0.233 vs 0.143).
  This is a negative result and is recorded as one.
- **No champion promotion, no serving-contract change.** The champion
  still consumes aggregate + host blocks. The packet block remains
  challenger evidence; promotion was and stays an owner decision
  through the registry gate (ADR-0033). Nothing in W1 changes the
  ADR-0037 promotion question (GRU+host vs SentinelNet full-coverage
  vs hold), except that packet features are not the missing gain.
- **No post-hoc rescue.** Any feature-group ablation, reweighting or
  architecture change aimed at the packet block is a new predeclared
  hypothesis (ADR-0038), not a re-read of this test split. Plausible
  readings — packet statistics at 30s granularity mostly duplicate
  what flow aggregates + host features already carry, and the added
  24 noisy inputs destabilise 20-epoch training (per-seed spread
  above) — are hypotheses, not findings of this run.

## Caveats

- Onsets 0/5 in both ensembles: no early-warning claim; sustained-risk
  forecasting stands, and W1 moved onsets backwards, not forwards.
- Val ROC stays weak (0.586/0.589), so threshold transfer (ADR-0020)
  is unchanged; the FPR<=5% budget remains policy, not a validated
  operating point.
- Within-entry-only scan/retransmission counters undercount across
  captures by construction (ADR-0038); capture-observed counting
  double-counts internal-internal packets, consistent with
  ADR-0017/0023/0030.
- Cross-dataset transfer (ADR-0029) not re-measured with packet
  features; do not assume it changed.

## Consequences

Evaluation view serves these rows (`packet_feature_retrain` in
`GET /metrics`, ADR-0037-style decision rows). ADR-0038's extraction
and evaluation are complete; the keeper cron
`sentinelgraph-packet-stream` is removed. W1 closes the packet-level
feature gap as evidence, not as a gain: flow + packet features both
exist and are measured, and the measured answer is that the packet
block does not earn a place in the serving contract. W2 world-model
v2 (ADR-0041) was predeclared to train when W1 landed; that remains
its own programme and gate.

## Correction note (2026-12-27, ADR-0085)

The original text above is preserved as historical evidence. Its
statement that no raw PCAP was retained was inaccurate: 267
temporary per-entry captures (`_tmp_*.pcap`, 70.922 GiB) survived
the extract-process-discard pass under
`data/packet_features_full/`. They were discovered by the
Programme 2 forensic audit, not used in Programme 2, inventoried
with SHA-256 hashes
(`reports/cleanup/tmp_pcap_deletion_manifest.json`) and deleted
on 2026-12-27 under ADR-0085. Derived features and all results
in this ADR are unaffected.
