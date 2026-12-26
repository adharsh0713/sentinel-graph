# Packet-aware architecture — Stage 3 selection (Research Programme 2)

Date: 2026-12-26. Decision record: ADR-0080. Evidence:
`docs/research/packet_research_forensic_audit.md` (Stages 0+1),
`docs/research/packet_stage2_ablation_report.md` (Stage 2, protocol
ADR-0079). Champion `sentinelnet-ens5-v1` unchanged; this document
selects architecture for any future challenger and for the serving
contract. It authorises no build, no promotion, and no live change.

## Decision in one line

**No packet stream.** The serving/challenger architecture remains
flow aggregate 24 + host 24 + coverage mask per 30 s state (49
channels). Packet-derived input is not retained in any form, because
no packet representation tested earned its complexity with validated
incremental value conditional on flow+host.

## Why (evidence summary, dev exploratory)

- Pooled 30 s packet24 (ADR-0038 block) as extra channels hurts in
  LR/RF/XGB/GRU, both validation days, covered-train and full-train
  surfaces (B−A −0.010…−0.030 PR-AUC), hurts without host (F<G), and
  still hurts under matched elastic regularisation (elastic-B 0.226
  vs elastic-A 0.234). TTL group actively harmful; retrans value is
  volume proxy (H2); frag/scan/proto-mix ~neutral (H4).
- Packet-only signal exists (E LR 0.173 vs prevalence 0.150) but with
  unusable operating characteristics and no incremental value.
- C-style 5 s subwindow summaries (direction, flag transitions, IAT,
  burst) from ~1% sampled-host coverage reach 0.229 alone (vs E
  0.159) — a genuine feasibility lead for representation (H1) — but
  coverage failed the predeclared validity bound by ~10×, hosts are
  biased, per-day results are unstable (0.141/0.297), subwindow
  ordering carries ~no value (shuffle −0.003, reverse −0.000), and
  A+C concat fusion is below A in LR and GRU. A lead is not a stream.
- D packet-event sequence (0.188, 3 seeds) is below C at far higher
  compute. Multi-rate/event architectures are not earned.

Distinguishing status: packet features exist, were extracted
(full-coverage pooled block; bounded C/D sample), and were consumed in
ablations. None demonstrated incremental value; none is validated.
Retaining any of them in the architecture would be complexity without
evidence.

## Selected architecture (unchanged contract)

- Input: 10 × 49 (aggregate24 + host24 + mask), 30 s states, horizons
  30/60/120/300 s, sustained-risk scores. This is the champion
  contract; challengers must beat matched baselines on this contract
  (490-feature LR / GRU-A class) before any representation change is
  considered.
- No packet extraction in live ingestion, no packet channels in the
  feature contract, no packet-dependent degraded mode. Live parity
  obligations stay exactly as ADR-0032 defined them.
- Regularisation note for future challengers (not a serving change):
  elastic-net LR on the 49-channel contract (C chosen by train
  leave-one-day-out) reached val 0.234 vs plain LR 0.215 in a post-hoc
  control. Any future LR-baseline comparison should use the
  regularised matched baseline, or state why not. This is a baseline
  hygiene finding, not a promotion candidate (2 val days, post-hoc).

## If packet work is ever reopened (design constraints, predeclared here)

Reopening requires a new ADR frozen before extraction/training, a
sealed or newly designated surface (exposed test can never serve),
and all of: (1) coverage meeting the Stage 2 validity bound (≥10% of
capture packets, ≥80% of states ≥500 sampled packets, every day) or a
justified replacement bound; (2) representation = pooled 5 s
subwindow summaries with direction split (C form), not pooled 30 s
moments and not event sequences, unless ordering evidence changes;
(3) fusion = concat first, gated only if concat shows per-day
consistent incremental value — gate input must include coverage mask
and a packet-quality/coverage-fraction channel, never learned
unconditionally; (4) matched controls in the same run: no-packet arm
with identical regularisation/capacity, per-day paired deltas,
multi-seed neural arms; (5) success = per-day-consistent incremental
PR-AUC over the matched control on the sealed surface, with FPR/false
alarms per benign-hour not worse at the declared operating point.
Anything less repeats Programme 2.

## Coverage, degraded mode, missingness (for the record)

- Current contract degraded mode is unchanged: host block absent →
  train-mean imputation + mask 0 + `model.degraded=true` labelled in
  API/console (ADR-0031). No packet analogue is added.
- Lessons recorded for any future packet block: missingness must never
  be encoded as silent zero (the ADR-0038 block's defect); per-state
  coverage fraction must travel with the features; days without PCAP
  (20/21 Feb pattern) must be excluded or explicitly masked, never
  constant-imputed into training as if observed; direction
  (internal/external) split is mandatory for TTL/window/payload
  validity; retransmission estimators must be ACK-aware with expiry
  and dedup, or dropped.

## Latency / memory / cost (measured Stage 2 quantities)

- Bounded C/D extraction: 20 entries, ~1.46 GiB compressed downloaded,
  extract-process-discard, per-entry aggregates only; full-coverage
  packet extraction historically cost a second ~353 GiB pass over
  days of hourly chunks. That cost bought a negative result; it is
  not repeated without the reopening gate above.
- C aggregates: (states × 6 × 24) floats/day (~0.5 MB/day); D event
  tensor (states × 64 × 14) with GRU compute dominating training
  (first D configuration exceeded the effort cap on this VM and was
  reduced). Serving latency of the selected architecture is
  unchanged (~200–330 ms/forecast class, ADR-0031/deploy notes); a
  packet stream would add capture, parsing, and state-assembly
  latency before inference for no measured gain.
- Storage: the 267 orphaned `_tmp_*.pcap` files (70.9 GiB) in
  `data/packet_features_full/` contradict the extract-process-discard
  record. They were not used in Programme 2 and are not deleted here;
  owner decision (delete vs formally retain as a biased-sample corpus)
  remains pending, and `docs/packet-pipeline.md` should be corrected
  when that decision is made.

## Complexity retained

None from the packet programme. Retained from Stage 2 as reusable
assets: the ablation harness (`scripts/packet_stage2_ablations.py`,
checkpoint/resumable), the bounded extraction harness with manifest
(`scripts/packet_stage2_cd_feasibility.py`), and the matched-control
discipline (regularisation-matched baselines, per-day paired deltas,
predeclared transition groups/weights). Negative results are preserved
in reports with the same prominence as the C feasibility lead.
