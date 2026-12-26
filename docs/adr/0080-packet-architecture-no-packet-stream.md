# ADR-0080: Packet architecture selection — no packet stream

Date: 2026-12-26. Status: Accepted (Stage 3 decision for Research
Programme 2; champion `sentinelnet-ens5-v1` untouched, no promotion,
no live change authorised).

## Context

Programme 2 audited the ADR-0042 packet negative (Stages 0+1:
pooled 30 s header moments, 2/5 train days constant-imputed incl.
DDoS, saturated/redundant groups, retrans estimator invalid as pure
retransmission) and ran predeclared controlled ablations (Stage 2,
ADR-0079): arms A flow+host / B +packet24 / E packet-only / F
flow+packet / G flow-only across LR/RF/XGB/GRU-ens5 on dev
(covered train 14/15/16 Feb, validation 22/23 Feb, exposed test never
loaded), volume-residualised retrans probe (H2), regularised/subset
probe (H3), group permutation + leave-one-group-out, predeclared
transition-group scoring, bounded C (5 s subwindow) / D (packet-event)
re-extraction feasibility with shuffle/reverse diagnostic, and
post-hoc matched controls. Full record:
`docs/research/packet_stage2_ablation_report.md`,
`docs/research/packet_aware_architecture.md`.

## Decision

**No packet stream in the architecture.** The contract remains
aggregate24 + host24 + coverage mask per 30 s state. No packet
channels, no live packet extraction, no packet degraded mode, no
multi-rate or event-sequence encoder. Complexity is retained only
where it earns its place; packet input did not:

- B−A PR-AUC −0.010 (LR), −0.021 (RF), −0.014 (XGB), −0.030 (GRU),
  both validation days; F<G (packet hurts without host too);
  elastic-B 0.226 < elastic-A 0.234 under matched regularisation.
- H2 supported (retrans = volume proxy), H4 supported for TTL
  (harmful) / frag (neutral), H3 mechanism-only (variance explains
  the plain-LR gap, reveals no hidden signal).
- C feasibility lead (0.229 from ~1% sampled-host coverage vs E
  0.159) does not earn a stream: validity bound failed ~10×, biased
  hosts, per-day unstable, ordering ~valueless (shuffle/reverse),
  A+C concat below A. D (0.188) below C at higher compute.

This records "no packet stream" honestly rather than keeping a
gated/concat fusion in the design on speculation. Gated/concat and
multi-rate options were considered and rejected on evidence, in that
order: concat was tested (A+C, B) and failed; gating an input with
no demonstrated incremental value only adds parameters; multi-rate
ordering showed no measured value.

## Consequences

- Champion, registry, CLI defaults, live ingestion contract, and
  degraded-mode semantics are unchanged.
- Future challenger baselines should include the regularised matched
  LR (post-hoc val 0.234) or justify its absence; this is baseline
  hygiene, not a candidate.
- Reopening packet work requires a new predeclared ADR, a sealed/new
  surface, coverage meeting the Stage 2 validity bound, C-form
  representation with direction split, concat-before-gated fusion,
  matched-regularisation controls, and per-day-consistent sealed
  incremental gain — criteria frozen in
  `docs/research/packet_aware_architecture.md`.
- Owner decisions pending, not taken here: delete vs formally retain
  the 267 orphaned `_tmp_*.pcap` (70.9 GiB, biased subset, unused in
  Programme 2) and correct `docs/packet-pipeline.md` accordingly;
  whether any future C-coverage programme is worth its extraction
  cost.
- No early-warning, MITRE, calibration, or generalisation claim is
  made or implied by this decision. Negative results preserved.
