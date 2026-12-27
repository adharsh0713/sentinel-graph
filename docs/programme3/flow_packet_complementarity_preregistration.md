# Flow-expansion and packet-complementarity preregistration

Date frozen: 2026-12-27, before any experiment in this investigation.
Branch `research/programme3-phase1`. Exploratory only: no untouched
confirmation surface exists (Programme 3 Phase 1 finding), so no result here
may be reported as confirmatory, whatever it shows.

## Question

Was the packet24 negative result conditional on an under-complete flow
representation? Specifically the central comparison
ΔPR-AUC = PR-AUC(F-expanded + H + P) − PR-AUC(F-expanded + H).

## Representations (frozen)

- **F24**: existing 24 aggregate channels, unchanged.
- **F-expanded**: F24 plus 51 channels derived only from eligible omitted
  flow fields, aggregated per 30s state exactly like flow24 (per-flow
  derived value, then mean/max over flows in bin; composition features per
  bin). Eligible = not identifier, not label, not near-duplicate of an
  existing channel. Frozen additions:
  - Flag rates (per-flow count/total packets, mean/max): fin, psh, urg, ece.
  - Timing (log1p, mean/max): flow IAT mean/std/max, fwd IAT mean, bwd IAT mean.
  - Direction shape (mean/max): fwd pkt-len mean, bwd pkt-len mean,
    pkt-len std, fwd header-len/bytes, bwd header-len/bytes,
    log1p down/up ratio, log1p init fwd win, log1p init bwd win,
    log1p active mean, log1p idle mean, log1p fwd pkts/s, log1p bwd pkts/s,
    subflow fwd packet share.
  - Composition (per bin): dst-port entropy, log distinct dst ports,
    rare-port flow fraction (RARE_PORTS from host features), tcp/udp/icmp
    flow fractions, log flow count.
  Excluded a priori: bulk-transfer fields (sparse CICFlowMeter artefacts),
  subflow totals and pkt-size averages (duplicates), CWE (near-constant),
  segment-size fields (duplicate of direction pkt-len), IAT min/tot fields
  (duplicate/degenerate), Active/Idle std/max/min (keep mean only, budget).
- **P**: existing frozen packet24 artifacts, unmodified. Days without packet
  coverage (Tue-20, Wed-21 train) get train-mean imputation + coverage mask,
  exactly as prior packet arms.
- **H**: existing host24 + coverage mask, same imputation convention.

No feature selection beyond this frozen eligibility list. Any stability
analysis is diagnostic, training folds only, and does not change the arms.

## Arms

1. F24 + H (reference)
2. F-expanded + H
3. F24 + H + P
4. F-expanded + H + P (central comparison vs arm 2)
5. F-expanded + P (no host; tests host dependence)

## Protocol (frozen)

- Data: CSE-CIC-IDS2018 development days only. Train 14/15/16/20/21 Feb,
  validation 22/23 Feb. Exposed test days are not loaded.
- Input: 10 consecutive 30s states flattened, as LR490. Target: sustained
  attack presence at horizons 30/60/120/300s; primary metric mean PR-AUC
  over horizons, per-horizon reported.
- Models, identical across arms: (a) matched LR, L2 C=1.0,
  class_weight=balanced, lbfgs, max_iter=1000, train-only standardisation;
  (b) elastic-net logistic via SGD log-loss, l1_ratio=0.5, alpha grid
  {1e-5, 1e-4, 1e-3} selected by leave-one-train-day-out CV inside training
  data only, same grid/budget every arm. Persistence baseline reported.
- Secondary surface: leave-one-day-out over the 7 development days
  (train on 6, evaluate held day) for day-level deltas and a day-clustered
  bootstrap CI of ΔPR-AUC. LODO mixes train/val regimes; labelled
  exploratory sensitivity, not confirmation.
- False alarms per benign hour at fixed 0.5 threshold on validation,
  per-day and per-family (validation families: web) breakdowns.
- Gate (exploratory): ΔPR-AUC ≥ +0.02 with day-clustered CI excluding zero
  and no unacceptable false-alarm increase. With 2 validation days / 7 LODO
  days, CI width will likely make any pass inconclusive; report as such.
- Stop rules: one run of the frozen arms; no feature-set iteration after
  seeing results; if neither expansion nor packet succeeds, close the
  tested direction. No serving contract, champion, registry, or freeze
  change. No PCAP reprocessing; existing artifacts only, expanded flow
  states computed from existing raw flow CSVs.
