# ADR-0023: Quiet-attack host/packet features — quiet moves, onsets don't

Date: 2026-12-16
Status: Accepted (findings; no promotion/swap, owner decision pending)

Method: `scripts/benchmark_quiet_features.py`, report
`reports/quiet_host_packet_features.json`, features in
`src/pipeline/host_packet_features.py` (24 per-state features fixed a
priori: active/distinct/new hosts, new-edge rate, fan-in/out max, max
host share, SYN/RST host ratios with shrinkage, external peers, dst-port
entropy, rare-port fraction/hosts, small-packet fraction, 1s-bin
burstiness CV, SYN-no-ACK fraction, coverage indicators). Full 5/2/3
protocol, GRU-10 and TCN-10, 5 seeds, per-horizon val FPR≤5% thresholds.
PCAP subset covers 8/10 days (~23 of ~440 hosts/day; median observed
packet coverage 0.11–0.69 of flow-CSV volume by day, Fri-16 clipped).
Uncovered train days (Tue-20 RAR, Wed-21) host block is covered-train-mean
imputed with an explicit coverage-mask channel — not observed zeros.
Aggregate arm reproduces ADR-0021/0022 exactly (GRU 0.668±0.004,
TCN 0.660±0.025), so the ablation is paired and valid.

## Results (mean ± sd, 5 seeds)

| Arm | F1 | ROC | PR | Val ROC | Quiet h1 | Onsets | ECE | Episodes |
|---|---|---|---|---|---|---|---|---|
| GRU aggregate | 0.668±0.004 | 0.793 | 0.788 | 0.457 | 0.000 | 0/5 | 0.041 | 5.4 |
| GRU +host | 0.611±0.138 | **0.809** | **0.812** | **0.576** | **0.176** | 0/5 | 0.148 | 38.8 |
| TCN aggregate | 0.660±0.025 | 0.789 | 0.783 | 0.478 | 0.075 | 0/5 | 0.091 | 41.4 |
| TCN +host | 0.368±0.244 | **0.810** | 0.767 | **0.586** | **0.127** | 0/5 | 0.226 | 48.0 |

Per-day h1 GRU+host: 28 Feb 0.197, 1 Mar 0.154, 2 Mar 0.850
(aggregate: 0.000 / 0.000 / 0.961).

## Findings

- **Quiet attacks move for the first time.** Validation ROC goes from
  below chance (0.46–0.48) to 0.58–0.59 for both architectures; test
  ROC/PR rise; GRU quiet-day h1 F1 0.000 → 0.176. Host behaviour carries
  signal aggregate volume drowns (ADR-0020 mechanism confirmed).
- **Operating point gets worse, not better.** Mean F1 falls (seed
  collapse: GRU seed 2024 F1 0.375, TCN two collapsed seeds), alert
  episodes rise ~7× for GRU, ECE worsens 0.041 → 0.148. Ranking improves,
  threshold transfer and stability degrade — same disease, new organ.
  Seed-ensembling the host arm is the obvious next test.
- **Onsets still 0/5 in every seed of every arm.** GRU+host mean risk at
  onset offsets −2..+5: 0.061/0.063/0.058/**0.153**/0.153/0.107/0.084/0.074
  — risk jumps *after* onset, not before. Train-only descriptives explain
  why: only 9 covered train onsets, and pre-onset host features are
  statistically benign-like (new-src rate 0.159 vs benign 0.140; fan-in,
  entropy, share all benign-range; attack-state values differ sharply,
  e.g. max host share 0.78 vs 0.25). At 30s resolution these attacks
  start abruptly with no measurable precursor in subset captures, and
  the loss is dominated by sustained-attack windows. Fixing onsets needs
  finer-than-30s states around transitions, full host coverage (the
  attacking host is usually outside the subset), and/or onset-weighted
  training — not another architecture on the same representation.
- **Coverage bound:** conclusions are subset-bound. Covered-only 3/2/3
  sensitivity (dropping Tue-20/Wed-21 from both arms) floored everything
  (GRU F1 0.000 aggregate / 0.003 host, test ROC 0.39/0.60): those two
  train days carry threshold transfer. Full-coverage host features need
  the extract-process-discard streaming run (~27h, ADR-0019) or at least
  Wed-21 subset extraction (~2.2 GiB) + a RAR path for Tue-20.

## Decision / recommendation

Host/packet features are a real representation improvement for quiet
attacks and should enter the own-formulation design; they are not a
champion swap today (stability/ECE/episodes). Next: seed-ensemble
GRU+host, then own formulation (delta + attention + onset weighting)
on aggregate+host features. Early-warning language remains unsupported.
