# ADR-0037: Full-coverage retrain results — host features win, GNN does not

Date: 2026-12-19
Status: Accepted (results recorded; no champion promotion — owner decision)

## Context

ADR-0030 full-coverage streaming finished 2026-12-19: all 3,558
per-host entries across the 8 selected days extracted (coverage
fraction 1.0 every day, `reports/pcap_full_coverage.json`, 475 nodes
= 474 internal hosts + EXTERNAL, ~820M packets). Merge was rewritten
to exact sufficient statistics after the dict-merge OOM-killed at
full coverage; outputs identical in definition. The three host-using
arms were retrained under the locked protocol, unchanged: 5 seeds
(42, 1, 7, 123, 2024), 20 epochs, horizons 30/60/120/300s,
per-horizon thresholds on validation at FPR≤5%, chronological splits
(5/2/3 GRU/SentinelNet, 3/2/3 GNN — Tue-20/Wed-21 have no PCAP).
Only change vs the subset arms: host features/graphs from
full-coverage extraction. No test tuning. Runner:
`scripts/full_coverage_retrain.py`; report:
`reports/full_coverage_retrain.json`.

## Results (5-seed ensembles, test, mean over horizons)

| Model | F1 | ROC | PR | Val ROC | Quiet h1 | ECE | Episodes | Onsets |
|---|---|---|---|---|---|---|---|---|
| GRU+host full-coverage | 0.757 | 0.903 | 0.869 | 0.582 | 0.674 | 0.126 | 39 (14 false) | 1/5 |
| SentinelNet full-coverage | 0.739 | 0.913 | 0.876 | 0.589 | 0.623 | 0.163 | 42 (13 false) | 1/5 |
| Temporal GNN full-coverage | 0.134 | 0.691 | — | 0.580 | 0.257 | 0.094 | 50 (11 false) | 0/5 |
| GRU+host subset (ADR-0027) | 0.687 | 0.816 | — | 0.569 | 0.221 | 0.149 | 40 | 0/5 |
| SentinelNet subset = champion recipe (ADR-0026/0031) | 0.707 | 0.832 | 0.833 | 0.597 | 0.213 | 0.143 | 16 (4 false) | 0/5 |
| Temporal GNN subset (ADR-0025) | 0.161 | 0.709 | — | 0.535 | 0.265 | 0.254 | 38 | 0/5 |

Per-day h1 F1 (28 Feb / 1 Mar infiltration / 2 Mar botnet):
GRU+host full 0.783/0.566/0.848; SentinelNet full 0.763/0.484/0.841;
GNN full 0.302/0.212/0.009.

## Decision

- **Host features at full coverage are the real gain.** Quiet-day h1
  roughly triples (0.21–0.22 → 0.62–0.67) and onsets move off zero
  (1/5) for both sequence arms. The subset host block was starving
  the quiet-infiltration signal, as ADR-0027 suspected.
- **The temporal GNN still does not earn its place.** Full coverage
  did not rescue it (F1 0.134 vs subset 0.161, botnet day ~0.009);
  per-seed F1 is unstable (0.010–0.250). Graph structure over
  30s states is not the bottleneck — or this architecture/training
  recipe cannot use it. No further GNN promotion path without a
  new predeclared design.
- **No champion promotion in this ADR.** Both full-coverage sequence
  ensembles beat the champion on F1/quiet/onsets but at 2.4–2.6× the
  alert episodes (39–42 vs 16) and val ROC stays weak (0.58–0.59),
  so threshold transfer (ADR-0020) is unchanged. Promotion remains
  an owner decision through the registry gate (ADR-0033), including
  serving-contract work: production host features must come from
  full-coverage-equivalent live extraction (ADR-0032 parity), not
  the subset pipeline the champion was trained with.

## Caveats

- Onsets 1/5 is not early warning; sustained-risk forecasting stands.
- Test FPR ~0.048 for both sequence ensembles — the val FPR≤5%
  budget transfers to test here, but episodes/false episodes rose.
- Full-coverage host block for uncovered train days (Tue-20/Wed-21)
  is train-mean imputed + coverage mask, same as subset arms.
- Cross-dataset transfer (ADR-0029) not re-measured at full coverage;
  do not assume it improved.

## Consequences

Evaluation view serves these rows (`full_coverage_retrain` in
`GET /metrics`). ADR-0030 closed as completed. Next owner decisions:
promote GRU+host or SentinelNet full-coverage via gate + shadow, or
hold champion and treat full-coverage as the research ceiling until
live host extraction parity is proven.
