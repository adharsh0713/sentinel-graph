# ADR-0021: Multi-seed LSTM-30 vs GRU-10 — ranking vs stability split

Date: 2026-12-16
Status: Accepted (findings; promotion decision still owner's)

Method: `scripts/benchmark_multiseed.py`, report
`reports/multiseed_benchmark.json`. LSTM-30, GRU-10 and LSTM-10 (reference),
5 seeds each (42, 1, 7, 123, 2024), identical corrected-ordering data,
5/2/3 splits, hyperparams and per-horizon validation FPR≤5% threshold rule
as the challenger benchmark; only the seed varies. Seed 42 reproduces the
single-seed results exactly (LSTM-30 mean test F1 0.652, GRU-10 0.670,
LSTM-10 0.253). Nothing tuned on test; no promotion in this run.

## Results (mean ± sample sd across 5 seeds, mean over horizons)

| Model | Test F1 | Test FPR | Test ROC-AUC | Test PR-AUC | Val ROC-AUC |
|---|---|---|---|---|---|
| LSTM-30 | 0.604 ± 0.082 | 0.010 ± 0.004 | **0.835 ± 0.022** | **0.815 ± 0.019** | **0.521 ± 0.052** |
| GRU-10 | **0.668 ± 0.004** | 0.010 ± 0.003 | 0.793 ± 0.009 | 0.788 ± 0.009 | 0.457 ± 0.016 |
| LSTM-10 | 0.573 ± 0.183 | 0.010 ± 0.004 | 0.828 ± 0.025 | 0.808 ± 0.031 | 0.499 ± 0.041 |

Per-seed mean test F1: LSTM-30 0.652/0.660/0.472/0.663/0.574;
GRU-10 0.670/0.663/0.667/0.666/0.674; LSTM-10 0.253/0.666/0.683/0.674/0.591.
Per-day h1 F1: LSTM-30 and GRU-10 score 0.000 on both quiet test days
(28 Feb, 1 Mar) at every seed; botnet day 0.899 ± 0.105 (LSTM-30) vs
0.961 ± 0.005 (GRU-10). LSTM-10 quiet-day F1 is small but non-zero at some
seeds (28 Feb 0.030 ± 0.034, 1 Mar 0.013 ± 0.015). Onsets caught:
**0/5 in all 15 runs**. Alert episodes at h1: GRU-10 5.4 ± 1.8
(2.2 ± 0.8 false), LSTM-30 6.6 ± 9.2 (0.6 ± 0.9 false),
LSTM-10 17.4 ± 9.2 (4.0 ± 1.9 false).

## Statistical read (paired per seed, n=5 — indicative, not proof)

- **LSTM-30's ranking advantage over GRU-10 is real, not seed noise.**
  Paired differences positive on all 5 seeds: test ROC-AUC +0.042 ± 0.019,
  test PR-AUC +0.027 ± 0.018, val ROC-AUC +0.064 ± 0.043. But it does not
  convert to F1 under the shipped threshold rule: LSTM-30 F1 is below
  GRU-10 on all 5 seeds (−0.064 ± 0.084), because its validation
  thresholds swing widely by seed (h1 threshold range 0.27–0.76, sd ~0.20
  vs GRU ~0.09) and two seeds (7, 2024) lose recall/episode discipline.
- **GRU-10's stability is real.** F1 sd 0.004 across seeds — an order of
  magnitude tighter than either LSTM — with the same ~1% test FPR. Its
  weakness is ranking, not variance: val ROC-AUC 0.457 ± 0.016 is below
  chance at every seed, and its aggregate is the botnet day alone.
- **LSTM-30 vs LSTM-10 ranking is not established on test** (paired ROC
  +0.007 ± 0.036, 3/5 seeds; PR +0.007 ± 0.038). LSTM-30's edge is on
  validation ranking (+0.022 ± 0.016, 5/5) and it costs a 15-minute
  history contract.
- **The shipped LSTM-10 seed-42 checkpoint is the worst seed by a wide
  margin** (F1 0.253 vs 0.591–0.683 for the other four). Its collapse was
  substantially a seed lottery interacting with the threshold rule, not
  purely an architecture verdict. Picking a better LSTM-10 seed from these
  test numbers would be tuning on test; we do not.

## Recommendation

- If the owner wants an operational swap now, **GRU-10 is the defensible
  promotion**: best and by far most stable F1 under the existing
  alert-budget threshold rule, same FPR, no history-contract change —
  labelled botnet-driven, quiet-day F1 zero, val ranking below chance.
  It is a stability choice, not a best-ranking claim.
- LSTM-30 is the better ranker and the more promising research direction
  (especially if threshold selection improves, e.g. pooled-regime
  leave-one-day-out, or seed-ensembling to tame threshold variance), but
  promoting it today trades a stable operating point for a volatile one.
- Neither model changes the quiet-attack or onset story: 0/5 onsets
  everywhere, quiet days at/near zero. Host/packet features (R3) remain
  the frontier. Shipped model/thresholds unchanged until owner decides.
