# ADR-0022: Challenger batch 2 — ensembles, classical, TCN

Date: 2026-12-16
Status: Accepted (findings; no champion swap/promotion, owner decision pending)

Method: `scripts/benchmark_batch2.py`, report
`reports/challenger_batch2.json`. Corrected ordering, 5/2/3 splits,
horizons 30/60/120/300s, per-horizon validation FPR≤5% thresholds for
every model. Ensembles are mean probability over seeds 42/1/7/123/2024;
combined ensemble aligned on common window-end timestamps. Classical
models use flattened 10×24 + per-feature delta/mean/max/slope (336
features), separate model per horizon, XGBoost `scale_pos_weight=neg/pos`,
RandomForest/logistic `class_weight=balanced`, 3 seeds. TCN is dilated
causal conv (k3, dilations 1/2/4/8, 64 channels), same heads/loss as the
RNNs, lengths 10/30, 5 seeds. Nothing tuned on test.

## Decision matrix (mean over horizons)

| Model | F1 | sd | ROC | PR | Quiet h1 | Onsets | ECE | History |
|---|---|---|---|---|---|---|---|---|
| GRU-10 (ADR-0021) | 0.668 | 0.004 | 0.793 | 0.788 | 0.000 | 0/5 | — | 10 |
| LSTM-30 (ADR-0021) | 0.604 | 0.082 | 0.835 | 0.815 | 0.000 | 0/5 | — | 30 |
| LSTM-10 (ADR-0021) | 0.573 | 0.183 | 0.828 | 0.808 | 0.021 | 0/5 | — | 10 |
| Ensemble LSTM-30 ×5 | 0.661 | — | **0.838** | **0.821** | 0.000 | 0/5 | 0.091 | 30 |
| Ensemble GRU-10 ×5 | **0.669** | — | 0.796 | 0.790 | 0.000 | 0/5 | **0.037** | 10 |
| Ensemble LSTM30+GRU10 ×10 | 0.667 | — | 0.817 | 0.802 | 0.000 | 0/5 | 0.062 | 30 |
| XGBoost | 0.227 | 0.009 | 0.803 | 0.755 | 0.001 | 0/5 | 0.347 | 10 |
| RandomForest | 0.375 | 0.038 | **0.841** | 0.817 | 0.002 | 0/5 | 0.250 | 10 |
| LogisticRegression | 0.012 | 0.000 | 0.684 | 0.593 | 0.000 | 0/5 | 0.200 | 10 |
| TCN-10 | 0.660 | 0.025 | 0.789 | 0.783 | **0.075** | 0/5 | 0.091 | 10 |
| TCN-30 | 0.529 | 0.267 | 0.773 | 0.770 | 0.001 | 0/5 | 0.110 | 30 |

Quiet h1 = mean F1 on 28 Feb + 1 Mar at 30s horizon. Ensemble sd is not
applicable (single ensemble); member-seed sd is in ADR-0021.

## Findings

- **Ensembling fixes LSTM-30's F1 instability**: 0.604 ± 0.082 single-seed
  becomes 0.661 as a 5-seed ensemble, with the best neural ranking
  (ROC 0.838, PR 0.821), val ROC 0.551, and only 1 alert episode (0 false)
  at h1. Cost: 15-minute history, 5× inference (~0.9 ms/window total),
  ECE 0.091 worse than GRU ensemble.
- **GRU-10 ensemble is the best operating point**: F1 0.669, ECE 0.037
  (best calibration in the table), 10-step history, 5 episodes (2 false).
  Combined ensemble (0.667) does not beat either parent enough to justify
  10 members and the 30-step contract.
- **Classical ranking is competitive, operating point is not.**
  RandomForest has the best test ROC in the table (0.841) and val ROC
  0.563, but F1 0.375 under the alert-budget rule and ECE 0.250 —
  scores are poorly calibrated for threshold transfer. XGBoost similar
  shape (ROC 0.803, F1 0.227, ECE 0.347). Logistic collapses (0.012).
  Temporal modelling is earning its keep at the operating point, not
  necessarily at ranking.
- **TCN-10 is the only model with non-trivial quiet-day F1** (0.075 mean;
  0.098 on 28 Feb, 0.052 on 1 Mar) at F1 0.660 ± 0.025 — but it pays with
  41 alert episodes at h1 vs 5 for the GRU ensemble. TCN-30 has a seed
  collapse (0.055) and is not stable.
- **Onsets 0/5 for every model in the batch.** Quiet-attack and onset
  failure is a representation ceiling, not an architecture choice.

## Recommendation

Evidence table is now sufficient to choose an operating champion among
GRU-10 ensemble (stability + calibration + short history), LSTM-30
ensemble (ranking, longer history), and TCN-10 (quiet-day signal, episode
cost) — owner decides; no swap made here. What remains before a
*best-model* claim: own-formulation challenger, quiet-attack host/packet
features, full-coverage GNN, and cross-dataset validation (R5). None of
the models in this table sees onsets, so early-warning language remains
unsupported regardless of champion choice.
