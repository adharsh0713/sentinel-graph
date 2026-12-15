# ADR-0015: GRU challenger and sequence-length ablation

Date: 2026-12-15
Status: Accepted (findings; reports/challenger_benchmark.json)

Mean test F1 across horizons, locked protocol (5/2/3, FPR-capped thresholds):

| Model | 5 steps | 10 steps | 20 steps | 30 steps |
|---|---|---|---|---|
| LSTM | 0.672 | **0.708** | 0.674 | 0.645 |
| GRU | 0.658 | 0.665 | 0.660 | 0.653 |

- Champion configuration (LSTM, 10 steps = 5 min history) is the best of
  the eight; the retrain reproduced champion metrics exactly.
- GRU trails LSTM at every length; no promotion case.
- Longer history hurts: 10–15 min windows dilute the recent-state signal
  under aggregate features. Shorter (2.5 min) also loses.
- Decision: keep sequence length 10 and LSTM champion. Own-formulation
  ideas (attention pooling, delta features, onset-weighted loss) are the
  next challengers, per the best-model programme (issue #6).
