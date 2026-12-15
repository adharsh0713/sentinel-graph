# ADR-0004: Multi-horizon LSTM, separate heads, validation FPR-capped thresholds

Date: 2026-11-13 (recorded retroactively 2026-12-15)
Status: Accepted

## Context
Risk at +30s and +300s are different questions; a single score decay-scaled
per horizon would be theatre. Fixed 0.50 thresholds collapse under class
imbalance and distribution shift (several baselines score F1 ~0 at 0.50
despite usable ranking).

## Decision
One 2-layer LSTM encoder (hidden 64) over the 10x24 sequence with eight
separate heads: risk and intensity for each of 30/60/120/300s. Training uses
train-only normalisation, class-weighted BCE + intensity L1, validation-loss
checkpoint selection. Per-horizon alert thresholds are chosen on validation
only, maximising recall subject to FPR <= 5%; the realised test FPR is
reported, never guaranteed. Explanations are gradient-times-input
attribution — explicitly not SHAP. MITRE ATT&CK is returned as Unassigned;
flow labels do not establish tactic ground truth.

## Alternatives considered
- Classical models only: kept as baselines (logistic regression is the best
  trained baseline, F1 0.4838 in the submitted report); LSTM ranking
  (ROC-AUC ~0.94) justifies the temporal model.
- Decay-scaled single-horizon outputs and heuristic MITRE labels: both were
  present in earlier iterations and were removed as indefensible.

## Consequences
Canonical 8-day results: F1 0.6024/0.7130/0.5863/0.5225 by horizon, test FPR
~2.2-2.8%, intensity MAE ~0.12. The 0.8557 F1 figure in the final research
report is a different experiment and must not be quoted as the model result.
Calibration (Brier/ECE) is still owed before probabilities are called
probabilities in an operational sense.
