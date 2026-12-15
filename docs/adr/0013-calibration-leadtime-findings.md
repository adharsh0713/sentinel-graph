# ADR-0013: Calibration and lead-time findings (R1)

Date: 2026-12-15
Status: Accepted (findings; method in scripts/evaluate_calibration_leadtime.py)

## Findings (champion LSTM, 5/2/3)
- Raw probabilities are reasonably calibrated on test: ECE 0.033–0.069 by
  horizon, Brier 0.123–0.127, mean predicted risk ≈ prevalence (0.28–0.33
  vs 0.291). Validation ECE is worse (0.086–0.147) because prevalence
  differs (0.113) — calibration is regime-dependent, as the holdout showed.
- Temperature scaling fitted on validation (T 0.43–0.63) makes test
  calibration worse (ECE 0.083–0.088). Do not ship it; recalibration needs
  data from the deployment regime, not a different attack mix.
- Lead time: 0 of 5 test onsets had an alert at or before onset. Risk sits
  flat at ~0.24 around every onset — the aggregate 10x24 representation
  carries essentially no pre-onset signal at 30s resolution in this data.
  First alerts arrive 1–7 minutes after onset, or never (infiltration).
- 55 alert episodes in test, 20 with no attack within 5 minutes after.

## Decision
- Market and UI language: "forecasting sustained attack risk", not proven
  early warning, until onset evidence exists. Lead-time remains a tracked
  metric in Evaluation.
- Next research bets for onset signal, in order: packet-level features
  (R3/PCAP), host-graph edge formation (GNN), finer-than-30s states around
  transitions. Aggregate flow states alone appear insufficient.
- Calibration: report raw ECE/Brier per regime; no temperature scaling
  until fitted on representative data.

## Consequences
The honest USP today is sustained-risk forecasting with evidence and an
FPR budget. Early warning is the research frontier, labelled as such.
