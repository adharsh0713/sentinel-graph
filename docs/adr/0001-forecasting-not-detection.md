# ADR-0001: Forecast future attack risk, do not just detect current attacks

Date: 2026-11-13 (recorded retroactively 2026-12-15)
Status: Accepted

## Context
Traditional IDS answers "is current traffic malicious?" SentinelGraph asks
"given recent network state history, what is likely next?" Next-state
classification is trivialised by attack persistence: copying the last window
scores F1 0.9968 on sustained attacks. High headline scores therefore do not
prove foresight.

## Decision
The system forecasts attack risk and intensity at 30/60/120/300s horizons.
Every evaluation must include the persistence baseline, report FPR alongside
F1, and separately examine attack onset (benign -> attack) on the eligible
risk set where the last observed state is benign. Accuracy is never the
headline metric.

## Alternatives considered
- Standard IDS classification of the current window: rejected, it is a
  solved framing and hides the persistence trap.
- Claiming early warning from next-state recall: rejected as dishonest;
  onset evidence is scarce (205 transitions in 8 days, 3 in the old test
  split) and must be reported as such.

## Consequences
Numbers look lower than typical IDS papers and need explaining. In return,
every claim survives technical questioning. Lead-time and calibration
evaluation are still owed (see plan Month 6/7).
