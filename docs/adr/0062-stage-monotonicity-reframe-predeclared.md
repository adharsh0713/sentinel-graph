# ADR-0062: Stage monotonicity reframe, predeclared

Date: 2026-12-23
Status: Predeclared before results. Model work remains stopped.

## Why

MITRE stage labels in CSE-CIC-IDS2018 are family-specific, so per-window
stage accuracy on unseen families is zero by construction and measures
family memorisation, not progression. The deliverable reframe scores the
predicted progression itself: does the ordinal stage implied by the forecast
move monotonically as the horizon extends, or does it jump backwards?

## Method (fixed before running)

- No new model training. Score the serving champion
  (sentinelnet-ens5-v1, aggregate-only degraded mode, labelled as such)
  on the three corrected-grid test days (28 Feb, 1 Mar, 2 Mar).
- Each window gives risk at horizons 30/60/120/300 s. Map risk to an
  ordinal stage proxy with fixed thresholds declared here:
  stage 0 risk < 0.20 (no stage evidence), 1 Reconnaissance 0.20-0.40,
  2 Initial Access 0.40-0.60, 3 Lateral Movement / C2 0.60-0.80,
  4 Impact / Exfiltration >= 0.80. This is a progression proxy, not a
  MITRE assignment; API MITRE output stays candidate + abstention.
- A monotonicity violation is any adjacent horizon pair where stage
  decreases. Report per day and pooled: windows, windows with at least
  one violation, violation pairs / total pairs, mean stage drop, and the
  same for raw risk decreases (any decrease, and decrease > 0.05).
- Stratify by true future label (attack vs benign at 30 s) so sustained
  attack windows are visible separately from benign noise.
- No pass/fail bar is claimed against stage ground truth, because none
  exists. The number is reported as a consistency diagnostic of the
  forecast progression, with the abstention caveat on stage 0.

## Claims discipline

Stage proxy thresholds are declared here, not fitted. A low violation
rate does not show correct MITRE stages, early warning, or generalisation.
Onsets remain chance-level per ADR-0055.
