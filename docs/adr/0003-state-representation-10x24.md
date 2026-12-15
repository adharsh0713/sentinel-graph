# ADR-0003: 30-second states, 10x24 aggregate features, no IP/port/label

Date: 2026-11-13 (recorded retroactively 2026-12-15)
Status: Accepted

## Context
Raw CIC-IDS2018 flows have 80+ CICFlowMeter features including identifiers.
The forecasting question is about evolving network behaviour, and identifier
features (IP, port) invite memorising the testbed instead of learning
dynamics. Labels in features would be leakage.

## Decision
Flows are aggregated into non-overlapping 30-second network states with 24
traffic-aggregate features (packet/byte volume, packet size, direction
ratios, byte/packet rates, SYN/ACK/RST rates, flow duration; mean/sum/max as
configured). Model input is 10 consecutive states (5 minutes) = 240 numbers.
No label, IP, or port enters the feature vector; the binary label
(BENIGN=0, any attack=1) and attack-flow fraction live only as future
targets. Empty 30s bins between a day's first and last flow are explicit
zero-traffic states — an assumption, stated wherever results are reported,
since the CSVs do not prove capture was alive in those bins.

## Alternatives considered
- Per-flow classification on all 80+ features: rejected (ADR-0001).
- Host/service graph as the primary representation: tested separately
  (port-node ST-GNN, ROC-AUC 0.6096 vs LSTM 0.9540); not the live model.
  A genuine host graph needs identity-preserving telemetry (ADR-0009).

## Consequences
The live model has no topology despite the SentinelGraph name; say so
plainly. Attack type is not predicted, only presence/intensity. Seven attack
families collapse to one binary target.
