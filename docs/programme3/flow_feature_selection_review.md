# Flow feature selection review (Programme 3, additional investigation B)

Date: 2026-12-27.

## How flow24 was actually chosen (evidence)

- ADR-0003 (recorded retroactively 2026-12-15): domain-driven decision for
  24 traffic-aggregate features (volume, packet size, direction ratios,
  byte/packet rates, SYN/ACK/RST rates, duration; mean/sum/max), explicitly
  excluding label/IP/port to avoid testbed memorisation. Per-flow
  classification on all 80+ features rejected in ADR-0001 (forecasting, not
  detection).
- `config/pipeline.yaml` comment: "Keep the existing 24-dimensional feature
  contract for compatibility." The contract was inherited, then frozen for
  compatibility across champion/challengers.
- No repository evidence of: correlation filtering, feature-importance
  ranking, ablation-based selection, or mutual-information screening for the
  flow24 set. Searched ADRs, postmortem decision history, and pipeline code.
  If such analysis happened pre-repository, it is undocumented and cannot be
  claimed.

## Classification

Domain-driven engineering + identifier-leakage avoidance + contract
compatibility. **Not** explicit feature selection. The 61 unmapped fields and
7 mapped-but-dropped fields were excluded by implementation scope, not by
measured lack of value. ADR-0003's port exclusion had a stated rationale
(memorisation); extending it to port *composition* statistics was never
separately justified, and host24 later reintroduced port entropy/rare-port
features from the packet side without revisiting the flow side.

## Weak-evidence / convenience exclusions (CONFIRMED as undocumented)

FIN count, flow IAT mean/std, packet-length mean/std: mapped and cleaned,
then dropped at aggregation with no recorded reason. Protocol: same.
All IAT direction fields, PSH/URG/ECE/CWE, header lengths, direction rates,
init window, Active/Idle: never mapped, no recorded reason.

## What this does and does not imply

It does **not** imply the original selection was defective: a compact,
leakage-safe contract was a defensible starting point, and larger feature
sets have repeatedly hurt in this programme (packet24). It does imply the
packet-complementarity conclusion was conditional on a narrow flow
representation. The controlled F-expanded experiment is the correct way to
test whether that conditioning mattered. No rationale is invented here where
the repository is silent.
