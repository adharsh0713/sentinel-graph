# ADR-0014: R2 family classifier — negative result, MITRE assignment stays off

Date: 2026-12-15
Status: Accepted

## Context
R2 (issue #1) trained an LSTM attack-family classifier on dominant family
in the +30s bin, same 5/2/3 splits, to power MITRE mapping with evidence.

## Findings
- Chronological splits are family-disjoint: train sees brute-force/DoS/DDoS,
  validation sees web, test sees infiltration/botnet. No test family was
  ever trained on.
- Train accuracy 99.1% (brute-force recall 0.99, DoS 0.94, DDoS 0.97), but
  per-family precision/recall on test = 0 for infiltration and botnet;
  unseen attacks are confidently classified benign (infiltration, mean
  confidence 0.996) or DDoS (botnet, 348/665 predicted DDoS).
- At confidence ≥0.95, 152 test assignments would fire, all "DDoS" on
  botnet traffic — technique T1498 would be wrong-family evidence.

## Decision
- MITRE technique assignment remains disabled. The API surfaces the family
  candidate, confidence, candidate mapping with rationale, top evidence
  features, and an explicit abstention reason.
- Mapping table (src/pipeline/mitre.py) is kept and documented; it activates
  only when per-family precision is proven on families the classifier was
  trained on, evaluated on a split that actually contains them.
- Future routes: train family head jointly with more family coverage
  (cross-dataset R5), behaviour-rule evidence independent of family labels,
  or host/packet features (R3) that distinguish infiltration/botnet.

## Consequences
USP 4 is not yet claimable. The console shows candidate + abstention
honestly instead of a fabricated technique.
