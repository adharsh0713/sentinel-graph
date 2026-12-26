# ADR-0082: Stages 4+5 results — residual dynamics pass dev gate, risk ties strongest baseline, packet bound tightened

Date: 2026-12-26. Status: Accepted (results of ADR-0081 protocol;
champion `sentinelnet-ens5-v1` untouched, no promotion, no live
change, exposed test never loaded). Full record:
`docs/research/residual_transition_stage45_report.md`,
`reports/residual_stage45.json`.

## Results (dev exploratory, validation 22/23 Feb)

- **Dynamics gate PASS on dev.** Primary V3 hurdle residual
  transition compact-23 MAE 0.3671 vs ridge-direct 0.4046 =
  **+9.3%** (gate ≥5%; per-day +9.4%/+9.2%). All variants pass:
  V2 rollout-loss +10.0% (0.3642), V1 1-step +9.4%, V4 probabilistic
  +6.2%. First programme dynamics model to beat ridge AR
  out-of-sample within dev (probGRU −7.3% same surface).
  Comparator reproduction verified (ridge 0.4046, persistence
  0.4498, LR490 0.1871 vs probGRU report 0.405/0.450/0.187).
- **Hurdle not supported**: V3 quiet MAE no better than V2; quiet
  tax vs persistence (+13%) is inherited from the anchor, not added
  by the residual. Rollout loss small gain (V2 step-10 stability).
  V4 spread grows with horizon (ratio 1.95 vs probGRU 0.97);
  coverage under at step1, over by step4 — diagnostic only.
- **Risk gate split, honest reading = tie.** Standalone
  generated-state readout PR-AUC 0.1801: FAIL vs primary comparator
  elastic-A (+0.016 < +0.02), −0.007 vs LR490. Hybrid
  baseline-plus-world-model 0.1873: PASS vs elastic-A (+0.023) but
  **+0.0002 vs LR490** — trajectory features add ~nothing
  conditional on 490 features on validation. Elastic-A (C=0.01 by
  train LODO) was weaker than LR490 on this surface (0.164 vs
  0.187), opposite to covered surface; the hybrid pass is against
  the weaker comparator and is not validated incremental value.
  Standalone beats probGRU readout (0.160) — dynamics improvement
  transfers partially to risk, not enough to exceed matched LR.
- **Packet gate FAIL as expected.** Residual diagnostic (covered
  surface): packet24 −1.5%, C-pooled −2.2%, both −4.4% transition
  MAE, every step/day. With Stage 2 risk evidence, packet delta
  bound is ≤0 conditional on flow+host in both dynamics and risk.
  ADR-0080 no-packet-stream stands, not reopened.
- Onset PR-AUC ≈ prevalence all arms. No early-warning, MITRE, or
  calibration claim.

## Consequences

- Residual transition model = candidate/research only. A sealed
  test would need a successor ADR freezing the variant form before
  sealed access (V2-over-V3 is post-hoc dev observation) plus a
  designated sealed partition; dev gate pass promotes nothing.
- Generated-state/hybrid risk does not earn serving complexity over
  LR490 on current evidence. Dynamics value ≠ risk value.
- Baseline hygiene updated: regularised matched LR must still be
  reported (ADR-0080), but LODO-chosen regularisation strength did
  not transfer across the regime boundary here — report both LR490
  and elastic, gate against the stronger on the surface in question
  or state the comparator caveat as done here.
