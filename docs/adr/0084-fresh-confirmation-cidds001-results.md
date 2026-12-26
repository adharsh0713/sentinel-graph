# ADR-0084: Stages 6+7 results — fresh CIDDS-001 confirmation

Date: 2026-12-26/27. Status: Accepted (results record for the
protocol frozen in ADR-0083 before first data load; champion
`sentinelnet-ens5-v1` untouched, no promotion — promotion remains an
owner decision; no live change). Full record:
`docs/research/packet_aware_experiment_report.md`,
`docs/research/model_comparison_report.md`,
`docs/research/packet_value_assessment.md`,
`docs/research/final_promotion_assessment.md`;
machine-readable run: `reports/fresh_confirmation_stage67.json`.

## What ran

Stage 6 assessed fresh candidates from documentation/metadata only
(`docs/research/fresh_evaluation_stage6_assessment.md`); CIDDS-001
internal week1 (train) / week2 (eval) was selected and frozen in
ADR-0083, pushed before download. Archive SHA-256
`5145d13b2c4ee278390743964f242759ffbf2823336dc7361b4d7255a04c54d9`
(402,679,606 bytes, official hs-coburg.de href) recorded before
parsing; only internal week1/week2 CSVs extracted (SHA-256 in report
manifest), 8,451,520 + 10,310,733 flows, 0 rows dropped, 7+7
included days (none excluded by the ≥20 h span rule; documented
22 Mar failure and 26 Mar DST dates kept as predeclared), raw
discarded. All arms trained on fresh train only, evaluated once.
Cite: Ring, Wunderlich, Grüdl, Landes, Hotho, "Flow-based benchmark
data sets for intrusion detection", ECCWS 2017.

Diagnose-fix disclosures: state builder OOM-killed twice at the
6 GiB cap before any statistic/report (coded builder, then streaming
sufficient-statistics builder, equivalence unit-tested; protocol and
feature definitions unchanged; header/first-row schema check during
diagnosis, no label statistics or selection). Confirmation run
interrupted before report three times (deliberate restart for
elastic thread contention; elastic workers 4→2 for memory, recipe
unchanged; two VM/service restarts) and resumed identically from
seed/elastic checkpoints; dynamics numbers reproduced exactly,
LR490 jitter 0.8271→0.8277 from lbfgs threading. No retuning,
re-slicing, seed or threshold selection on eval.

## Gate verdicts

- **Dynamics: PASS.** Candidate V2 transition MAE 0.6055 vs
  persistence 0.8974 (+32.5%), ridge-direct 0.6681 (+9.4%),
  ridge-iterated 0.6582 (+8.0%, binding); day-clustered 95% CI vs
  binding [+6.4%, +8.8%], 7 eval days, per-day gains +4.8% to
  +9.7% (all positive). Cost, stated plainly: quiet MAE 0.4844 vs
  persistence 0.2737; overall MAE 0.5042 vs persistence 0.3760
  (quiet windows dominate). Candidate beats ridge overall and on
  transitions, not persistence overall.
- **Risk: FAIL.** Hybrid 0.8429 vs binding elastic-A 0.8843
  (C=0.03 by leave-one-train-day-out) = −0.0414, day-clustered CI
  over the 4 attack-bearing eval days [−0.051, +0.023]; LR490
  0.8277. Standalone generated-state readout 0.8849 ties elastic-A
  (+0.0005) with better Brier/ECE/false-alarms at 0.5, but the gate
  arm was hybrid and +0.02 was not met by either arm; standalone
  per-seed readout was unstable (0.650–0.866), so the tie is
  ensemble-dependent. Eval prevalence: 4 of 7 days attack-bearing
  (0.289–0.599), portScan dominates positives; pingScan/DoS/
  bruteForce weak for every arm. Onset PR-AUC ≈ prevalence for
  every arm — no early-warning signal.
- **Packet-value: FAIL (bound stands).** CIDDS-001 has no PCAP; no
  fresh packet test was predeclared or feasible. ADR-0080 reopening
  criteria unchanged and untested.
- **Reliability: PASS.** Zero diverged rollouts (ensemble and
  per-seed), step10/step1 overall compact MAE ratio 1.096 ≤1.5,
  per-seed transition MAE spread 0.5% ≤5% (0.616–0.619), no
  NaN/Inf in the report, hybrid false alarms 19.7/benign-hour ≤1.5×
  LR490 (28.1). The standalone readout seed instability above is
  outside this gate's predeclared checks and is reported as a
  caveat, not hidden by the PASS.

## Decision

The ridge-anchored residual transition form has validated
incremental dynamics value on two surfaces (CSE dev +9.3/+10.0%,
fresh CIDDS-001 +8.0% CI excluding 0) and remains candidate/
research only. It has no validated incremental risk value, no
serving contract, no calibration/MITRE/early-warning claim, and a
quiet-state cost vs persistence that any serving design must price.
No packet stream (ADR-0080). Champion unchanged.

Owner decisions pending: (1) promotion/serving-integration path for
the residual candidate (successor ADR with serving contract, risk
head beating matched baselines by a predeclared margin, quiet-state
gate, calibration/false-alarm budget, shadow evaluation, registry
gate, rollback); (2) orphaned `_tmp_*.pcap` 267 files / 70.9 GiB
delete vs formally retain plus `docs/packet-pipeline.md`
correction; (3) C-coverage packet programme under ADR-0080
reopening criteria; (4) deploy route (unchanged).
