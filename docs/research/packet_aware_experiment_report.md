# Packet-aware experiment report — Programme 2 final (Stages 0–7)

Date: 2026-12-26/27. Champion `sentinelnet-ens5-v1` untouched
throughout; no promotion, no deploy, no live change. Exposed CSE
test (28 Feb–2 Mar 2018) never loaded in Programme 2. Records:
forensic audit, Stage 2 ablations (ADR-0079), architecture decision
(ADR-0080), residual Stages 4+5 (ADR-0081/0082), fresh-data
assessment + frozen confirmation protocol (ADR-0083), confirmation
report `reports/fresh_confirmation_stage67.json`.

## Gate verdicts

| gate | verdict | basis |
|---|---|---|
| Dynamics | **PASS** | Dev V3 +9.3% / V2 +10.0% vs ridge-direct; fresh V2 +8.0% vs binding ridge-iterated (CI [+6.4%, +8.8%], 7 days), +9.4% vs ridge-direct, +32.5% vs persistence |
| Risk | **FAIL** | Dev hybrid +0.0002 vs LR490 (tie); fresh hybrid 0.8429 vs elastic-A 0.8843 (−0.0414, CI [−0.051, +0.023]); standalone ties elastic-A (+0.0005) |
| Packet-value | **FAIL** (bound) | B−A negative all classes/days/surfaces; packet residual −1.5/−2.2/−4.4%; no PCAP in fresh data, no retest predeclared |
| Reliability | **PASS** | Zero diverged rollouts (ensemble + per-seed), step10/step1 MAE ratio 1.096 ≤1.5, per-seed transition spread 0.5% ≤5%, hybrid false alarms 19.7/benign-hour ≤1.5× LR490 (28.1) |

## Stages in brief

- **0+1 Forensic audit**: ADR-0042 tested one representation
  (globally pooled 30 s header moments) with structural defects
  (missingness-as-zero, no direction split, 2/5 train days constant-
  imputed incl. DDoS day, label/feature support mismatch). It cannot
  prove packet information useless. Hypotheses H1–H4 ranked.
- **2 Controlled ablations**: packet24 hurts in LR/RF/XGB/GRU, both
  validation days, covered and full train, with and without host,
  and under matched elastic regularisation (elastic-A 0.234 >
  elastic-B 0.226). C 5 s subwindow content shows feasibility signal
  at ~1% biased coverage (0.229 alone); ordering ~nothing; A+C below
  A. D event sequence below C at higher compute.
- **3 Architecture**: no packet stream (ADR-0080). Contract stays
  aggregate24 + host24 + mask. Reopening criteria frozen.
- **4 Residual transition**: ridge-anchored residual beats ridge AR
  out-of-sample on dev for the first time in the programme (all
  variants, both days, seed-tight). Packet/C residual diagnostic
  negative in every arm — packet bound tightened, ADR-0080 stands.
- **5 Generated-state risk**: standalone 0.1801 and hybrid 0.1873 vs
  LR490 0.1871 / elastic-A 0.1639 on dev. Tie with the strongest
  baseline; no validated incremental risk value. Onset PR-AUC ≈
  prevalence; no early-warning signal.
- **6 Fresh data**: candidates assessed from documentation/metadata
  only (CTU-13, UNSW-NB15, UGR'16, IoT-23, CIDDS-001, others).
  CIDDS-001 internal week1/week2 selected: untouched, fully labelled
  benign+attack in both partitions by documented design, 7+7
  independent days, documented subnets/timeline/artefacts, citation
  terms, 384 MB archive. UNSW-NB15 rejected (2 capture days),
  UGR'16 (236 GB, label ambiguity), IoT-23 (single-device
  degeneracy), CTU-13 held as fallback (background unlabelled).
  Protocol frozen in ADR-0083 and pushed before first data load:
  V2 form, all arms trained on fresh train, gates and reporting
  predeclared, run-once guard.
- **7 Confirmation**: archive SHA-256
  5145d13b2c4ee278390743964f242759ffbf2823336dc7361b4d7255a04c54d9
  recorded before parsing; only internal week1/week2 CSVs extracted
  (hashes in report manifest), states built (8,451,520 + 10,310,733
  flows, 0 dropped, 14 included days, none excluded by the span
  rule), raw discarded. Dynamics PASS (above). Risk FAIL and reliability PASS (gate table). Eval attack prevalence
by day: 22 Mar 0, 23 Mar 0.315, 24 Mar 0.289, 25–26 Mar 0,
27–28 Mar 0.599 — only 4 of 7 eval days bear attacks, so per-day
risk deltas and their CI rest on 4 days; dynamics per-day gains were
positive on all 7 days (+4.8% to +9.7% vs binding baseline).
  Diagnose-fix disclosures: builder OOM-killed twice at the 6 GiB cap
  before any statistic/report (memory-efficient coded builder, then
  streaming sufficient-statistics builder, equivalence unit-tested;
  protocol unchanged); elastic saga workers 4→2 for memory;
  confirmation run interrupted pre-report twice (deliberate restart
  for thread contention, then VM/service restart) and resumed
  identically from seed/elastic checkpoints — dynamics numbers
  reproduced exactly, LR490 jitter 0.8271→0.8277 from lbfgs threading.
  Header/first-row schema check during OOM diagnosis; no label
  statistics or selection resulted.

## Q1–Q5

No canonical Q list exists in the repo; these are the programme
questions reconstructed from ADR-0079/0080/0081 scope, answered
separately.

- **Q1. Does packet-level input add incremental value conditional on
  flow+host?** No for every representation tested (pooled packet24,
  C-pooled, packet+C, A+C concat), across model classes, surfaces,
  and both risk and dynamics-residual framings. Gate FAIL.
- **Q2. Is there a packet representation worth a stream?** Not on
  current evidence. C-form content is the only lead and it is
  unvalidated at ~1% biased coverage with unstable per-day results.
  No stream retained; reopening criteria in ADR-0080.
- **Q3. Does a ridge-anchored residual transition model beat ridge
  AR dynamics?** Yes. Dev +9.3% (V3 primary) / +10.0% (V2), fresh
  confirmation +8.0% vs the binding baseline with day-clustered CI
  excluding 0. First dynamics challenger in the programme to beat
  ridge AR out-of-sample, now on two surfaces. Quiet-state cost vs
  persistence remains and is priced in the comparison report.
- **Q4. Does generated-state risk beat matched LR?** No. Dev hybrid
  tied LR490; fresh hybrid lost to elastic-A by 0.041 and standalone
  only tied it (+0.0005, ensemble-dependent with one readout seed at
  0.650 vs 0.836–0.866 for the rest). Generated-state risk is
  competitive as a standalone ranker on fresh data and better
  calibrated at 0.5 than both baselines there, but it has no
  validated incremental value over matched regularised LR.
- **Q5. Is any challenger promotion-ready?** No. Dynamics value is
  confirmed; risk value is not (FAIL on fresh, tie on dev); packet value is a bound;
  the candidate has no serving contract or calibration claim.
  Promotion, deploy route, and any serving integration remain owner
  decisions. Champion unchanged.

## Exists / extracted / consumed / incremental / validated

Packet features exist, were extracted (full-coverage pooled block;
bounded C/D sample), and were consumed in ablations and diagnostics.
They showed no incremental value and are not validated. The residual
transition model exists, was trained on dev and fresh train, and was
consumed by generated-state risk readouts; its dynamics gain is
incremental on dev and **validated** on fresh CIDDS-001 under the
frozen protocol (form-and-protocol confirmation, adapted schema —
not zero-shot weight transfer). Its risk readout is consumed but
not incrementally validated (fresh tie with elastic-A, hybrid FAIL).

## Uncertainty

Dev: 2 validation days, one inverted web regime, 5 train days with
20/21 host-imputed. Fresh: 7 eval days but one emulated environment
with scripted benign behaviour, scan/DoS/brute-force families only,
two known internal attacker clients, unidirectional-flow schema
adaptations (direction-of-record ratios, flag-presence rates,
flow-weighted host features, degenerate coverage_ratio), documented
22 Mar network failure and 26 Mar DST gap inside eval. Fresh
confirmation validates the model form in a second environment; it
does not validate CSE weights, serving thresholds, calibration,
MITRE staging, or early warning — none is claimed.

## Owner decisions pending

1. Promotion / serving integration of the residual dynamics
   candidate (none started; champion unchanged).
2. Orphaned `_tmp_*.pcap` 267 files / 70.9 GiB: delete vs formally
   retain, plus `docs/packet-pipeline.md` correction.
3. C-coverage programme under ADR-0080 reopening criteria.
4. Deploy route for SentinelGraph generally (unchanged, blocked by
   plan limit at last check).
