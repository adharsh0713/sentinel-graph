# Final promotion assessment — Programme 2

Date: 2026-12-26/27. Champion `sentinelnet-ens5-v1` unchanged and
serving. **No promotion is made or recommended automatically**;
promotion is an owner decision through the registry gate (ADR-0031),
and this programme was explicitly barred from promoting even on
PASS.

## Gate summary

| gate | verdict |
|---|---|
| Dynamics (residual V2 vs strongest baseline) | **PASS** — dev +9.3/+10.0%, fresh +8.0% CI [+6.4%, +8.8%] |
| Risk (hybrid vs strongest matched LR, +0.02) | **FAIL** — fresh −0.0414 vs elastic-A; standalone tie +0.0005 |
| Packet-value | **FAIL** (bound, ADR-0080) |
| Reliability | **PASS** — no divergence, growth 1.096, seed spread 0.5%, false-alarm bound met |

## Assessment

The ridge-anchored residual transition model is the first dynamics
challenger in this programme with validated incremental value: it
beats persistence, ridge-direct, and ridge-iterated on transition
MAE on CSE dev and again, with the form frozen before data access,
on fresh CIDDS-001 (7 eval days, day-clustered CI excluding 0).
That earns it candidate/research status with a confirmed dynamics
claim — nothing more.

It does **not** earn promotion, for reasons that survive the
dynamics PASS:

1. **Risk value unproven.** Fresh hybrid lost to elastic-A
   (0.8429 vs 0.8843) and standalone only tied it (0.8849,
   ensemble-dependent; per-seed readout 0.650–0.866). On dev,
   generated-state
   and hybrid readouts tied the strongest matched baseline
   (hybrid 0.1873 vs LR490 0.1871). A dynamics model whose risk
   readout does not beat matched LR has no serving claim as a
   forecaster.
2. **Quiet-state cost.** Candidate quiet MAE is far worse than
   persistence on both surfaces (fresh 0.4844 vs 0.2737; overall
   fresh MAE 0.5042 vs persistence 0.3760). Serving rollouts would
   hallucinate motion in quiet states unless a separate quiet
   mechanism is designed and validated; the hurdle variant bought
   nothing on dev.
3. **No serving contract.** No live feature parity (fresh schema is
   an adaptation; CSE serving contract is aggregate+host+mask from
   live ingestion), no calibrated probabilities, no thresholds, no
   latency/memory profile, no shadow evaluation, no rollback plan.
   Champion contract and caveats are unchanged.
4. **No early-warning, MITRE, or calibration claim** is supported on
   any surface (onset PR-AUC ≈ prevalence on dev; fresh onset PR-AUC ≈ prevalence for every arm).
5. **Packet stream remains closed.** FAIL bound; C-coverage lead
   unvalidated. Nothing packet-derived enters the architecture.

## What a promotion path would require (owner decision to start)

A successor ADR predeclaring: serving contract and live parity for
the residual model on the CSE schema; risk head that must beat
matched elastic/LR baselines on a sealed or fresh surface by a
predeclared margin; quiet-state handling with its own gate;
calibration and false-alarm budget at a declared operating point;
shadow evaluation against the champion; registry gate pass
(integrity, contract, F1 and quiet-day at least champion, onsets
reported) and tested rollback. Until then: candidate/research
only, explicit selection only, never default.

## Owner decisions pending

1. Promotion / serving integration path above (start or not).
2. Orphaned `_tmp_*.pcap` (267 files, 70.9 GiB) delete vs retain +
   docs correction.
3. C-coverage packet programme under ADR-0080 reopening criteria.
4. Deploy route (unchanged).
