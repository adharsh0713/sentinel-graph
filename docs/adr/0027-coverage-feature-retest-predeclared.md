# ADR-0027: Coverage-feature ablation retest — predeclared hypothesis

Date: 2026-12-16
Status: Accepted (findings; hypothesis not adopted)

## Hypothesis (from ADR-0025 test-ablation observation)

Dropping the packet-shape/coverage host feature group
(`small_packet_frac`, `burstiness_cv`, `log_coverage_packets`,
`coverage_ratio`; coverage mask retained) improves the operating point
of host-augmented models, because coverage features encode capture
subset artefacts rather than attack behaviour.

## Arms (locked protocol: corrected ordering, 5/2/3, 30s×10,
## horizons 30/60/120/300s, val FPR≤5% thresholds, 5 seeds, ensembles)

1. GRU h64/d0.2 aggregate+host, full host block (reference, ADR-0024)
2. GRU h64/d0.2 aggregate+host, minus packet-shape/coverage group
3. SentinelNet −onset-weight, full host block (reference, ADR-0026)
4. SentinelNet −onset-weight, minus packet-shape/coverage group

Dropped features are mean-imputed exactly as in ADR-0025 ablation
(train covered-day mean), so input dimensionality is unchanged and the
only difference is information content.

## Adoption criteria (declared before any test evaluation of arms 2/4)

Adopt the minus-group variant as the preferred host configuration only
if ALL hold, per model family, ensemble metrics:

- mean test F1 improves by ≥ +0.02 in at least one family and is no
  worse than −0.01 in the other;
- quiet-day h1 F1 does not drop by more than 0.03 in either family;
- mean test ECE does not increase by more than 0.03 in either family;
- alert episodes do not increase by more than 25% in either family;
- mean validation ROC does not drop by more than 0.02 in either family
  (guard against a test-only fluke);
- onsets reported regardless (expected 0/5, not a criterion).

If criteria are not met, full host block is retained and the ADR-0025
observation is recorded as not replicated under predeclared test.
No champion promotion either way; owner decides.

## Results (5-seed ensembles, reports/coverage_feature_retest.json)

| Arm | F1 | Quiet h1 | ECE | Episodes | Val ROC | Onsets |
|---|---|---|---|---|---|---|
| GRU+host full | 0.687 | 0.221 | 0.149 | 40 | 0.569 | 0/5 |
| GRU+host −cov group | 0.628 | 0.074 | 0.173 | 20 | 0.537 | 0/5 |
| SentinelNet full | 0.707 | 0.214 | 0.143 | 16 | 0.597 | 0/5 |
| SentinelNet −cov group | 0.711 | 0.218 | 0.124 | 16 | 0.532 | 0/5 |

Full arms reproduce ADR-0024/0026 exactly. Criteria: F1 gain ≥+0.02
in one family — failed (best +0.004); no family worse than −0.01 —
failed (GRU −0.059); quiet drop ≤0.03 — failed (GRU −0.146); ECE and
episode criteria passed; val ROC drop ≤0.02 — failed (both families).

## Verdict

**Not adopted.** The ADR-0025 observation (0.733/0.422 for h32+host
minus group, 3 seeds) does not replicate for h64 GRU or SentinelNet
under predeclared criteria; for GRU the group is load-bearing for
quiet-day signal. Full host block retained. This is the predeclared
process working as intended: a test-ablation fluke was not promoted.
