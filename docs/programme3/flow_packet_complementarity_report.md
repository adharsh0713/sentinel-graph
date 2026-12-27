# Flow-expansion and packet-complementarity report

Date: 2026-12-27. Preregistration frozen before experiments
(`flow_packet_complementarity_preregistration.md`, commit f00c3dc).
Script `scripts/programme3_flow_complementarity.py`, raw results
`reports/programme3_flow_complementarity.json`. **Exploratory only**: no
untouched confirmation surface exists; exposed test days were not loaded.

## Results (mean PR-AUC over 30/60/120/300s sustained presence)

| Arm | Flat features | Val LR | Val elastic | LODO-7 LR mean | Val false alarms/benign h (h1, thr 0.5) |
|---|---:|---:|---:|---:|---:|
| F24+H | 490 | **0.244** | 0.224 | **0.515** | 6.6 |
| F-expanded+H | 1000 | 0.186 | 0.194 | 0.462 | 2.5 |
| F24+H+P | 740 | 0.192 | 0.201 | 0.515 | 8.2 |
| F-expanded+H+P | 1250 | 0.176 | 0.195 | 0.458 | 5.5 |
| F-expanded+P | 1000 | 0.157 | 0.183 | 0.362 | 51.8 |

Persistence validation PR-AUC 0.518 (continuation-dominated target, as
established in the postmortem; all learned arms rank below persistence on
this surface, consistent with prior validation findings).

## Conditional deltas (ΔPR-AUC)

| Comparison | Val LR | Val elastic | LODO LR |
|---|---:|---:|---:|
| Expanded flow: (Fexp+H) − (F24+H) | −0.058 | −0.030 | −0.053 |
| Packet given F24+H | −0.052 | −0.024 | +0.001 |
| **Packet given Fexp+H (central)** | **−0.010** | **+0.001** | **−0.003** |
| Interaction | +0.042 | +0.025 | −0.004 |

Central LODO day deltas range −0.096 to +0.089 across 7 days;
day-clustered bootstrap 95% CI **[−0.056, +0.049]**. Gate (+0.02, CI
excluding zero): **FAIL on point estimate, INCONCLUSIVE on interval** —
with 7 heterogeneous days the interval cannot resolve a +0.02 effect, and
the point estimates on both surfaces are ≤0.001.

Per validation day (LR): F24+H 0.175/0.313 (22/23 Feb) vs Fexp+H
0.155/0.215, Fexp+H+P 0.156/0.189. Expansion and packet both lose on both
days; no single-day artefact drives the negative. Validation family is web
attacks only, so per-family generality is UNKNOWN.

## Redundancy diagnostics (train covered days)

Median max |ρ| of expanded channels against existing blocks: F24 0.888,
host24 0.633, packet24 0.164. The expanded block is largely a re-encoding
of flow24/host24 information (ece_rate and subflow share are near-degenerate,
|ρ|≈1.0 against existing channels), while remaining weakly correlated with
packet24. So the failure is not "expanded flow already contained the packet
information": packet channels are near-orthogonal and still add nothing
conditional on either flow representation.

## Interpretation (per preregistered rules)

- Expanded flow does **not** improve; it hurts on both surfaces and both
  model classes (−0.03 to −0.06). Recorded separately: flow24's narrowness
  is real (provenance audit), but this 51-channel expansion of it is not
  incrementally predictive under matched linear models. Doubling flattened
  dimensionality (490→1000) against ~4.9k training windows with 5 training
  days is a plausible mechanism (STRONGLY SUPPORTED, not isolated).
- Packet does **not** become useful conditional on expanded flow. The
  central comparison is ≈0/negative everywhere; the positive val
  interaction (+0.042) is arithmetic on two negatives and does not
  replicate in LODO (−0.004). No interaction claim.
- F-expanded+P without host is worst and false-alarm-heavy (51.8/h):
  host24 remains the load-bearing block.
- Neither direction succeeds: **the tested feature-expansion direction is
  closed** per stop rule. No further feature-set iteration.
- This does not show packet data is useless in principle (conditioned,
  per-host packet value remains UNKNOWN/untestable on current data), and
  does not show the original flow selection was defective: flow24+H remains
  the best tested representation, which retroactively supports the compact
  contract even though its selection was undocumented.

## Limitations

Linear flattened models only (matched-budget requirement); a sequence model
might exploit expanded channels differently, but that is a new hypothesis
requiring its own preregistration, not a continuation. Elastic-net is SGD
log-loss (max_iter 200, some non-convergence warnings), alpha selected
inner-LODO identically per arm; it agrees directionally with LR on every
delta. Completed-flow semantics of expanded fields limit live transfer
regardless of result. Validation is 2 web-attack days; LODO mixes regimes.

## Governance

Serving contract, champion, registry, SIH freeze unchanged (hash-verified).
Frozen packet24 record unmodified; existing artifacts reused; expanded
states computed from existing raw flow CSVs only, cached untracked.
