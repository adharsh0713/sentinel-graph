# ADR-0063: Stage monotonicity results

Date: 2026-12-23
Status: Accepted (diagnostic recorded; no model change, no promotion)

Method per ADR-0062, predeclared before running. Champion
sentinelnet-ens5-v1 aggregate-only degraded mode on corrected-grid test
days. Report: `reports/stage_monotonicity.json`.

| Day | Windows | Windows with stage violation | Pair violation rate |
|---|---:|---:|---:|
| 28 Feb | 1119 | 0.54% | 0.18% |
| 1 Mar infiltration | 1120 | 0.27% | 0.09% |
| 2 Mar botnet | 1029 | 12.34% | 4.24% |
| Pooled | 3268 | 4.16% | 1.43% |

Mean stage drop when violating is exactly 1 stage in every case. Raw risk
decreases on 39.8% of adjacent horizon pairs pooled, but never by more
than 0.05: horizon risks are tightly coupled, so stage violations are
threshold-boundary crossings, concentrated on the loud botnet day where
mean stage sits near the 0.60 boundary.

Reading, plainly: the forecast progression is ordinally consistent
almost everywhere, and where it steps backwards it steps one stage at a
boundary. On quiet days mean stage stays below 0.3 at all horizons, which
is the abstention regime, not progression evidence. This says nothing
about correct MITRE stages, early warning, or unseen-family
generalisation. MITRE output remains candidate + abstention.
