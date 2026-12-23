# ADR-0065: W0 precursor existence test — results

Date: 2026-12-23
Status: Accepted (negative bound recorded; no promotion, test sealed)

Method per ADR-0064, predeclared before running. Reports:
`reports/precursor_w0.json`, `reports/precursor_label_audit.json`,
`reports/precursor_placebo.json`, `reports/precursor_verdict.json`.
Scripts: `scripts/precursor_w0.py`, `scripts/precursor_label_audit.py`,
`scripts/precursor_placebo.py`. Tests: `tests/test_precursor_w0.py`.

## Verdict

**NEGATIVE — precursor existence not established; W1 is not gated
open by this test.**

The mechanical ADR-0064 rule returns POSITIVE (146 qualifying hits),
but a placebo validity diagnostic invalidates that reading: benign
pseudo-onsets run through identical matched-control, AUC and
day-bootstrap machinery also return POSITIVE on 5/5 seeds, with
30–79 qualifying per-feature hits (real data: 132 per-feature hits)
and a placebo ceiling-probe LOFO AUC of 0.643, CI [0.595, 0.700],
all families above 0.5. At 13–17 episodes over 5–7 days
(1–2 days per family), the stratified day-clustered bootstrap
barely changes sample composition, so its CIs understate episode
sampling variance and exclude chance far too often. A rule that
fires on benign placebo windows cannot establish a precursor.
Host/packet point estimates below are suggestive and worth a
better-powered design; they are not evidence at this n. This is
the G1 bound: no precursor signal beyond matched activity is
*established* in flow/host/packet window summaries at H >= 60 s
on train/validation families, and the sustained-risk framing
stands. It does not prove no precursor exists.

## Episodes

Onset = first attack state after >= 20 benign states (30 s grid),
train/validation only, test sealed and never loaded.

| Family | Days | Episodes | Streams |
|---|---|---:|---|
| brute_force | 14 Feb | 2 | flow/host/packet |
| dos | 15, 16 Feb | 4 | flow/host/packet |
| ddos | 20, 21 Feb | 4 | flow only (no host/packet coverage) |
| web | 22, 23 Feb | 7 | flow/host/packet |

17 episodes total (13 with host/packet), 5 matched controls each
(same day, hour +/-1, nearest log flow-count activity; no hour-band
relaxation was needed). Host/packet alignment verified: coverage
correlation with flow count peaks at lag 0 on every covered day.

## Per-feature AUC (primary matched controls, day-bootstrap CI)

Best feature per stream/H; full 24-feature tables in the report.
Median AUC across features is 0.46–0.54 in every block — there is
no broad shift, only tail features, as multiplicity predicts.

| Stream/H | n ep | Best feature | AUC | Day CI | Family AUC |
|---|---:|---|---:|---|---|
| flow H60 | 17 | avg_packet_size_max | 0.431 | [0.387, 0.471] | brute .25, ddos .60, dos .48, web .30 |
| flow H120 | 17 | flow_duration_max | 0.430 | [0.375, 0.468] | brute .30, ddos .56, dos .34, web .38 |
| flow H300 | 17 | avg_packet_size_max | 0.442 | [0.387, 0.490] | brute .50, ddos .59, dos .39, web .27 |
| host H60 | 13 | small_packet_frac | 0.650 | [0.576, 0.703] | brute .15, dos .64, web .69 |
| host H120 | 13 | dst_port_entropy | 0.741 | [0.667, 0.804] | brute .60, dos .72, web .76 |
| host H300 | 13 | dst_port_entropy | 0.652 | [0.596, 0.668] | brute .45, dos .69, web .67 |
| packet H60 | 13 | retrans_frac | 0.720 | [0.661, 0.767] | brute .40, dos .80, web .77 |
| packet H120 | 13 | payload_mean | 0.301 | [0.226, 0.382] | brute .65, dos .26, web .35 |
| packet H300 | 13 | tcp_frac | 0.335 | [0.291, 0.374] | brute .05, dos .34, web .34 |

CI-excludes-chance counts (of 24) at H60/120/300: flow 10/8/10,
host 14/16/10, packet 17/14/13 — versus placebo 61–99 of 288
across all streams/H, i.e. the same order. Episode-cluster
bootstrap sensitivity (resample episodes within family) widens
CIs materially: excludes-chance counts flow 3/3/1, host 1/9/2,
packet 5/10/4; e.g. host dst_port_entropy H120 AUC 0.741,
episode CI [0.586, 0.884]; packet retrans_frac H60 0.720
[0.627, 0.813]; packet payload_mean H120 0.301 [0.185, 0.432].
Secondary unmatched (day/hour only) controls show the same
host/packet tail features, so the point signal is not purely an
activity-matching artefact — but placebo shows the procedure
manufactures comparable tails from benign windows.

## Supervised ceiling probe (upper bound, not a candidate)

LOFO AUC (day CI), H >= 60, selected; full table in report.

| Combo/H/model | LOFO AUC | Day CI | Family AUC | Grouped-5fold |
|---|---:|---|---|---:|
| flow H60 logistic | 0.574 | [0.480, 0.678] | .55/.56/.81/.51 | 0.491 |
| flow H120 logistic | 0.338 | [0.220, 0.440] | .15/.21/.41/.31 | 0.376 |
| flow H300 gbm | 0.542 | [0.519, 0.563] | .85/.34/.57/.54 | 0.595 |
| host H120 logistic | 0.562 | [0.529, 0.604] | brute .65, dos .64, web .51 | 0.600 |
| host H300 logistic | 0.639 | [0.607, 0.652] | brute .85, dos .55, web .68 | 0.632 |
| host H300 gbm | 0.590 | [0.565, 0.614] | brute .50, dos .78, web .50 | 0.753 |
| packet H60 logistic | 0.658 | [0.618, 0.701] | brute .55, dos .76, web .63 | 0.740 |
| packet H120 logistic | 0.570 | [0.508, 0.627] | brute .30, dos .71, web .54 | 0.489 |
| packet H300 logistic | 0.568 | [0.507, 0.643] | brute .85, dos .38, web .60 | 0.580 |
| all H120 gbm | 0.373 | [0.357, 0.393] | brute .35, dos .30, web .50 | 0.554 |
| all H300 logistic | 0.632 | [0.596, 0.697] | brute .80, dos .55, web .70 | 0.659 |

Inverse AUCs (0.34–0.43) qualifying under the two-sided rule are
themselves a warning sign of selection/matching artefacts rather
than precursor physics. Placebo ceiling (seed 101, flow H120
logistic) reached LOFO 0.643 [0.595, 0.700] on benign windows.

## V6 E_dyn rollout divergence

Step-1 divergence, 5 seeds, covered days; brute/dos in-sample for
E_dyn, web out-of-sample.

| H | AUC | Day CI | Family AUC |
|---:|---:|---|---|
| 30 | 0.418 | [0.360, 0.482] | — |
| 60 | 0.451 | [0.422, 0.480] | brute .30, dos .575, web .40 |
| 120 | 0.396 | [0.394, 0.410] | brute .20, dos .55, web .343 |
| 300 | 0.503 | [0.447, 0.549] | — |

Divergence is if anything *lower* before onsets than before
matched benign windows; no positive precursor reading. The H120
CI width (0.016) illustrates the day-bootstrap understatement.

## Finer resolution (one sweep)

- 5 s flow shape (slope, last-30 s minus mean; 48 features):
  median AUC ~0.49–0.50, CI-excludes 8/11/10 of 48 at
  H60/120/300, best slope:syn_rate_mean H60 0.597,
  last30minusmean:flow_duration_max H120 0.641,
  slope:ack_rate_mean H300 0.305. Same placebo-scale tail.
- 1 s flow count from raw timestamps: mean AUC 0.49–0.50 at all
  H (activity matching works); max H300 0.571 [0.527, 0.636]
  (brute .75, ddos .49, dos .53, web .70), slope H300 0.574
  [0.423, 0.708], last-10 s mean ~0.49–0.51. No sharp
  last-seconds ramp.
- Host/packet finer than 30 s: impossible from retained data
  (extract-process-discard; only 30 s aggregates survive).
  Bound stated, not worked around.

## Label audit (one audit)

- First attack-labelled flow falls inside the onset state for
  all 17 episodes: offset 0–27 s, median 14 s. Zero attack flows
  in [-300, 0) s for every episode. The label transition is
  sharp at flow level; there is no labelled-attack leakage into
  pre-onset windows and no evidence labels lag a labelled ramp.
- Onset-state intensity is a trickle for web (1–10 attack flows,
  intensity 0.001–0.011) and a flood for dos/ddos on 16/21 Feb
  (intensity 0.67–1.0); brute/dos-15 Feb intermediate.
- Activity ramp: pre-onset flow_count means match controls
  closely in [-300,-60) and [-60,0) for every family (e.g. web
  937/877 vs control 926/862; brute 868/952 vs 844/974), and
  host log-coverage is flat pre-onset. No volume ramp precedes
  onset; volume jumps at/after onset for dos/ddos only.
- Corrected-onset rule (flow_count > benign median + 3 MAD,
  sustained 2 states): leads >= 60 s for 8/17 episodes, below
  the predeclared half, so no corrected rerun. Several leads
  are artefacts of near-empty days (16/21 Feb pre-onset bins
  contain 1–16 flows total; benign median/MAD ~0), not a
  physical ramp.
- First packet time is not retained in merged aggregates;
  bounded by the flat 30 s coverage ramp above. Attack-flow
  durations vary by family (median ~0 s brute/Hulk to ~120 s
  LOIC/Slowloris) and do not imply label lag, since timestamps
  are flow starts and first attack flow is inside the onset
  state.

## Claims discipline

No early-warning or precursor claim is supported. The mechanical
POSITIVE is reported only to show why it is not believed: the
placebo diagnostic, run because 146 qualifying hits at n=17 was
implausible, shows the predeclared CI/rule pair is not
discriminative at this day/episode count. Any future W1 needs a
design with more independent episodes (or an external dataset),
episode-level inference, and a placebo gate predeclared up front.
Champion, sustained-risk framing and test sealing are unchanged.
