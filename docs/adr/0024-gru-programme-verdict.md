# ADR-0024: GRU programme — ensemble, temporal resolution, capacity

Date: 2026-12-16
Status: Accepted (findings; no promotion/swap, owner decision pending)

Method: `scripts/programme_gru_host_own.py A`, report
`reports/gru_programme.json`. Corrected ordering, 5/2/3, horizons
30/60/120/300s, val FPR≤5% thresholds. Configuration selection on
validation only (mean val ROC + val F1); test evaluated once per config.

## A1 Seed-ensembles (30s × 10, 5 seeds)

| Arm | Seed F1 | Ensemble F1 | ROC | Val ROC | Quiet h1 (ens) | ECE | Episodes | Onsets |
|---|---|---|---|---|---|---|---|---|
| GRU aggregate | 0.668±0.004 | 0.669 | 0.793 | 0.457 | 0.000 | 0.037 | 5 | 0/5 |
| GRU +host | 0.611±0.138 | **0.687** | **0.809** | **0.576** | **0.221** | 0.149 | 40 | 0/5 |

Ensembling fixes the host arm's seed collapse (one seed 0.375) and it
becomes the best F1/quiet operating point so far — at 8× the alert
episodes and 4× the ECE of aggregate. Stability is bought, calibration
and episode cost are not.

## A2 Temporal resolution (GRU aggregate, 3-seed screening)

Constant 300s history: 5s×60 F1 0.664, 10s×30 0.671, 15s×20 **0.675**
(ensemble 0.676, ECE 0.043, 6 episodes), 30s×10 0.668, 60s×5 0.638.
Constant 10 steps: 5s 0.513, 10s 0.652, 15s 0.670, 60s 0.636.
Validation ranking selected 5s×10 and 10s×10 for 5-seed confirmation
(val ROC 0.54/0.53 — finer states rank quiet validation attacks better);
confirmed test F1 0.543±0.071 / 0.655±0.010, ensembles 0.577/0.662,
episodes 175/32. Validation ranking does not transfer to test operating
point — same disease as ADR-0020, now measured across resolutions.

**Onsets:** finer resolutions show 2/7 "caught" — both are 30–40s benign
gaps *inside* the 2 Mar botnet attack (extra onsets created by splitting
states), not true emergence. The 5 genuine onsets remain 0/5 at every
resolution; risk trajectory is flat-to-declining into onset. Finer states
do not reveal a precursor in aggregate features. Quiet-day F1 stays
≤0.012 at all resolutions without host features.

## A3 Capacity/dropout (validation screening, 3 seeds)

Smaller hidden (32) ranks validation better (val ROC 0.51–0.52 vs
0.44–0.46 for 64/128) and test ROC 0.83, but seed F1 collapses
(0.55–0.62 ± 0.06–0.13); validation-best h32/d0.3 confirmed at 5 seeds:
F1 0.554±0.130, ensemble 0.608. h64/h128 are indistinguishable
(F1 0.666±0.003, ECE 0.032–0.039). Capacity is not the bottleneck;
h64/d0.2 baseline stands as the stable GRU config. Phase B nevertheless
uses the validation-selected h32/d0.3 + host to test whether host
features stabilise the better-ranking small model — selection honesty
over test-chasing.

## Verdict

GRU work is complete as an architecture family: stable aggregate
operating point (ensemble 0.669, ECE 0.037), best quiet signal only with
host features (ensemble 0.687/quiet 0.221, episode/ECE cost), resolution
15s×20 marginally best screening F1 but not validation-selected, no
onset precursor at any resolution. Remaining gains must come from
representation (host, Phase B) or formulation (Phase C), not GRU tuning.
