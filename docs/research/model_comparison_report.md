# Model comparison report — Programme 2 final

Date: 2026-12-26/27. Surfaces: CSE-CIC-IDS2018 dev (train 14/15/16/20/21
Feb, validation 22/23 Feb web regime; exposed test never used in
Programme 2) and fresh CIDDS-001 confirmation (ADR-0083: internal
week1 15–21 Mar 2017 train, week2 22–28 Mar 2017 eval, 7+7 days,
20,027 windows each; all arms trained on fresh train). Champion
`sentinelnet-ens5-v1` is the serving model throughout; no challenger
below is promoted. Numbers are mean over horizons 30/60/120/300 s for
risk (sustained PR-AUC) and compact-23 transition MAE mean steps
1/2/4 for dynamics, unless stated.

## Dynamics (transition MAE, lower better)

| model | CSE dev val | fresh CIDDS-001 eval |
|---|---:|---:|
| persistence | 0.4498 | 0.8974 |
| ridge-direct | 0.4046 | 0.6681 |
| ridge-iterated (anchor rolled) | 0.4010 | 0.6582 |
| probGRU (cited, dev only) | 0.434 | not run (superseded) |
| residual V1 det 1-step (dev only) | 0.3664 | not run (frozen out) |
| residual V2 det rollout-loss | 0.3642 (post-hoc) | **0.6055** |
| residual V3 det hurdle (dev primary) | 0.3671 | not run (frozen out) |
| residual V4 prob hurdle (dev only) | 0.3794 | not run |

Fresh relative improvement, candidate V2 vs persistence +32.5%, vs
ridge-direct +9.4%, vs ridge-iterated (binding) **+8.0%**, day-clustered
95% CI [+6.4%, +8.8%] over 7 eval days — dynamics gate **PASS**
(≥5% vs every baseline, CI excludes 0). This confirms the dev result
(V3 +9.3%, V2 +10.0% post-hoc) on a genuinely fresh environment with
the V2 form frozen before data access. Anchoring (H-D1) is supported
on both surfaces; rollout loss (H-D3) small support on dev; hurdle
(H-D2) bought nothing and was frozen out.

Honest costs, both surfaces: quiet-state MAE remains far worse than
persistence (fresh candidate 0.4844 vs persistence 0.2737; dev 0.2566
vs 0.2272), inherited from the ridge anchor (fresh ridge-direct quiet
0.5181) and only partly repaired by the residual. Fresh overall MAE
candidate 0.5042 beats ridge (0.5424/0.5428) but loses to persistence
(0.3760) because quiet windows dominate the fresh eval mix. The
candidate is a better *transition* model than every baseline and a
worse *quiet* model than persistence; any serving use must price
that trade-off, and the gated claim was transition dynamics only.

## Risk (sustained PR-AUC, higher better)

| arm | CSE dev val | fresh CIDDS-001 eval |
|---|---:|---:|
| LR490 matched baseline | 0.1871 | 0.8277 |
| elastic-A regularised matched LR | 0.1639 | 0.8843 (C=0.03 by LODO) |
| standalone generated-state readout | 0.1801 (V3) | 0.8849 (V2) |
| hybrid 490 + trajectory | 0.1873 (V3) | 0.8429 (V2) |
| probGRU readout (cited) | 0.160 | not run |
| GRU A flow+host (Stage 2 surface) | 0.268 | not run |
| packet arms B/E/F | below A/G (Stage 2) | no PCAP; FAIL bound |

Fresh verdict: **risk gate FAIL**. Hybrid 0.8429 vs binding elastic-A
0.8843 = −0.0414 (day-clustered CI over the 4 attack-bearing eval days
[−0.051, +0.023]); standalone 0.8849 ties elastic-A (+0.0005) and
beats LR490 (+0.057), with better Brier/ECE/false-alarms at 0.5 than
both baselines, but a tie is not the predeclared +0.02 and the gate
arm was hybrid (no arm-picking). Standalone per-seed readout PR-AUC
was unstable (0.650–0.866; ensemble 0.8849), so even the tie is
ensemble-dependent. Per-family fresh: portScan dominates positives
(4,380 windows/horizon; standalone 0.885, elastic-A 0.896); pingScan,
DoS, bruteForce are weak for every arm (≤0.58, ≤0.10, ≤0.26).
Onset PR-AUC ≈ prevalence for every arm (e.g. 30 s standalone 0.0137
vs prevalence 0.0129): no early-warning signal, again.

Dev reading (unchanged): hybrid tied LR490 (+0.0002) and only
nominally passed against a weaker-than-expected elastic-A; standalone
approached but did not exceed LR490. Generated-state risk has not
earned complexity over matched LR on dev. Fresh prevalence and
separability differ sharply (LR490 0.828 fresh vs 0.187 dev), so
absolute PR-AUC values are not comparable across surfaces; only
within-surface deltas against matched baselines count.

## Champion context (not re-evaluated here)

`sentinelnet-ens5-v1`: exposed-test F1 0.707, ROC 0.832, ECE 0.143,
onsets 0/5 (ADR-0074/0075 final run). Full-coverage challengers
GRU+host F1 0.757 / SentinelNet 0.739 on the same exposed test are
upper-bound same-test comparisons (ADR-0055 reuse disclosure), not
confirmed improvements. The residual transition candidate is a
dynamics/research challenger, not a like-for-like champion
replacement: it has no serving contract, no calibrated risk head
that beats matched LR, and no promotion gate pass. Promotion
remains an owner decision through the registry gate.
