# ADR-0025: Host programme — ablation, coverage, GNN multi-seed

Date: 2026-12-16
Status: Accepted (findings; no promotion/swap, owner decision pending)

Method: `scripts/programme_gru_host_own.py B`, report
`reports/host_programme.json`. Locked protocol, val FPR≤5% thresholds.
Host features from PCAP subset (~23 of ~440 hosts/day, 8/10 days;
uncovered train days mean-imputed with mask, ADR-0023).

## B1 Best GRU + host, group ablation

Validation-selected h32/d0.3 + host, 5 seeds: seed F1 0.389±0.302
(collapses worse than h64), ensemble F1 0.658, ROC 0.823, val ROC 0.573,
quiet h1 0.253, ECE 0.151, 30 episodes, onsets 0/5. Host features do not
stabilise the small model; h64+host ensemble (ADR-0024: 0.687) remains
the better host operating point.

Leave-one-group-out (3-seed ensembles, vs full 0.658/quiet 0.253):
without flags **0.441/0.031** (SYN/RST host ratios are load-bearing),
without novelty 0.584/0.206, without activity 0.597/0.345, without
ports 0.647/0.268, without concentration/fan 0.654/0.159, without
packet-shape/coverage **0.733/0.422**. The last is a test-ablation
observation, not a design adoption: dropping coverage/shape features is
a hypothesis to predeclare and test on future/cross-dataset data, not
cherry-picked into the champion path. Ranking (ROC 0.82–0.85) barely
moves in any ablation; operating point and quiet F1 are what move.

## B3 Coverage sensitivity

Shrinking the host block toward its train mean by 25/50/75% (simulating
thinner coverage): ensemble F1 0.591/0.597/0.597, quiet 0.195 flat,
ROC 0.820 flat. Caveat: linear shrinkage is near-invertible for a
retrained model, so this bounds signal-strength sensitivity, not true
host-coverage loss. It suggests ranking survives large signal thinning;
quiet F1 drops once (~0.25→0.20) then plateaus. True coverage curve
needs packet-level host resampling or the full streaming extraction
(~27h, ADR-0019); not claimed here.

## B2 Temporal GNN, 5 seeds, subset coverage

Seed F1 0.128±0.046, ensemble 0.161, ROC 0.709, val ROC 0.535,
quiet h1 **0.265** (28 Feb 0.207, 1 Mar 0.324), botnet h1 0.051,
ECE 0.254, 38 episodes, onsets 0/5. One seed's ROC collapses to 0.46.
Graph representation sees quiet attacks relatively better than loud
ones — inverse of aggregate models — but absolute operating point is
far from champion-grade at subset coverage. Gate still not passed;
full-coverage GNN remains gated on streaming extraction. Graph exists
only on the 30s grid; Phase A showed no finer-resolution precursor, so
no finer graph was built.

## Verdict

Host representation is confirmed valuable for quiet attacks (flags and
novelty especially), costly in episodes/calibration, and not yet a
champion. Own formulation (Phase C) must fuse aggregate+host while
fixing stability/episodes; coverage features are suspect but retained
until a predeclared test says otherwise.
