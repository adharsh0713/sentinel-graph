# Stages 4+5 — ridge-anchored residual transition model and generated-state risk

Date: 2026-12-26. Protocol predeclared in ADR-0081 (committed before
any Stage 4/5 training); results recorded in ADR-0082. Champion
`sentinelnet-ens5-v1` untouched, no promotion, no live change.
Exposed test days 28 Feb–2 Mar 2018 never loaded (hard guard).
Everything below is exploratory dev evidence: train 14/15/16/20/21
Feb (4,942 windows, 20/21 host imputed mask 0), validation 22/23 Feb
(2,171 windows, web-attack regime inverted vs train, ADR-0052).
Per-day values are the honest unit; 2 validation days make
day-clustered CIs degenerate (reported labelled). No early-warning,
MITRE, or calibration claim is made.

Artifacts: `src/pipeline/residual_transition.py`,
`scripts/residual_transition_stage45.py` →
`reports/residual_stage45.json`, `tests/test_residual_transition.py`
(6 synthetic tests). Checkpoints resumable under
`data/residual_stage45_cache/` (gitignored data dir).

Status vocabulary: packet/C features **exist**, were **extracted**
(Stage 2) and **consumed** in the Stage 4 diagnostic below. They
showed no **incremental** value and nothing here **validates** them;
ADR-0080 (no packet stream) stands unreopened. The residual
transition model is consumed by Stage 5; its dynamics gain is
incremental on dev, not validated on sealed data (none exists).

## Diagnose-fix disclosures (before/at run, protocol unchanged)

1. Smoke run showed ridge-direct transition MAE ≈0.427 vs the
   probGRU report's 0.405: standardisation was window-weighted and
   clipped. Fixed to probGRU-identical (all train-day states,
   unclipped evaluation space; model inputs/targets clipped ±8
   internally only). After fix: ridge-direct 0.4046, persistence
   0.4498, LR490 PR-AUC 0.1871 — reproducing the probGRU report's
   0.405 / 0.450 / 0.187. Comparator reproduction is the sanity anchor
   for every delta below.
2. Elastic-A saga fits take 10–40 s each (max_iter=1500 epochs;
   weak-regularisation C hits the cap unconverged), 104 fits ≈ 50 min
   serial. Parallelised 2 workers + per-fit checkpoint cache; exact
   recipe unchanged, results identical in kind. A runtime restart
   mid-run resumed from checkpoints (34/100 elastic fits cached).
3. Report-key collision (`elastic_a` selection overwritten by risk
   block) fixed and rerun from cache; all headline numbers identical
   across reruns.

## Stage 4 — dynamics (validation, compact-23 transition MAE mean steps 1/2/4)

| predictor | transition | quiet | overall | rel. vs ridge-direct |
|---|---:|---:|---:|---:|
| persistence | 0.4498 | 0.2272 | 0.3231 | −11.2% |
| ridge direct (gate comparator) | 0.4046 | 0.2581 | 0.3211 | — |
| ridge iterated (anchor alone, rolled) | 0.4010 | 0.2805 | 0.3327 | +0.9% |
| V1 det 1-step residual | 0.3664 | 0.2558 | 0.3035 | **+9.4%** |
| V2 det rollout-loss residual | 0.3642 | 0.2566 | 0.3031 | **+10.0%** |
| V3 det hurdle (primary, predeclared) | 0.3671 | 0.2575 | 0.3048 | **+9.3%** |
| V4 prob hurdle (predictive mean) | 0.3794 | 0.2577 | 0.3104 | **+6.2%** |
| probGRU (cited, not rerun) | 0.434 | — | — | −7.3% |

**Dynamics gate (≥5% vs strongest baseline): PASS on dev** for the
primary variant V3 (+9.3%; per-day 22 Feb +9.4%, 23 Feb +9.2%;
2-day clustered CI degenerate [9.2%, 9.4%]; pooled-dev 7-day
secondary, in-sample-dominated, day-mean +20.4%, CI [13.1%, 27.6%]).
Every variant passes, both days, per-seed transition MAE tight
(V3 seeds 0.370–0.373; V2 0.368–0.371). This is the first dynamics
model in the programme to beat ridge AR out-of-sample within dev;
probGRU lost to it by 7.3% on the same surface.

Per-step transition MAE (steps 1/2/4/10): V2 0.337/0.359/0.396/0.417
vs ridge-direct 0.367/0.402/0.444/0.463 vs persistence
0.407/0.447/0.495/0.541. Free-running error growth step10/step1
1.25–1.27 for residual variants (ridge-direct 1.24, persistence
1.28); zero rollouts diverged beyond train q99.9 state norm at
step 10. Full-48 transition MAE shows the same ordering (V2 step1
0.302 vs ridge 0.331). Per-group step-1 MAE: residual variants beat
ridge-direct in every group (A 0.275 vs 0.291, B 0.331 vs 0.354,
C 0.181 vs 0.191, D 0.124 vs 0.218; aggregate 0.268 vs 0.285, host
0.267 vs 0.287). Group D (coverage_ratio, degenerate saturated
feature) is where ridge-direct is worst and the residual helps most
proportionally, but the gain is not manufactured from D: A/B/C and
aggregate/host all improve.

Hypotheses:

- **H-D1 (anchoring): supported on dev.** Zero-init residual on the
  ridge anchor removes the probGRU failure mode (relearning linear
  dynamics at higher variance). The learned component only models
  what linear dynamics miss, and that remainder is real and
  transferable across the dev regime boundary (both val days,
  ~equal gains).
- **H-D3 (rollout loss): small support.** V2 beats V1 overall
  (0.3642 vs 0.3664 transition; step-10 0.417 vs 0.426) at no step-1
  cost (0.337 vs 0.336). Multi-step free-running training helps
  stability modestly; most of the gain is already in V1.
- **H-D2 (hurdle/quiet tax): not supported as a fix.** V3 quiet MAE
  0.2575 is no better than V2 0.2566 and its transition MAE is
  worse; the gate does learn to close during rollout (mean gate
  0.83 step1 → 0.71 step10) but buys nothing measurable. The quiet
  tax vs persistence remains (+13%: 0.257 vs 0.227) — but note it is
  inherited from the anchor (ridge-direct quiet 0.258), not added by
  the residual: residual variants match ridge quiet error while
  cutting transition error ~10%, so overall MAE beats both ridge
  (0.321) and persistence (0.323). Anchoring caps the quiet tax at
  the anchor's level instead of probGRU's sampled-variance tax.
- **V4 probabilistic**: predictive-mean MAE worse (+6.2% only;
  mixture mean pulled toward persistence, gate mean 0.59), but
  uncertainty behaves as a transition model should: trajectory
  spread grows step1 0.327 → step10 0.638 (ratio 1.95, vs probGRU
  0.97 stationary), ensemble spread ratio 1.91, reported separately.
  Coverage under-covers at step1 (50%→0.450, 80%→0.740, 95%→0.910)
  and over-covers by step4/10 (80%→0.900/0.922). Mixture NLL
  (standardised) 0.168/0.255/0.318/0.504 at steps 1/2/4/10. Dev
  diagnostic only; no calibration claim.

### Packet/C residual diagnostic (covered surface, exploratory)

Linear ridge residual regression from packet/C features to the
direct-ridge compact residual, transition-MAE relative improvement
(mean steps 1/2/4, validation): packet24 **−1.5%**, C-pooled
**−2.2%**, packet+C **−4.4%** — negative at every step (packet
−2.3/−1.1/−1.2%), both days, every arm. **Packet gate (≥5% dynamics
/ +0.02 risk): FAIL, as expected.** Bound: conditional on flow+host,
packet/C input subtracts value in the residual too, consistent with
Stage 2 (elastic-B − elastic-A = −0.008 PR-AUC covered; B−A negative
all classes). This diagnostic does not reopen ADR-0080; only its
sealed criteria could.

## Stage 5 — risk from generated states (validation, sustained PR-AUC mean horizons)

| arm | PR-AUC | 22 Feb | 23 Feb |
|---|---:|---:|---:|
| LR490 (matched baseline) | 0.1871 | 0.1955 | 0.1960 |
| elastic-A (primary comparator, predeclared) | 0.1639 | 0.1515 | 0.1802 |
| standalone generated-state readout (V3) | 0.1801 | 0.1843 | 0.1900 |
| hybrid baseline-plus-world-model (490+trajectory) | 0.1873 | 0.1937 | 0.1969 |
| probGRU readout (cited) | 0.160 | — | — |

Elastic-A on the primary surface chose C=0.01 (strongest
regularisation in grid; LODO PR-AUC 0.624 vs 0.519 at C=1.0;
~94–119 nonzero coefficients/horizon) and is **weaker** than LR490
here (0.164 vs 0.187), opposite to the covered surface where
elastic-A 0.234 beat plain LR 0.215. LODO selection on train regime
does not transfer across the regime boundary — the ADR-0052 pattern
again, now for regularisation strength.

**Risk gates (+0.02 vs primary comparator elastic-A): standalone
FAIL (+0.016; per-day +0.033/+0.010), hybrid PASS nominally
(+0.023; per-day +0.042/+0.017).** The honest reading is narrower:
against the strongest baseline actually present (LR490), standalone
is −0.007 and hybrid is +0.0002 (per-day −0.002/+0.001) — trajectory
features add ~nothing conditional on the 490 observed-history
features on validation, and the hybrid gate pass is against a
comparator that turned out weaker on this surface. That is a
baseline-plus-world-model tie, not validated incremental value.
H-R1 is therefore **not supported** in its strong form; the weaker
form holds: generated-state readout alone (0.180, per-seed
0.170–0.187) now beats probGRU's readout (0.160) and approaches
LR490, because the underlying dynamics are finally better than the
linear baseline — but approaching is not exceeding.

Operating characteristics at fixed 0.5 (no threshold selection):
standalone false alarms 3.1–12.7/benign-hour vs LR490 33–54 and
hybrid 30–36, Brier 0.149–0.177 vs LR490 0.270–0.354, ECE
0.132–0.164 vs 0.270–0.371 — but standalone recall collapses with
horizon (0.129/0.062/0.018/0.031; F1 0.149/0.090/0.032/0.052 vs
LR490 F1 0.257–0.287). Ranking (PR-AUC) is the gated metric;
operating-point differences are descriptive, regime-bound, and no
calibration claim follows. Per-horizon PR-AUC and full
P/R/F1/FPR/FA-per-hour/Brier/ECE tables are in the JSON. Family:
both validation days are web attacks; no other family is present in
validation, so per-family = per-day above, stated not padded.

Onset (exploratory, descriptive only): onset PR-AUC ≈ prevalence at
every horizon for every arm (e.g. 30 s: standalone 0.100, hybrid
0.101, LR490 0.098 vs prevalence 0.089; 300 s: 0.080/0.071/0.064 vs
0.057). No early-warning signal; settled negative stands.

## Uncertainty and limits

2 validation days, one regime (web, inverted), 5 train days with
20/21 host-imputed. Dynamics gains are per-day consistent and
seed-tight, which is stronger dev evidence than most programme
results, but regime transfer beyond web-attack validation is
unproven and pooled-dev numbers are in-sample-dominated. Risk
ranking differences of ±0.02 PR-AUC on 2 days are within regime
noise; the hybrid/LR490 tie could flip on another surface. Elastic
saga fits at C≥0.3 hit the iteration cap unconverged (recipe-bound,
disclosed); LODO selection picked the converged strong-regularisation
end regardless. Fixed-epoch final weights, no validation selection,
by design. No sealed partition exists, so no gate here is a
promotion gate and nothing is promoted.

## Next (owner decisions, none started here)

1. The residual transition model is the first dynamics challenger
   worth a sealed test: a successor ADR could predeclare V2-form
   (rollout loss, no hurdle — noting V2-over-V3 is a post-hoc
   observation from this dev run, so the successor protocol must
   freeze it before sealed access) against ridge-direct with the
   same ≥5% gate, on a designated sealed partition (ADR-0077
   addendum procedure). Until then: candidate/research only.
2. Risk: generated-state/hybrid readouts do not earn complexity over
   LR490 on validation. Do not build serving risk on them without
   sealed evidence; dynamics value and risk value are separate
   claims and only the first moved.
3. Packet: bound tightened, ADR-0080 stands. Owner decisions from
   Stage 3 unchanged (orphaned `_tmp_*.pcap`, future C programme).
