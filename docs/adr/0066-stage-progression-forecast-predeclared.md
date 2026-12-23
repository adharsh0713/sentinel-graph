# ADR-0066: Stage progression forecast (W2) — predeclared

Date: 2026-12-23
Status: Predeclared before running any model below. No promotion,
no API/frontend change. Test days (28 Feb, 1 Mar, 2 Mar) are
sealed: not loaded, not scored. The ADR-0063 monotonicity number
(4.16% of test windows) is prior context only.

## Label constraint, resolved first

CSE-CIC-IDS2018 labels name the attack family/tool per flow
(brute_force, dos, ddos, web, infiltration, botnet). There is no
per-window MITRE stage ground truth, and the chronological split
is family-disjoint, so stage accuracy against true stages is
undefined here (ADR-0014/0055/0062).

Option (b), external stage telemetry, was checked locally before
this ADR: no stage/MITRE/telemetry files exist under `data/` or
`models/` (only `data/family_labels/*.corrected12h.json`, family
counts per 30 s bin). Nothing was downloaded. Option (b) has no
data support.

Option (a) is therefore used, with its weakness stated plainly:
**weak stage labels from episode phase**. These are not MITRE
ground truth and must never be reported as such. Several families
do not execute a Recon -> Exfiltration kill chain at all (DoS /
DDoS are Impact, brute force is Credential Access); the weak
label encodes *where in an attack episode* a state sits, mapped
onto the five stage names as an ordinal progression proxy:

- Episode: maximal run of attack states (30 s grid, corrected
  timestamps), merging gaps of <= 3 benign states (90 s; same
  merging convention as ADR-0052 episode counting). Onset is the
  first attack state of the merged episode.
- Weak stage of an attack state at elapsed `e` steps (30 s each)
  from episode onset: `e < 2` Reconnaissance (0), `e < 10`
  Initial Access (1), `e < 30` Lateral Movement (2), `e < 100`
  Command and Control (3), else Exfiltration (4). Boundaries are
  round time marks (1 / 5 / 15 / 50 min) fixed here, not fitted.
  Assumption: early episode = entry, mid = establishment/spread,
  late = sustained objective. Benign states have no stage.
- The forecast is conditional: stage at `t+k` is scored only
  where `t+k` is an attack state (stage defined). This measures
  progression-given-attack, not attack detection and not early
  warning (onsets remain chance-level, ADR-0055).

Circularity guard: the model never receives elapsed time, episode
identity, family, or the current weak stage. It sees traffic
features only. Persistence baselines do use the true current
weak stage, so they are strong, label-aware comparators.

## Protocol: leave-one-family-out inside train+validation

Families/days: brute_force 14 Feb; dos 15+16 Feb; ddos 20+21 Feb
(host block train-mean imputed + coverage mask 0, as before);
web 22+23 Feb. Four folds hold out one family entirely; fit on
the other three. Normalisation, transition taus, class weights
and base rates are fold-train only. Windows never cross days.
History 10 states (5 min), horizons k in {1, 2, 4, 10} steps
(30/60/120/300 s). No checkpoint or threshold selection on the
held fold; fixed epochs, final weights.

## Model: ordinal CORAL head on detached rollout trajectory

Per fold, E_dyn is the v4 RSSM dynamics (`WorldModelV4`,
agg24+host24+mask), trained dynamics-only (`dynamics_loss`:
reconstruction + live KL + transition-weighted rollout state
loss, taus = fold-train q75) for 15 fixed epochs, seed 42,
final epoch. Labels never enter E_dyn. The held family's days
are excluded from E_dyn training too (existing v6 checkpoints
saw brute/dos/ddos, so reusing them would not be LOFO).

Head input per horizon k: detached (stopgrad / no-grad) rollout
latent `z_{t+k}` = concat(h, z) from E_dyn's prior rollout, plus
log k. CORAL ordinal head: shared MLP score s(z_k, k), four
binary tasks P(stage > j), j = 0..3, logits s - b_j with b
constrained increasing (cumulative softplus), so cumulative
probabilities are monotone by construction. Stage probabilities
are successive differences; predicted stage = #{j: P(stage>j) >
0.5}; confidence = max stage probability. Abstention: confidence
< 0.40 (fixed here); primary accuracy is forced-choice on all
scored windows, selective accuracy/coverage secondary. Head:
hidden 64, dropout 0.2, AdamW lr 1e-3, weight decay 1e-2,
30 epochs, batch 256, per-threshold pos_weight from fold-train
capped at 10, 3 seeds (42/1/7) ensembled by mean probability.

Compute contingency, fixed in advance: if timing the first
E_dyn epoch projects > 15 min per fold, E_dyn training is
infeasible at modest CPU and ALL folds switch to documented
detached equivalent features per k: [compact last state (23),
history-mean compact (23), history slope compact (23),
damped-persistence rollout divergence summaries (4), log k],
standardised fold-train only, same CORAL head. The switch, if
taken, applies to every fold and is reported as a deviation
with the timing evidence. No per-fold mixing.

## Baselines (same scored windows)

- Previous-stage persistence: weak stage at t if attack at t,
  else Reconnaissance (entry stage).
- +1: min(persistence stage + 1, 4).
- Family base rate: most frequent weak stage in fold-train
  (family-agnostic, because the held family has no training
  days by construction; using its own stage distribution would
  leak). Held-family stage distribution is reported
  descriptively only.

## Metrics and independent unit

Per family and pooled, per k in {1, 2, 4, 10}: forced-choice
stage accuracy (model, persistence, +1, base rate), n windows /
episodes / days, stage distribution, abstention coverage and
selective accuracy, mean confidence per predicted stage.
Progression AUC per k: windows attack at both t and t+k, score
P(stage_{t+k} > stage_t) from CORAL probabilities, label
stage_{t+k} > stage_t; null if single-class. Monotonicity
violations: windows with t+10 attack, any adjacent decrease in
predicted stage across k = 1, 2, 4, 10; window violation rate
per family and pooled (comparable in form to ADR-0063).

Day/episode is the independent unit, never the window.
Uncertainty for model-minus-persistence accuracy (pooled over
k >= 2 pairs): (i) pooled LOFO day-cluster bootstrap over the
7 days; (ii) per-family episode-cluster bootstrap (resample
episodes within family, all their window-k pairs), 2000 reps,
percentile 95% CI, fixed seed. Brute force has 1 day / few
episodes, so its CI is fragile by construction and flagged;
a family with >= 2 days must also show a positive difference on
each day to count toward the decision below.

## Decision rule (fixed)

Validated progression forecast iff BOTH: accuracy at k >= 2
beats persistence with CI excluding zero on >= 2 families
(episode-cluster CI, plus per-day positivity where applicable),
AND pooled monotonicity window violation rate <= 5%.
Otherwise the consistency-only framing of ADR-0062/0063 is
retained: progression is a diagnostic, MITRE output stays
candidate + abstention, no stage-accuracy claim ships.
A negative result is a deliverable and is reported as such.

## Deliverables

`scripts/stage_progression.py`, `reports/stage_progression.json`,
`tests/test_stage_progression.py`, results ADR-0067. No commit
by this agent (coordinator commits); no frontend/API/other-ADR
changes.
