# Probabilistic GRU challenger — Stages 4–6 report (2026-12-26)

Champion `sentinelnet-ens5-v1`, its checkpoint, registry entry, and
serving default are untouched throughout. No promotion. The
challenger `probgru-ens5-v1` / identity
`probabilistic_gru_transition` remains candidate/research only.
**No sealed data exists** (ADR-0077 addendum with ≥5
not-yet-accessed days + hashes required before first load); the
sealed gate is INCONCLUSIVE/blocked and exposed test days were
never loaded in Stages 4–6.

## Stage 4 — frozen dev evaluation (exploratory, not sealed)

Implemented: `scripts/probabilistic_gru_dev_evaluation.py`
(resumable chunk cache), machine-readable
`reports/probabilistic_gru_dev_evaluation.json`, summary
`docs/research/probabilistic_gru_dev_evaluation.md`. Model/config
frozen (`probgru-ens5-v1`, config hash in manifest); nothing
selected or tuned. Dev = train+val (7,113 windows; train in-sample
for every arm, validation selected the Stage A checkpoint).

Validated (dev numbers, exploratory only):

- Dynamics, transition subset compact-23 normalised MAE mean
  steps 1/2/4: challenger 0.425 vs persistence 0.468, damped
  0.463, train-mean 0.631, time-of-day 0.603, **ridge AR 0.418
  (strongest simple baseline, named on dev)**. Relative
  improvement vs ridge AR **−1.5%**, day-clustered 95% CI
  [−5.9%, +3.8%] (10,000 draws, 7 days). Per-horizon
  overall/transition/quiet MAE+RMSE, full-48, feature-wise errors,
  challenger free-running NLL (weighted 0.32–0.33 by horizon) and
  50/80/95% coverage (~0.65/0.85/0.94) in the JSON report.
- Risk vs matched 490-feature LR (same target/partitions, scaler
  train-only): pooled dev mean PR-AUC diff **+0.078**, CI
  [+0.006, +0.148] — but pooled dev is in-sample-train dominated;
  on validation days alone the challenger trails LR at every
  horizon (0.160 vs 0.187 mean PR-AUC, Stages 1–3 report).
  PR-AUC/ROC/precision/recall/F1/FPR/Brier/ECE per horizon and
  per day in the JSON report.
- Onsets (descriptive only, sustained separate, no early-warning
  claim): 213 events, 40 caught before onset at any horizon,
  173 missed; per-horizon recall 0.08/0.05/0.05/0.16 at
  30/60/120/300 s lead with onset false alarms
  0.92/1.45/2.64/21.5 per benign hour. The 300 s recall is bought
  with alarm volume — the ADR-0055 chance-level pattern.
- Preliminary gates vs ADR-0077: dynamics **fail on dev**
  (−1.5% < +5%, CI includes 0); risk pass on pooled dev only
  (caveat above); **sealed INCONCLUSIVE/blocked**; rollout tests
  pass; no-critical-regressions pass on dev (mean F1 0.746 vs LR
  0.684, max ECE 0.078, alarm 0.163 vs LR 0.239, no NaN/inf,
  degraded labelled, p95 rollout 0.283 s ≤ 1 s);
  registry/shadow/rollback not done, blocked by sealed gate.
  Overall: **INCONCLUSIVE_blocked_no_sealed_data**.

Tested: `tests/test_probabilistic_gru_dev_evaluation.py` (6 tests:
forbidden exposed days, sealed-blocked gate logic, onset
definition, undefined-metric honesty, CI determinism, rollout-chunk
equivalence with `Member.rollout_batch`).

Not verified: sealed performance (no data), cross-network
generalisation, calibration beyond dev coverage diagnostics.

## Stage 5 — live pipeline

Implemented/tested/validated/not-verified:
`docs/research/live_pipeline_stage5.md`. Headline: provisional
partial-bin emission with partial-flow aggregation; late events
issue new prediction revisions (IDs + supersedes) without
rewriting issued records; heartbeat/freshness/coverage with
unavailable fields explicit; missing ≠ zero; abstention reasons;
explicit CIDR fail-safe in the live path and `/live/start`;
measured latency on synthetic traffic with the real ensemble
(final-state p50/p95/p99 0.239/0.285/0.302 s, remaining lead
−166 s at 30 s under the 185 s emit lag; provisional
0.215/0.267/0.274 s, lead +45 s at 30 s). 14 new tests; offline
path/schema compatibility preserved.

## Stage 6 — integration

Implemented:

- Registry: separate candidate entry `probabilistic_gru_transition`
  in `models/registry.json` (appended; existing entries and
  champion default verified byte-identical semantically) with host
  contract (24+24), schema hash, config hash, dynamics evidence
  from the Stage 4 report, dev-only metrics (deliberately no
  `mean_test_f1`). Promotion gate extended for this kind:
  host-contract, schema-hash, dynamics-evidence, and
  sealed-evidence checks; gate fails today (no sealed evidence,
  no test metrics) and `promote()` refuses. Shadow/serving adapter
  exists for explicit selection only.
- CLI: `scripts/sentinel_cli.py --model
  {sentinelnet,probabilistic_gru_transition}`, default
  `sentinelnet` (champion, unchanged output); challenger minimal
  inspection output (risk + quantiles, onset separate, intensity,
  abstention, degraded/coverage, clipping, schema hash,
  attributions). `--internal-cidr` explicit option for PCAP/flow
  host features (offline training default labelled).
- Explainability: `src/pipeline/probabilistic_gru_explain.py`
  gradient×input trajectory attribution through the deterministic
  free-running rollout (**not SHAP**), with perturbation check
  (mask top-k vs bottom-k/random-k to train-mean phi). On the
  attack sample (aggregate-only, degraded): challenger risk
  0.008–0.015 across horizons vs champion 0.82–0.84 — recorded
  plainly; top attribution `rst_rate_mean`, perturbation check
  passed (top-5 delta 0.0125 vs bottom-5 ~0, random-5 0.0094).

Tested: `tests/test_probabilistic_gru_integration.py` (7 tests:
registry identity/champion untouched, on-disk champion hashes,
gate blocks promotion, broken host/schema/dynamics gate
rejections, attribution method + perturbation reporting, CLI
default vs explicit, champion sample regression). **Full suite:
209 passed.**

Not verified: shadow period, rollback of the challenger (nothing
to roll back — never promoted), HTTP API challenger route (CLI +
registry adapter only), sealed anything.

## Bottom line

The challenger is integrated as a candidate with honest dev
evidence: dynamics lose to ridge AR on dev, pooled-dev risk is
in-sample dominated with validation trailing LR, onsets remain
chance-pattern, and promotion is blocked until a sealed partition
exists under the ADR-0077 addendum. Champion keeps serving.
