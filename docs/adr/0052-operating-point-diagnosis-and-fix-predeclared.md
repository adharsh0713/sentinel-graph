# ADR-0052: Why readout recovery and blend failed — diagnosis, and predeclared operating-point fix

Date: 2026-12-22
Status: Accepted (diagnosis + predeclared fix; test evaluation of the fix
has not been run at time of writing; no promotion)

## Diagnosis (evidence, from cached ensemble scores)

The failure is threshold transfer, in the opposite direction to the
usual story. Validation does not merely differ from test; it is
inverted:

- Prevalence: validation 0.150 (22 Feb 0.120, 23 Feb 0.179) vs test
  0.386 (28 Feb 0.238, 1 Mar 0.277, 2 Mar 0.665).
- Validation benign windows score *higher* than test benign windows,
  and validation attack windows score *lower* than test attack
  windows. H1 score quantiles (neg q50/q95, pos q50):
  - GRU+host: val neg 0.388/0.892, pos 0.499; test neg 0.187/0.887,
    pos 0.948.
  - World model v5: val neg 0.038/0.752, pos 0.123; test neg
    0.011/0.280, pos 0.664.
  - Equal blend: val neg 0.323/0.736, pos 0.408; test neg
    0.197/0.597, pos 0.824.
- The locked rule (max validation recall s.t. validation FPR <= 5%)
  therefore sets thresholds near the top of the validation benign
  distribution: GRU+host 0.89-0.90, SentinelNet 0.79-0.81, v5
  0.57-0.75, equal blend 0.68-0.74. On test these land far above
  the operating point the ranking supports: test precision
  0.95-0.97 for v5/blend with recall 0.20-0.59, test FPR
  0.007-0.027 — the 5% budget is not even spent. F1 collapses
  through recall, not false alarms. Diagnostic oracle thresholds
  (test-chosen, reported only to size the gap, never used):
  blend ~0.49-0.50 vs chosen 0.68-0.74, F1 gap 0.682 -> ~0.80;
  v5 ~0.06-0.13 vs chosen 0.57-0.75, F1 gap 0.482 -> ~0.75.
  GRU+host is hurt least (oracle gap 0.757 -> ~0.79) because its
  validation benign tail happens to sit closest to its test tail.
- Ranking transfers, operating points do not: val ROC 0.57-0.66 vs
  test ROC 0.83-0.92 for every model. Any quantity *selected* on
  validation inherits the inversion: thresholds (ADR-0020), readout
  checkpoints (v4/v5), blend weights (ADR-0051: validation PR
  maximisation put all weight on v5, the member whose validation
  ranking is best precisely because its scores are most
  regime-specific). Seed variance is not the driver: v5 per-seed F1
  sd was 0.059, uniformly mediocre.
- Episodes explode for v5/blend despite high thresholds because
  scores cross the threshold in many short runs on test days
  (171/95 episodes, only 9 false for v5): fragmentation, not
  false-alarm volume.

Conclusion: the models' rankings are sound; the validation-selected
operating point is the broken component. Retraining readouts or
reweighting blends on the same validation days cannot fix a
selection signal that is inverted. Joint training (v2) looked
better only because its score scale happened to transfer less
badly, not because its ranking is better (test ROC 0.89 vs blend
0.914).

## Predeclared fix (new operating-point protocol, declared before evaluation)

This changes the operating-point protocol; old-protocol numbers are
reported alongside everywhere. Model training, splits, seeds, and
member scores are unchanged (cached ensemble scores; v5 per-seed
scores for spread). No quantity below is chosen on test.

1. **Fixed threshold 0.5, all horizons, all models.** Scores are
   probabilities; 0.5 is the regime-independent operating point
   under symmetric alert/miss cost, declared from operational
   semantics, not fitted to any split. This removes the inverted
   validation signal from threshold selection entirely.
2. **Equal blend weights, predeclared.** No validation weight
   selection. Primary blend: GRU+host + SentinelNet + world model
   v5 (same members as ADR-0050, isolating the operating-point
   change). Secondary, labelled exploratory: same with v2 replacing
   v5.
3. **Episode merging:** alert runs separated by <= 3 windows (90 s)
   count as one episode for the headline count; raw episode count
   also reported. Alert mask, F1, and onsets are unchanged by
   merging; this addresses fragmentation only.
4. Same fixed-threshold rule applied to every comparator
   (GRU+host, SentinelNet, v2, v4, v5, blends) for fairness.

## Success bars (predeclared)

- Primary blend: mean F1 >= 0.757 (best member, old protocol) and
  merged episodes <= 42 and onsets >= 1/5.
- V5 alone (readout recovery under new rule): F1 >= 0.707 and
  merged episodes <= 61.
- Dynamics: unchanged by construction (scores only); v5 dynamics
  PASS retained.
- If bars fail, report plainly; no further silent iteration in
  this round. Promotion remains the owner's decision.

## Alternatives considered and rejected, with reasons

- Stricter validation FPR cap: raises thresholds further; diagnosis
  shows thresholds are already too high. Wrong direction.
- Train/pooled thresholds: member train scores are in-sample for
  models trained on train days; thresholds would be biased without
  cross-fitting retraining. Not in this round.
- Rolling-quantile adaptation: tried, made things worse (ADR-0020).
- Recalibration (temperature/Platt/isotonic): failed predeclared
  criteria earlier; also fitted on the same inverted validation.
- Joint dynamics+risk retraining (v6): addresses a training
  tension, but diagnosis shows ranking is not the binding
  constraint; deferred unless operating-point fix fails.
