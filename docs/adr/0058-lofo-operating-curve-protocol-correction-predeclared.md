# ADR-0058: Protocol correction + decisive V6-shrunk LOFO operating-curve run — predeclared

Date: 2026-12-22
Status: Accepted (predeclared before run; results in ADR-0059)
Basis: external analysis adopted by owner 2026-12-22;
ADR-0056/0057 LOFO results, `reports/lofo_detached_v6.json`.

## Protocol correction (not a goalpost move)

The LOFO go/no-go bar "mean F1 >= 0.73" (ADR-0056/0057) was a
test-surface number, chosen against a test ordering that LOFO
shows is noise: world model v2 vs SentinelNet is 0.479 vs 0.476
on LOFO, versus 0.732 vs 0.707 on test. The 0.025 test gap was
noise-fit; any champion selection on those 3 test days was
arbitrary. 0.73 is therefore not a valid go/no-go bar for
unseen-family generalisation and is replaced, as a protocol
correction, by the bar below. It is not "moved" to make a
result pass; the replacement is stricter where it matters
(worst family, alarm budget, CI).

## Recorded findings carried into this run

- **Swamping closed.** V2's tension was loss swamping (median
  2.94, max 22x) with healthy KL (1.59 at k=10): dynamics was
  drowned, not broken. V4's 42.6->767.9 is prior-variance
  collapse, a v4 training bug, not a fundamental limit.
- **Test ordering was noise** (above). Historical test gaps of
  this size sit inside day-level CIs; three days cannot
  resolve them.
- **V6 is mechanically correct, substantively a regularizer.**
  Stopgrad unit-tested, dynamics PASS against controls, but
  zero E_read -> F1 0.000 and zero dynamics -> 0.465 vs 0.499
  full: divergence contributes +0.034. The world model is a
  regularizer on a family memorizer, not a forecaster.
- **The wall is one family.** Per-fold LOFO ROC by family:
  brute-force 0.80-0.95 and DoS 0.94-0.95 transfer in every
  model; only unseen DDoS inverts (0.33-0.46), i.e.
  confidently anti-correlated family fingerprinting, not weak
  generalisation. V6-shrunk (E_read 32, dropout 0.3) already
  un-inverts DDoS to ROC 0.545 by shrinkage toward
  persistence = less family memorization. DDoS fold:
  n_held 2124, prevalence_h1 0.121 (~257 positives), so
  0.545 vs 0.5 still needs a CI before it is a result.
- **Blend dropped as a candidate.** Blend ahead on test but
  not LOFO = blend weights fit validation = overfit artifact.
  Noted as such; not carried as a promotion candidate.
- **Test result re-reported, not claimed.** V6 final 0.708
  mean-horizons F1 at 59.5% alarm rate is "always on";
  3/5 onsets at that rate is the base rate (chance caveat
  ADR-0055). Re-report as operating curve (below). CI
  [0.620, 0.878] already puts 0.708 vs 0.707 inside noise.
- **DANN is not run now.** V6-shrunk already does what DANN
  was supposed to do by an understood mechanism, so DANN's
  delta would be confounded; and inside a LOFO fold the
  adversarial discriminator sees only the two training
  families, so invariance to the held-out family would be
  indirect and unattributable.

## Predeclared run

Candidate: **V6-shrunk** (existing LOFO checkpoints/scores,
3 seeds per fold, ensemble per fold). Threshold rule:
train-only alarm-rate quantile from fold-train scores
(pooled across horizons, as ADR-0056), evaluated as
operating curves per fold at **1%, 5%, 10% alarm rate**:
h1 F1 and onset recall at each rate, per-fold onset AUC
(score ranking of onset windows), per-fold ROC, DDoS-fold
ROC bootstrap CI (window bootstrap and day-level where
days allow) with positive count. Determinism fixed and
verified before the run (seed everything; two identical
short runs must produce identical metrics; any remaining
nondeterminism documented honestly).

Also re-report the spent test result (V6 final, base) as an
operating curve: F1 and onset recall at 1/5/10% train-only
alarm rate, day-level bootstrap CI at each rate. Reporting
only; no new test tuning, no selection on test.

## Predeclared decision rule

- **PASS:** LOFO mean h1 F1 > 0.5 at alarm rate <= 5% AND
  DDoS-fold h1 F1 > 0.5 at the same rate AND DDoS ROC CI
  excluding 0.5. -> bar met, DANN never runs; write results
  ADR and go to operating curve on test (already in scope).
- **FAIL with ROC still > 0.5** (CI excluding 0.5):
  calibration/threshold only; iterate threshold rule, not
  model. DANN still does not run.
- **FAIL with ROC collapsed or CI overlapping 0.5:** DDoS
  0.545 was noise. Then DANN, pre-registered separately:
  GRL on E_dyn only, family label adversarial, fixed weight
  schedule, per-fold training, stop rule = DDoS-fold ROC CI
  must exclude 0.5, otherwise the answer is no and the
  negative result is written. Determinism fix precedes DANN.

No promotion in this run regardless of outcome; promotion
remains the owner's final decision after all model tests.
Sustained-risk language only; onset numbers reported plainly
with alarm rate, never as early warning.
