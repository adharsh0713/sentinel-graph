# ADR-0067: Stage progression forecast (W2) — results

Date: 2026-12-23
Status: Accepted (negative result recorded; no model change, no
promotion, no API/frontend change). Method predeclared in
ADR-0066 before any run; test days (28 Feb, 1 Mar, 2 Mar) sealed
throughout. Report: `reports/stage_progression.json`.

## What ran

Weak episode-phase stage labels (ADR-0066 bounds 2/10/30/100
elapsed 30 s steps; proxies, not MITRE ground truth), scored
only where t+k is an attack state. Leave-one-family-out over
brute_force / dos / ddos / web (7 train+validation days; ddos
host block train-mean imputed, mask 0). Per fold, E_dyn is the
v4 RSSM dynamics trained dynamics-only for 15 fixed epochs on
the other three families (labels never enter E_dyn); ordinal
CORAL head (3 seeds, mean probability) on detached rollout
latents z_{t+k} plus log k, abstention at confidence < 0.40.
E_dyn was feasible: first-fold epoch 0 took 16.1 s
(16.1 x 15 = 242 s < 900 s budget), so the equivalent-features
fallback was not used and there is no deviation. Dynamics loss
fell in every fold (e.g. brute_force fold 1.406 -> 0.876).

Interruption note: the first attempt (and a full rerun) were
killed by VM restart drains; the original script persisted
nothing until the final report and cached E_dyn weights in
/tmp, which restarts wipe, so all fold work was lost each time.
Fix: per-fold checkpoints as
`reports/stage_progression_checkpoint_*.json` (script-hash
invalidated, removed after successful assembly), a `--families`
flag to run one fold per invocation, and atomic report write.
Fold wall times: brute_force 4m13s, dos 4m35s, ddos 3m47s,
web 3m37s. (`runtime_seconds` in the report is final assembly
time only, because folds ran as checkpointed chunks.)

## Results

Forced-choice stage accuracy, model / persistence / +1 /
family-agnostic base rate (base stage Command and Control in
every fold). n = scored windows (attack at t+k).

| Family | k | n | Model | Persist | +1 | Base | Prog AUC |
|---|---:|---:|---:|---:|---:|---:|---:|
| brute_force | 1 | 380 | 0.226 | 0.979 | 0.489 | 0.368 | 0.775 |
| brute_force | 2 | 380 | 0.232 | 0.958 | 0.505 | 0.368 | 0.787 |
| brute_force | 4 | 380 | 0.237 | 0.916 | 0.537 | 0.368 | 0.801 |
| brute_force | 10 | 380 | 0.266 | 0.800 | 0.611 | 0.368 | 0.848 |
| dos | 1 | 211 | 0.308 | 0.953 | 0.047 | 0.559 | 0.656 |
| dos | 2 | 211 | 0.284 | 0.905 | 0.095 | 0.559 | 0.665 |
| dos | 4 | 213 | 0.249 | 0.812 | 0.188 | 0.554 | 0.713 |
| dos | 10 | 219 | 0.041 | 0.598 | 0.374 | 0.539 | 0.878 |
| ddos | 1 | 257 | 0.171 | 0.922 | 0.160 | 0.455 | 0.677 |
| ddos | 2 | 258 | 0.167 | 0.884 | 0.194 | 0.457 | 0.647 |
| ddos | 4 | 260 | 0.169 | 0.819 | 0.269 | 0.462 | 0.646 |
| ddos | 10 | 266 | 0.451 | 0.583 | 0.436 | 0.474 | 0.817 |
| web | 1 | 325 | 0.065 | 0.422 | 0.135 | 0.480 | 0.861 |
| web | 2 | 325 | 0.065 | 0.822 | 0.271 | 0.480 | 0.895 |
| web | 4 | 325 | 0.065 | 0.735 | 0.302 | 0.480 | 0.852 |
| web | 10 | 325 | 0.314 | 0.505 | 0.345 | 0.480 | 0.708 |
| pooled | 1 | 1173 | 0.184 | 0.807 | 0.240 | 0.453 | 0.715 |
| pooled | 2 | 1174 | 0.181 | 0.894 | 0.298 | 0.453 | 0.716 |
| pooled | 4 | 1178 | 0.177 | 0.826 | 0.350 | 0.453 | 0.722 |
| pooled | 10 | 1190 | 0.279 | 0.634 | 0.455 | 0.454 | 0.778 |

Model minus persistence at k >= 2, episode-cluster bootstrap
(2000 reps, percentile 95% CI); per-day differences in the
report are negative on every day of every family:

| Family | Episodes | Diff | 95% CI |
|---|---:|---:|---|
| brute_force | 2 (1 day, fragile) | -0.646 | [-0.859, -0.420] |
| dos | 7 | -0.580 | [-0.615, -0.477] |
| ddos | 4 | -0.496 | [-0.545, -0.347] |
| web | 11 | -0.539 | [-0.584, -0.418] |
| pooled, day-cluster (7 days) | — | -0.572 | [-0.616, -0.511] |

Monotonicity violations (any adjacent predicted-stage decrease
across k = 1, 2, 4, 10; windows with t+10 attack): pooled
77/1190 = 6.47%, above the 5% bar. Per family: brute_force
4.21% (16/380), dos 1.37% (3/219), ddos 14.66% (39/266),
web 5.85% (19/325).

Abstention does not rescue it: pooled coverage at confidence
>= 0.40 is 0.68–0.76 with selective accuracy 0.20–0.29, barely
above forced-choice; the head is confidently wrong on unseen
families (web k=1: coverage 0.969, selective accuracy 0.067 —
it predicts only Reconnaissance/Initial Access while the true
weak stage is mostly Command and Control/Exfiltration).

## Decision (ADR-0066 rule)

Validated progression forecast required BOTH k >= 2 beating
persistence CI-excluding-zero on >= 2 families AND pooled
violations <= 5%. Neither holds: 0/4 families pass (every CI
excludes zero in the wrong direction) and violations are
6.47%. **Consistency-only framing retained** (ADR-0062/0063):
progression is a diagnostic, MITRE output stays candidate +
abstention, no stage-accuracy claim ships.

## Reading, plainly

Two effects stack. First, the bar is near a ceiling by
construction: weak stage is elapsed episode phase with wide
bands (up to 100 steps), so at k = 2 the true stage almost
never changes and label-aware persistence scores 0.82–0.96;
even +1 and the base rate sit far below it. Second, the model
is not merely below that ceiling, it is below the base rate at
every pooled horizon (0.18 vs 0.45 at k = 2): the rollout
latent encodes which family the traffic resembles far more
than how long its episode has run, so a CORAL head fitted on
three families systematically misplaces the fourth (web read
as early-episode, brute_force/dos/ddos pushed toward
Exfiltration with ~0.8–0.9 confidence). Progression AUC
(0.65–0.90) shows within-family ranking signal for "stage
advances by k", but ranking is not calibrated stage placement
and does not transfer as accuracy. This is a proven bound for
this label definition and representation, not a tuning miss:
no threshold, seed, or checkpoint was selected on held folds,
and re-running variants until one passes would be the
multiple-testing failure ADR-0055 already disclosed.

What would change the answer is different evidence, not more
of this: true stage telemetry (none exists locally, ADR-0066),
or labels tied to observable behaviour rather than elapsed
time. Until then stage progression stays a consistency
diagnostic and early warning remains undemonstrated
(ADR-0055).
