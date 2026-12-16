# SentinelGraph analyst guide

How to read a forecast without over-claiming what it says. You need a
`viewer` key (or the local demo). Operating the service is the
[operator guide](operator-guide.md); model changes are the
[admin guide](admin-guide.md).

## What the model actually claims

SentinelGraph forecasts **sustained attack risk**: given the last ten
30-second network states (5 minutes), how likely is attack traffic to be
present 30/60/120/300 seconds ahead, and how intense?

- **Not early warning.** On the held-out test split the champion caught
  **0 of 5 attack onsets** at threshold. It is good at recognising that
  an attack regime is underway and likely to persist; it has not proven
  it can warn before an attack starts. (The API field is still named
  `early_warning` for compatibility — read it as "alert status", not as
  a claim.) Do not brief it as advance warning of new attacks.
- **Not portable as-is.** The operating point did not transfer
  cross-dataset (ADR-0029: zero-shot F1 0.27–0.35, FPR 17–27% on
  CIC-IDS2017). On a new network, treat outputs as uncalibrated until
  local labelled data says otherwise.
- **Not an attack classifier.** Attack type is not predicted. MITRE
  output abstains (below).
- Champion test numbers, for context (CSE-CIC-IDS2018, chronological
  split, validation FPR ≤ 5% thresholds): mean F1 0.707, ROC-AUC 0.832,
  quiet-day F1 0.213, ECE 0.143, 16 alert episodes (4 false). Per-day
  performance varies enormously — botnet day F1 0.966, quiet days
  0.195–0.232 — so a single headline number will mislead you on quiet
  traffic, which is most traffic.

## Anatomy of a forecast

`POST /forecast` (or `GET /live/forecast`) returns:

| Field | Meaning |
|---|---|
| `forecast_horizons` | Risk score per horizon: `30s_ahead`, `60s_ahead`, `120s_ahead`, `300s_ahead`. |
| `thresholds_by_horizon` | The alert threshold for each horizon (champion: 0.388 / 0.403 / 0.433 / 0.452). Compare each horizon to its own threshold. |
| `early_warning.status` | Alert status derived from the **30s horizon only** (below). |
| `predicted_intensity`, `intensity_by_horizon` | Predicted attack intensity per horizon (below). |
| `top_attributions`, `attributions_by_horizon` | Top-5 driving features per horizon (below). |
| `mitre_attack` | Candidate + abstention (below). Never an assignment today. |
| `model` | Name, version, ensemble members, `degraded` flag + reason, latency. Always check this first. |
| `current_state_summary` | Total packets/bytes and packet rate of the most recent state, for a sanity check against your own telemetry. |

### Horizons and thresholds

Each horizon is a separate prediction about a future 30-second bin.
Risk rising across horizons (30s below threshold, 300s above) means the
model sees a regime building; risk high at 30s and falling by 300s
means a regime it expects to decay. Neither pattern is an onset
prediction — remember 0/5.

Thresholds were selected on validation days under an **alert-budget
policy: validation FPR ≤ 5%**. That is how the operating point was
chosen, not a promise about your false-positive rate; realised test FPR
is reported in the registry, never guaranteed. If your traffic mix
differs from validation, expect the realised alert rate to differ, and
treat sustained drift as a regime-shift signal to investigate (admin
guide), not something to silently re-tune away.

### Alert status

Derived from the 30s risk `r` against the 30s threshold `t` (0.388 for
the champion):

- `NORMAL` — `r < t`
- `WATCH` — `r ≥ t`
- `ELEVATED` — `r ≥ max(0.5, t)`
- `CRITICAL` — `r ≥ max(0.85, t)`

So `WATCH` is the threshold crossing; `ELEVATED`/`CRITICAL` are fixed
confidence bands above it, not separate models. A `WATCH` at 0.39 and a
`CRITICAL` at 0.9 are very different situations — quote the risk and
threshold, not just the label.

### Intensity

`intensity_by_horizon` predicts the share of flows labelled attack in
the target bin (0–1), i.e. how much of the traffic the attack makes up,
not how damaging it is. Use it to prioritise: high risk + high intensity
is a loud, broad regime; high risk + low intensity is a quiet one —
exactly the case where this model is weakest (quiet-day F1 0.213), so
corroborate with IDS/SIEM evidence before acting or dismissing.

### Attributions

Top-5 features per horizon by gradient×input magnitude, averaged over
the 5 ensemble members, each with its `current_value`. Read them as
"these inputs moved the score most", with three cautions:

- They are **unsigned magnitudes** — they do not say whether a feature
  pushed risk up or down. Check `current_value` against what normal
  looks like for that feature.
- They are **not causal** and not evidence of attacker behaviour; a
  feature can dominate because it is unusual, including for benign
  reasons (backup job, scan by your own tooling, capture problems).
- Host-stream features are prefixed `host_`. In degraded mode the host
  stream is imputed, so host attributions reflect the imputation, not
  your network — discount them entirely when `degraded` is true.

## Degraded mode

`model.degraded: true` means the request had no host stream: it was
train-mean imputed with coverage mask 0, and the forecast ran
aggregate-only. This is labelled, never silent, and it is a weaker
forecast — the host stream carries much of the quiet-day signal.
Aggregate-only sources (CIC CSV without packets, a bare `/forecast`
sequence) are always degraded. If live forecasts turn degraded, that is
an ingestion fault to raise with the operator, not a new normal.

## MITRE: candidate + abstention

`mitre_attack.status` is `"abstained"` and `tactic` is `"Unassigned"` —
always, in the current build. The family classifier recognises training
families but had zero per-family precision on unseen test families
(ADR-0014), so technique assignment is disabled rather than guessed.
What you may see:

- `family_candidate` + `confidence` — the classifier's best guess, shown
  for context. Even above the 0.95 abstention threshold it is **not** an
  assignment.
- `candidate_mapping` — what that family *would* map to, if assignment
  were enabled. Do not put this in a ticket as the technique.
- `evidence` — the top attribution feature names behind the candidate.

Brief it as: "family candidate X at confidence Y, MITRE assignment
abstained — no proven precision on unseen families." Anything stronger
is inventing evidence.

## Alert episodes, not alert counts

Consecutive alerting windows are one episode, not many incidents. The
champion produced 16 alert episodes on the test split (4 false) at the
30s horizon — that episode count, not the raw number of alerting
30-second windows, is the workload-relevant figure. Operationally:
group contiguous `WATCH`+ windows into an episode, track its peak risk,
duration, and intensity, and close it when risk falls back below
threshold. A single long episode during a known attack is the model
working as designed (sustained risk); repeated short false episodes on
quiet traffic are the failure mode to report.

## Calibration caveats

Risk scores are raw ensemble probabilities with **ECE ≈ 0.14** on test
(per-regime: quiet days ~0.11–0.18, loud day up to ~0.21). The model
under-predicts everywhere on test (mean predicted 0.07–0.12 vs
prevalence 0.24–0.28 on quiet days), because miscalibration here is
prevalence/regime shift, not a monotone distortion. Recalibrators
(temperature/Platt/isotonic fitted on validation) were tested under
predeclared criteria and **rejected** (ADR-0028) — they encode
validation prevalence and hurt under test prevalence.

Practical consequences:

- Do not read 0.4 as "40% chance". Read it as "above the 0.388
  threshold chosen under the validation alert budget", and compare
  scores against thresholds and against recent scores on the same
  network.
- Ranking is more trustworthy than the absolute value (ROC-AUC 0.832).
- Honest calibration needs labelled data from your deployment regime;
  until then, say so in anything you brief.

## A sane triage loop

1. Check `model.version` and `model.degraded` before interpreting
   anything. Degraded → weaker claim, tell the operator.
2. Read all four horizons against their own thresholds; note the shape
   (building / sustained / decaying), not just the status label.
3. Check intensity and the top attributions' current values against
   your own telemetry (is this a known job, a scan, a capture gap?).
4. Corroborate with IDS/SIEM: SentinelGraph forecasts regime risk; your
   IDS owns detection and attribution of actual attacks.
5. Log the episode (start, peak risk, horizons, intensity, degraded?,
   corroborating evidence, outcome). Forecast audit entries are already
   written per tenant under `logs/<tenant_id>/forecast_audit.jsonl`
   (input hash + outcome, never raw traffic) — reference them rather
   than pasting raw sequences around.
6. Never brief onset/early-warning, a MITRE technique, or a guaranteed
   false-positive rate. The honest sentence is: "sustained attack risk
   is elevated for the next N minutes, based on the current regime;
   onsets are not proven, MITRE assignment abstained."
