# SentinelGraph — the sustained-risk forecasting layer beside your IDS/SIEM

Your IDS tells you that you are under attack. Your SIEM correlates what
already happened. SentinelGraph answers the next question: given the last
five minutes of network state, how likely is attack activity to be present
over the next 30–300 seconds, how intense, and what evidence drives that
estimate — with an audit trail for every alert, so operators can prioritise
and prepare instead of reacting window by window.

## How it works

- **Inputs:** 10 consecutive 30-second network states — flow aggregates plus
  host/packet behaviour (new hosts and edges, fan-in/fan-out, port entropy,
  coverage). Live ingestion from packet, Zeek, or CIC flow sources; if the
  host stream is missing, output is labelled degraded, never silently weaker.
- **Model:** SentinelNet, a dual-stream delta-attention GRU ensemble
  (5 members), promoted through a gated registry with shadow evaluation and
  audited rollback. One champion in production; challengers must earn
  promotion.
- **Outputs:** per-horizon risk vs an explicit alert-budget threshold,
  intensity, drivers and change vs the previous window, model version and
  provenance, per-tenant audit log. MITRE mapping is candidate-plus-
  abstention — it says "unassigned" rather than guessing.
- **Platform:** multi-tenancy with RBAC (viewer/operator/admin), per-tenant
  API keys, rate limits and quotas, TLS, health/monitoring endpoints with
  drift and degraded-mode alerts, backup/restore. Self-hosted deployment
  package (Docker/systemd) with fail-closed production config.

## Evidence, with the protocol attached

Evaluated on CSE-CIC-IDS2018 (all 10 days, timestamp-corrected),
chronological day-level 5/2/3 split, thresholds set on validation under a
5% false-positive alert budget:

| Test result (held-out) | Value |
|---|---|
| F1 (mean over 30–300 s horizons) | 0.707 |
| ROC-AUC / PR-AUC | 0.832 / 0.833 |
| Realised FPR | 1.1% (mean) |
| Alert episodes | 16, of which 4 false |
| Per-day F1 (30 s) | 0.232 / 0.195 quiet days, 0.966 loud botnet day |

We report per-day results, a persistence baseline, and the onset subset
because sustained attacks make headline F1 easy to inflate (copying the
last window scores ≈0.99). Full detail: `docs/model-card.md`.

## Limitations, on the same page as the pitch

- **Not early warning.** Attack onsets caught at or before onset: **0 of 5**
  in test. This is sustained-risk forecasting beside your IDS/SIEM, not a
  prediction that an attack is about to start, and not a replacement for
  detection or prevention.
- **Quiet attacks are hard.** Quiet-day F1 is 0.213; the headline number is
  carried by loud attack days.
- **Your network needs local calibration.** Zero-shot transfer to a
  different dataset failed its operating point (FPR 17–27% vs a 5% budget).
  A pilot therefore starts in shadow mode, collects labelled local data,
  and sets thresholds/calibration under a declared protocol before alerts
  go operational.
- **Scores, not calibrated probabilities.** Calibration error is ~0.14 and
  regime-dependent until recalibrated on deployment-regime labels.
- Attack family is not predicted; MITRE output abstains when evidence is
  insufficient.

## Why teams consider it

- A forecasting view your IDS/SIEM does not provide, without pretending to
  replace either.
- Evaluation discipline you can audit: locked protocol, predeclared
  criteria, negative results published in ADRs, claims tied to a model card.
- Operational honesty built in: degraded mode labelled, drift alerting,
  gated model promotion, rollback, per-tenant audit trails.

## Pilot shape

1. Shadow deployment beside your existing stack (self-hosted package).
2. Labelled local data period; thresholds and calibration set under a
   declared protocol against an agreed alert budget.
3. Go/no-go on operational alerts based on your data, with the model card's
   limits acknowledged in writing.

Pricing: __________ (owner to complete — see
`docs/pricing-packaging-draft.md`; no price is quoted until decided).
Contact: __________.
