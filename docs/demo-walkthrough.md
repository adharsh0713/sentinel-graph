# Demo Walkthrough — SentinelGraph

A ~15-minute scripted demo using the held-out samples in `samples/`. It
shows sustained-risk forecasting beside an IDS/SIEM, the evidence and audit
trail per forecast, and — deliberately — the failure cases. Read the
expected-output caveat before presenting; it is part of the demo's honesty,
not a footnote.

## Before you start

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-lock.txt
npm --prefix frontend install && npm --prefix frontend run build
python src/api/server.py 8080
# open http://localhost:8080/app/
```

- No dataset download needed. With no tenants/token configured the console
  is in explicitly labelled local demo mode (localhost only).
- Confirm the champion chip reads SentinelNet `sentinelnet-ens5-v1`.
- Actual champion outputs for the four samples were recorded 2026-12-16
  (table below, manifest `champion_*` fields); present those as the
  expected live output.

## Expected-output caveat (read this)

`samples/dashboard_demo_manifest.json` records, for each sample, the true
labels and the predictions/thresholds **of the model that selected the
samples** (validation thresholds 0.572/0.662/0.564/0.615). The current
champion uses different thresholds (0.388/0.403/0.433/0.452) and the samples
are aggregate-only (10×24), so under the champion they run in **labelled
degraded mode** (host stream imputed). Therefore:

- The manifest's TP/TN/FP/FN labels are provenance: they tell you the true
  held-out label and how the selecting model classified each sequence.
- Champion outputs recorded 2026-12-16 (degraded mode) are in the table
  below. One sample's live classification differs from its manifest
  label: the selecting model's FP scores TN under the champion. Say so
  and use it to explain degraded mode and threshold policy — do not
  quietly swap samples.

## The four samples (manifest record)

Selection basis: held-out test set, chosen by true 30 s target and the
selecting model's validation 30 s threshold. Each CSV is 10 states × 24
aggregate features.

| Sample | Source day (test) | True label | Manifest risk 30/60/120/300 s (class) | Champion risk 30/60/120/300 s (class, degraded) |
|---|---|---|---|---|
| `dashboard_benign_true_negative.csv` | Thu 1 Mar 2018, seq 1115 | benign | 0.214 / 0.192 / 0.188 / 0.247 (TN) | 0.058 / 0.043 / 0.065 / 0.125 (TN, NORMAL) |
| `dashboard_attack_true_positive.csv` | Fri 2 Mar 2018, seq 245 | attack | 0.652 / 0.742 / 0.668 / 0.713 (TP) | 0.837 / 0.845 / 0.837 / 0.815 (TP, ELEVATED) |
| `dashboard_attack_false_negative.csv` | Thu 1 Mar 2018, seq 717 | attack | 0.242 / 0.246 / 0.234 / 0.300 (FN) | 0.067 / 0.053 / 0.070 / 0.117 (FN, NORMAL) |
| `dashboard_benign_false_positive.csv` | Wed 28 Feb 2018, seq 891 | benign | 0.649 / 0.721 / 0.657 / 0.703 (FP) | 0.148 / 0.134 / 0.163 / 0.224 (TN, NORMAL) |

Champion thresholds 0.388/0.403/0.433/0.452; MITRE Unassigned on all
four. Recorded 2026-12-16 via ChampionEngine aggregate-only predict.

True intensity is 0 for the benign samples; for the attack samples it is
0.42/0.20/0.41/0.41 (TP) and 0.64/0.74/0.82/0.70 (FN) across horizons —
note the FN is a high-intensity attack the selecting model scored low,
which is the quiet-day weakness in miniature.

## Script

### 1. Frame it (1 min)

"Your IDS tells you that you are under attack. SentinelGraph sits beside
it and estimates, from the last five minutes of network state, the risk
that attack activity is present over the next 30 to 300 seconds — with the
evidence for each forecast and an audit trail. It is sustained-risk
forecasting: we will show you exactly where it does and does not work,
including attack onsets, which it does not catch early (0 of 5 in test)."

### 2. Benign true negative (2 min)

Upload `samples/dashboard_benign_true_negative.csv`. Point out: per-horizon
risk vs threshold, intensity near zero, drivers/attributions, change vs
previous window, provenance (model version, degraded label because the
sample is aggregate-only), and the audit-log entry. State the true label:
benign on held-out 1 Mar data.

### 3. Attack true positive (3 min)

Upload `samples/dashboard_attack_true_positive.csv` (2 Mar botnet day).
Risk above threshold across horizons; walk the drivers and explain what
changed vs the benign case. Make the sustained-risk point explicitly:
this is risk during an ongoing/sustained attack regime, the setting where
the model is strongest (2 Mar h1 F1 0.966) — not a prediction made before
the attack began.

### 4. The failure cases (4 min) — do not skip

- False negative (`dashboard_attack_false_negative.csv`, 1 Mar
  infiltration): true attack, high intensity, low scores. Explain quiet
  attacks: per-day h1 F1 0.232 (28 Feb) and 0.195 (1 Mar) vs 0.966 on the
  loud day; host-stream coverage is part of the story, which is why live
  deployment needs both streams and why degraded mode is labelled.
- False positive case (`dashboard_benign_false_positive.csv`, 28 Feb):
  benign traffic the selecting model scored high (0.649); the champion
  scores it 0.148, below threshold — say so plainly, then explain the
  alert-budget policy: thresholds cap
  validation FPR at 5%; realised test FPR was 1.1% mean, with 16 alert
  episodes of which 4 were false. On an unlike network, zero-shot FPR blew
  up to 27% (CIC-IDS2017, ADR-0029) — which is why a pilot starts in shadow
  mode with local labelled data.

### 5. Evaluation view (3 min)

Show the locked protocol: day-level chronological split on
timestamp-corrected data, persistence baseline (F1 ≈ 0.99 on sustained
attacks — why headline F1 alone proves little), per-day results, onset
subset 0/5, calibration ECE ~0.14 with per-regime limits, and the
challenger decision matrix behind the champion choice. MITRE output is
candidate-plus-abstention; show an abstention if one appears.

### 6. Operations, briefly (2 min)

Models view: registry with hashes and caveats, gated promotion, shadow
scoring, rollback. Mention tenancy/RBAC/TLS and monitoring
(`/health/ready`, `/ops/metrics`, drift/degraded alerts) exist and are
covered in `docs/deployment.md`; do not claim a hosted service exists —
go-live target/domain/tenants are owner decisions.

## Questions you should expect, with honest answers

- "How much warning do we get?" — None proven for onsets: 0/5 caught at or
  before onset. Value is sustained-risk prioritisation during and around
  attack activity, beside your IDS/SIEM.
- "Will it work on our network?" — Not zero-shot; that failed cross-dataset
  (ADR-0029). Pilot = shadow mode, collect labelled local data, re-set
  thresholds/calibration under a declared protocol.
- "Are the probabilities calibrated?" — Raw scores, ECE ~0.14,
  regime-dependent (ADR-0028); recalibration needs deployment-regime labels.
- "What if we only have flow aggregates?" — Degraded mode, labelled;
  expect weaker quiet-attack signal. Host stream needs packet/Zeek/CIC
  ingestion with capture access on your network.

## After the demo

- Re-record champion outputs if the champion changes; note any
  discrepancy vs the manifest labels in this file.
- Log questions you could not answer as issues; do not improvise claims.
