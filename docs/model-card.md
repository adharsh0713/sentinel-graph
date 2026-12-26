# Model Card — SentinelNet `sentinelnet-ens5-v1`

| Field | Value |
|---|---|
| Model | SentinelNet dual-stream delta-attention GRU, −onset-weight variant, 5-seed ensemble |
| Version | `sentinelnet-ens5-v1` (champion since 2026-12-16) |
| Artifact | `models/champion/` — `manifest.json` plus five member files (seeds 42, 1, 7, 123, 2024), SHA-256 recorded per member in the manifest |
| Decisions | ADR-0026 (formulation), ADR-0031 (promotion); limits in ADR-0028, ADR-0029 |
| Task | Estimate, for each of the next 30 / 60 / 120 / 300 s windows, the probability that attack activity is present, plus an attack-intensity estimate |
| Rollback | `SENTINEL_MODEL=lstm` serves the retained LSTM-10, or one audited registry rollback (`POST /registry/rollback`) |

> **Claims discipline.** This is a **sustained-risk forecasting** model. It
> estimates whether attack activity present in, or emerging from, recent
> network state is likely to be present over the next 30–300 s. It is
> **not** proven early warning of attack onset (0/5 onsets caught, below),
> and it does **not** generalise zero-shot to a new network or dataset
> (ADR-0029). Any description that implies either is incorrect.

## Architecture and input contract

- Input: 10 consecutive 30-second states (5 minutes of history).
  - Aggregate stream: 24 flow-aggregate features per state (packet/byte
    volume, packet size, direction ratios, byte/packet rates, SYN/ACK/RST
    rates, flow duration — exact names in `manifest.json:feature_contract`).
  - Host stream: 24 host/packet features per state (active/new hosts and
    edges, fan-in/fan-out, host packet share, per-host SYN/RST ratios,
    external peers, destination-port entropy and rarity, small-packet and
    SYN-no-ACK fractions, burstiness, capture-coverage features), plus a
    coverage mask (1 = host stream observed, 0 = imputed).
- Each stream is delta-augmented (Δx_t = x_t − x_{t−1}, Δx_1 = 0), projected
  to d=48, encoded by its own GRU (hidden 64); fused steps are pooled by
  learned-query attention, then an MLP feeds separate risk and intensity
  heads per horizon (ADR-0026). ~57,480 parameters per member.
- Training loss: class-weighted BCE + 2·L1 intensity, **no onset weight**
  (the onset-weighted variant was ablated and dropped: no onset gain,
  slightly worse F1/quiet-day scores).
- Ensemble: five members (seeds above), 20 epochs each; served score is the
  member average. Seed-level F1 is unstable (sd 0.19–0.28 across variants in
  ADR-0026), so ensembling is mandatory, not optional.
- Degraded mode: an aggregate-only request has the host block train-mean
  imputed with mask 0 and is labelled `model.degraded=true` with a reason.
  Degraded output is never silent and should not be quoted as full-model
  performance.
- Attributions: gradient×input, averaged over members. MITRE ATT&CK output
  is candidate-plus-abstention only (ADR-0014); attack family is not
  predicted by this model.
- Latency: ~200 ms median per forecast on CPU (ADR-0031).

## Training and evaluation data

- Dataset: CSE-CIC-IDS2018 (UNB/CIC processed CSVs), all 10 days, with host
  features derived from PCAP subset coverage (see Limitations).
- **Timestamp correction (ADR-0019):** the processed CSVs encode afternoon
  times on a 12-hour clock; hours 01–07 AST were corrected to 13–19 before
  state building, and every model was retrained on the corrected ordering.
  Metrics from before this correction are retired and must not be quoted.
- Split: chronological, day-level, 5/2/3 — no window is shared across
  train/validation/test.
  - Train: 14, 15, 16, 20, 21 Feb 2018
  - Validation: 22, 23 Feb 2018
  - Test: 28 Feb, 1 Mar, 2 Mar 2018
- Known source-data quirks: several published day files contain exactly
  1,048,575 flows (a spreadsheet row cap in the source); empty 30 s bins are
  treated as zero-traffic states, an explicit assumption the CSVs cannot
  prove (capture liveness in those bins is unverified).
- Evaluation protocol (locked, ADR-0001/0002): per-day results, onset subset
  reported separately, persistence baseline reported alongside headline
  metrics. Persistence (copying the last window) scores F1 ≈ 0.99 on
  sustained attacks, which is why F1 alone is not evidence of forecasting
  skill and why onset and quiet-day subsets are reported separately.

## Thresholds: the alert-budget policy

Thresholds are chosen per horizon on **validation** scores at
false-positive rate ≤ 5%:

| Horizon | Threshold |
|---|---|
| 30 s | 0.388 |
| 60 s | 0.403 |
| 120 s | 0.433 |
| 300 s | 0.452 |

This is an **alert-budget policy, not a validated operating point**
(ADR-0020: no threshold rule investigated passed its predeclared criteria).
It caps validation FPR; realised FPR on a new regime is not guaranteed —
on the test split it was 0.011 (mean over horizons), and on CIC-IDS2017 it
was 27.4% (below). Thresholds must be re-set on labelled local data before
operational use on any new network, and must not be retro-selected from
test or live labels without a declared protocol.

## Test results (held-out, corrected ordering)

Mean over the four horizons at the thresholds above, from
`models/champion/manifest.json`:

| Metric | Value |
|---|---|
| F1 | 0.707 |
| ROC-AUC | 0.832 |
| PR-AUC | 0.833 |
| FPR (realised, mean) | 0.011 |
| ECE (calibration error) | 0.143 |
| Alert episodes (h1) | 16, of which 4 false |
| Validation ROC-AUC | 0.597 |

Per-day F1 at the 30 s horizon (h1):

| Test day | Regime | h1 F1 |
|---|---|---|
| Wed 28 Feb 2018 | quiet | 0.232 |
| Thu 1 Mar 2018 | quiet (infiltration) | 0.195 |
| Fri 2 Mar 2018 | loud (botnet) | 0.966 |

Quiet-day h1 F1 (mean of 28 Feb and 1 Mar) is **0.213**. The headline F1 is
carried by the loud botnet day; quiet attacks are only partially visible to
this representation. Quote per-day numbers, not only the aggregate.

### Onsets: 0/5

Of the 5 attack onsets in the test split, **0 were caught at or before
onset** at the alert-budget thresholds. This held for every model in the
programme (LSTM, GRU, TCN, GNN, SentinelNet variants). Score trajectories
rise after onset, not before. The supported claim is sustained-risk
forecasting; early-warning language is unsupported.

### Calibration limits (ADR-0028)

Raw probabilities are served; no recalibrator is adopted. ECE is ~0.14
overall and regime-dependent: validation days 0.064–0.092, quiet test days
0.107–0.180, loud botnet day 0.210 for SentinelNet. The model under-predicts
on test (mean predicted 0.07–0.12 vs prevalence 0.24–0.28 on quiet days;
0.49–0.52 vs 0.67 on the loud day): miscalibration is prevalence/regime
shift, not a monotone distortion. Temperature, Platt, and isotonic
recalibrators fitted on validation (or train+validation) all failed the
predeclared adoption criteria. Treat outputs as risk scores with
per-regime calibration error, not as well-calibrated probabilities, until
recalibrated on labelled data from the deployment regime.

### Cross-dataset limits (ADR-0029)

Zero-shot on CIC-IDS2017 (corrected release), 2018-trained, thresholds
unchanged, host block imputed (degraded):

| Model | F1 | FPR | ROC-AUC | ECE | Episodes | Onsets |
|---|---|---|---|---|---|---|
| SentinelNet (host-imputed) | 0.348 | 0.274 | 0.635 | 0.186 | 163 (109 false) | 70/153 |
| GRU aggregate | 0.273 | 0.174 | 0.608 | 0.122 | 104 (62 false) | 30/153 |

Ranking transfers weakly (ROC 0.61–0.64 vs 0.80–0.84 in-domain); the
alert-budget operating point does not transfer at all (FPR 17–27% vs a 5%
budget). Onset counts at that FPR are not early-warning evidence. This is a
CSE-CIC-IDS2018-regime model: a new network needs labelled local data for
threshold/calibration setting and likely retraining.

## Intended use

- A forecasting layer **beside** an existing IDS/SIEM: given recent network
  state, estimate sustained attack risk over the next 30–300 s, with
  driver magnitudes (unsigned gradient-times-input; no SHAP or signed
direction), provenance, and an audit trail
  per alert, so operators can prioritise and prepare.
- Shadow-mode evaluation on a new network while labelled local data is
  collected for threshold/calibration setting.
- Research and teaching on forecasting evaluation discipline (day-level
  splits, onset subsets, persistence baselines, predeclared criteria).

## Not intended use

- Standalone detection or prevention; it does not replace an IDS, firewall,
  or SIEM, and must not be the sole basis for blocking traffic or other
  automated response.
- Early warning of attack onset, or any claim of lead time before an
  attack starts.
- Zero-shot deployment on a network unlike the training regime without
  local labelled validation; expected failure mode is alert flooding
  (FPR blow-up), not silent misses alone.
- Attack-family or MITRE-technique attribution beyond the
  candidate-plus-abstention output.
- Treating degraded (aggregate-only) scores as equivalent to full
  aggregate+host scores.
- Decisions about individuals. Features are network aggregates; the model
  says nothing about who is responsible for traffic.

## Limitations and risks, stated plainly

- Test-set reuse: roughly 69 model/configurations (over 130 including
  threshold/calibration/operating-point variants) were evaluated on the
  same test days (28 Feb-2 Mar), with programme direction adjusted from
  those evaluations. Validation selection and predeclared criteria limit
  direct test tuning but do not remove winner's-curse optimism: gaps such
  as GRU+host 0.757 vs champion 0.707 and the fixed-threshold blend 0.794
  are upper-bound same-test comparisons. Confirming them requires a fresh
  holdout (ADR-0055).

- Quiet-attack signal is partial (quiet-day h1 F1 0.213) and depends on
  host features built from PCAP **subset** coverage. Full-coverage
  retrains (ADR-0037) lift quiet-day h1 to 0.62–0.67 and onsets to
  1/5, but at 39–42 alert episodes vs the champion's 16; they enter
  only as challengers through the registry gate, not by silent
  replacement, and are not promoted yet.
- Validation ranking is weak (val ROC 0.597) and threshold transfer across
  regimes is the weakest link (ADR-0020).
- Probabilities are miscalibrated under regime shift (above); alert-rate
  drift in production is a signal to investigate, not to auto-retune.
- Training data is a 2018 benchmark capture, not production traffic;
  family-disjoint chronological splits mean some test families are unseen
  in training, which is realistic but bounds every number here.
- Adversarial evasion has not been evaluated. Do not claim robustness.

## Challenger status (does not change this card's model)

The probabilistic GRU challenger `probgru-ens5-v1` (ADR-0076–0078) is
candidate/research only and was assessed **INCONCLUSIVE** at Stage 7:
no sealed partition exists for the frozen ADR-0077 promotion gates,
and dev evidence is adverse (dynamics lose to ridge AR; validation
risk trails matched LR). It is not promoted, not serving, and never
the default; this card's champion, metrics, and limits are unchanged.

The ridge-anchored residual-transition challenger (Programme 2,
ADR-0079–0084) is likewise candidate/research only: dynamics
validated on CSE dev and on fresh CIDDS-001 under a pre-frozen
protocol (+8.0% transition MAE vs binding ridge baseline, CI
excluding 0), but risk FAIL (hybrid below matched elastic-A;
standalone only ties it), packet-value FAIL bound, quiet-state cost
vs persistence, and no serving contract. The CIDDS-001 run is
form-and-protocol confirmation in a second emulated environment —
it does not create a sealed CSE partition, does not validate CSE
weights or thresholds, and changes nothing on this card.

## Versioning and change control

Champion changes require a new ADR, a manifest version bump, registry gate
pass (integrity, contract, F1 and quiet-day at least champion, onsets
reported), shadow evaluation, and a tested rollback (ADR-0031/0033).
Promotion is an owner decision, never automatic.

## References

- `models/champion/manifest.json` — artifact hashes, feature contract,
  thresholds, metrics, caveats (source of truth for numbers above).
- ADR-0026 formulation and ablations; ADR-0028 calibration; ADR-0029
  cross-dataset; ADR-0031 promotion; ADR-0019 timestamp correction;
  ADR-0020 threshold investigation.
- README "Current model and results" and "Limitations, stated plainly".
