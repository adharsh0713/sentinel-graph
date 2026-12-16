# SentinelGraph

**The attack-forecasting layer that sits beside your IDS/SIEM.**
Your IDS tells you that you are under attack. SentinelGraph forecasts
attack risk 30–300 seconds ahead from evolving network state, shows its
evidence, and keeps an audit trail for every alert.

> Given the current network state and its recent history, what is likely
> to happen next?

## Why forecasting is hard (and how we evaluate it)

Next-state classification is trivialised by attack persistence: copying the
last window scores F1 ≈ 0.99 on sustained attacks. SentinelGraph therefore
evaluates under a locked protocol (ADR-0001/0002):

- Day-level chronological splits — no window shared across train/val/test
- Persistence baseline reported next to every headline metric
- Attack-onset subset reported separately (early warning ≠ sustained recall)
- Thresholds chosen on validation under a 5% false-positive-rate cap;
  realised test FPR reported, never guaranteed
- Per-day results, not only aggregates

## Current model and results

Input: 10 consecutive 30-second network states × 24 aggregate traffic
features (packet/byte volume, packet size, direction ratios, byte/packet
rates, SYN/ACK/RST rates, flow duration). No IP, port, or label in the
feature vector. Model: 2-layer LSTM with separate risk and intensity heads
for 30/60/120/300s horizons; gradient-times-input attributions.

Data: CSE-CIC-IDS2018, all 10 days, chronological 5/2/3 split
(train 14/15/16/20/21 Feb, validation 22/23 Feb, test 28 Feb + 1/2 Mar).

**Timestamp correction (2026-12-16, ADR-0019):** the processed CSVs record
afternoon on a 12-hour clock (01:00–07:59 is really 13:00–19:59 AST). All
results below are after fixing the state ordering and retraining; earlier
headline numbers measured on the scrambled grid are retired.

Aggregate test (corrected LSTM-10): **F1 0.238 / 0.258 / 0.203 / 0.311**
(30/60/120/300s), FPR 0.5–1.1%, ROC-AUC ≈ 0.81, intensity MAE ≈ 0.175.
Per-day F1 at 60s: 2 Mar botnet 0.43, 28 Feb 0.01, 1 Mar infiltration
0.00. The validation web-attack days are near-random for this model, so
the FPR-capped threshold lands high and recall collapses — a
threshold/calibration failure we report rather than hide. GRU challenger
on the same corrected protocol: mean F1 0.67 at every sequence length,
stable where LSTM is not; promotion is an owner decision (ADR-0019).
Onsets caught: 0/5 — sustained-risk forecasting, not proven early warning.

Holdout evidence (previous 8-day checkpoint, untouched, on the two days it
had never seen): 1 Mar infiltration F1 0.20–0.33 at <1% FPR (too
conservative); 20 Feb DDoS recall 1.00 at 73–76% FPR (volume-regime shift).
Thresholds do not generalise across volume regimes — calibration is an
active research phase, not a solved claim.

## Product direction

One console, no demo modes (ADR-0010). Live, recorded, and labelled test
data enter one pipeline; research benchmarks every candidate model
(LSTM, GRU/RNN, host-graph GNN, latent world model) and production runs
one champion, with challengers in shadow (ADR-0011). Every forecast is
explainable: drivers, change vs previous window, calibrated confidence,
provenance, audit log. MITRE ATT&CK mapping returns via an attack-family
classifier with confidence and evidence — never hardcoded labels.

Full plan: [docs/application-plan.md](docs/application-plan.md) ·
Decisions: [docs/adr/](docs/adr/README.md) ·
Frontend spec: [docs/frontend-spec.md](docs/frontend-spec.md)

## Quick start (demo, no dataset download)

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-lock.txt
npm --prefix frontend install && npm --prefix frontend run build
python src/api/server.py 8080
# open http://localhost:8080/app/ and upload samples/dashboard_attack_true_positive.csv
```

Demo samples with known expected outputs are in `samples/`
(true/false positive/negative, with manifest).

## Retrain from scratch

```bash
python scripts/download_data.py          # 10 days, 6.41 GiB, resumable, size-verified
python -m src.pipeline.cli inventory     # verify all 10 files
python -m src.pipeline.cli build         # chunked, low-memory state/sequence build
python -m src.pipeline.cli audit         # split integrity
python -m src.training.multi_horizon     # train + thresholds + metrics
python -m unittest discover -s tests     # test suite
```

Source: official UNB/CIC CSE-CIC-IDS2018 processed CSVs
(https://www.unb.ca/cic/datasets/ids-2018.html). Note the official
20 Feb filename is misspelled `Thuesday-...`; the download script saves it
as `Tuesday-...`. Several published day files contain exactly 1,048,575
flows (a spreadsheet row cap in the source data).

## API

- `GET /health` — service and model status
- `GET /metrics` — canonical metrics report
- `POST /forecast` — body `{"sequence": [[24 numbers] × 10]}`; returns
  per-horizon risk vs threshold, intensity, attributions, alert state

Set `SENTINEL_API_TOKEN` to require `Authorization: Bearer <token>` on
`/forecast` and `/metrics`. Unset means local demo mode (localhost only).

## Repository map

- `config/pipeline.yaml` — dataset, features, splits (canonical)
- `src/pipeline/` — chunked ingestion, states, sequences, inference
- `src/training/` — multi-horizon LSTM trainer
- `src/api/` — API server
- `src/experiments/` — historical research experiments (8-day era)
- `frontend/` — console (redo in progress, see frontend spec)
- `docs/adr/` — architecture decision records
- `samples/` — demo sequences with manifest
- `reports/` — metrics and audits

## Limitations, stated plainly

- Attack type is not yet predicted; only presence and intensity.
  MITRE output is `Unassigned` until the evidence-based mapping lands.
- Onset (true early-warning) evidence is thin: 5 onsets in the test split, 0 caught at threshold.
- Validation-regime threshold transfer is the current weakest link (ADR-0019).
- Empty 30s bins are treated as zero-traffic states — an explicit
  assumption; the CSVs do not prove capture was alive in those bins.
- Live capture/PCAP ingestion is in progress; today the real input is a
  prepared state sequence or recorded-data replay.

## Licence

MIT — see [LICENSE](LICENSE).
