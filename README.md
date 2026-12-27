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

**Champion and default inference model (2026-12-16, ADR-0031):
SentinelNet `sentinelnet-ens5-v1`** — dual-stream
(aggregate|host) delta-attention GRU, 5-seed ensemble, −onset-weight
variant. This is the model every default path (API, console, offline
CLI) serves; research challengers below are explicit-selection only
and are not serving. Input: 10 consecutive 30-second states × 24
flow-aggregate features plus 24 host-behaviour features (derived
from PCAP host/edge activity) and a coverage mask. The separate
24-feature packet block is not a champion input (negative result,
ADR-0042/0080). Aggregate-only
requests run degraded (host stream train-mean imputed, labelled in the
response). Rollback: `SENTINEL_MODEL=lstm`, or one audited registry
switch (`POST /registry/rollback`).

Model registry + shadow (ADR-0033): `models/registry.json` versions the
champion and challengers with artifact hashes, contracts, metrics, and
caveats; integrity verified on load. Promotion is gated (integrity,
contract, F1 and quiet-day at least champion, onsets reported) and never
automatic. Shadow scoring: `SENTINEL_SHADOW_MODEL=gru10-challenger`
scores traffic in parallel without affecting forecasts or alerts.
CLI: `python scripts/model_registry.py list|inspect|verify|gate|promote|rollback`.

Data: CSE-CIC-IDS2018, all 10 days, chronological 5/2/3 split
(train 14/15/16/20/21 Feb, validation 22/23 Feb, test 28 Feb + 1/2 Mar),
12-hour timestamp ordering corrected (ADR-0019).

Champion test (mean over 30/60/120/300s horizons, validation FPR≤5%
thresholds): **F1 0.707**, ROC-AUC 0.832, PR-AUC 0.833, quiet-day h1
F1 0.213, ECE 0.143, 16 alert episodes (4 false). Per-day h1: 28 Feb
0.232, 1 Mar infiltration 0.195, 2 Mar botnet 0.966, so the pooled
headline is carried by the botnet day. Onsets caught: 0/5 at the
serving threshold and at 1/5/10% validation alarm budgets (h1 F1
0.691/0.719/0.735, realised pooled alarm 21–25%) — sustained-risk
forecasting, early warning not demonstrated. These are the numbers
of the final pre-registered test run (ADR-0074/0075,
`reports/final_test_run.json`), which scored the serving recipe
once and reproduced the registry metrics; nothing branched on it.
Cross-dataset operating point does not transfer (ADR-0029/0069/0071);
a new network needs local labelled data. Full evidence:
ADR-0021–0031, ADR-0064–0075, Evaluation view.

Gap-closure bounds (ADR-0064–0073, each pre-registered): precursor
existence negative and placebo-invalidated, so onset forecasting
was not run (W0); stage progression forecast negative,
consistency-only retained (W2: 0.18 accuracy at k=2 vs 0.89
persistence); external CIC-DDoS2019 ranking transfers weakly
(ROC 0.660 [0.577, 0.821]) with a dead zero-shot operating point
(F1 0.000) and bounded-negative DANN (W3); cross-dataset transfer
asymmetric, one labelled day partly rescues one direction only
(W4); adaptive calibration FAIL, not transferable without local
labels (W5). No generalisation claim beyond these bounds.

Full-coverage challengers (ADR-0037, 2026-12-19; all 3,558 PCAP
entries, locked protocol, not promoted): GRU+host ensemble F1 0.757,
quiet-day h1 0.674, onsets 1/5, 39 episodes; SentinelNet F1 0.739,
quiet 0.623, 1/5, 42 episodes; temporal GNN F1 0.134, 0/5 — full
coverage did not rescue the GNN. Champion unchanged, no promotion;
any future promotion is an owner decision through the registry gate.

Test-set reuse disclosure (ADR-0055): roughly 69 model/configurations
(over 130 including threshold/calibration variants) were evaluated on
the same test days, so winner scores here (0.757 vs 0.707, blend 0.794)
are upper-bound same-test comparisons, not confirmed improvements of
that size; confirming them needs a fresh holdout.

Probabilistic GRU challenger (ADR-0076–0078, 2026-12-26; candidate/
research only, explicit CLI selection only, never default, not
promoted): observation-space transition distributions with sampled
free-running rollouts and a risk readout trained on generated states.
Stage 7 verdict **INCONCLUSIVE** under the frozen ADR-0077 gates — no
sealed partition exists to evaluate them on, and dev evidence is
adverse (dynamics −1.5% vs ridge AR pooled dev, −7.3% validation,
against a ≥+5% gate; risk validation PR-AUC 0.160 vs matched LR 0.187,
pooled-dev +0.078 in-sample dominated). Champion unchanged. Full
record: `docs/research/probabilistic_gru_experiment_report.md`,
`docs/research/challenger_promotion_assessment.md`.

Residual-transition challenger (Programme 2, ADR-0079–0084,
2026-12-26/27; candidate/research only, not promoted, never default):
ridge-anchored residual dynamics beat ridge AR on CSE dev (+9.3%
transition MAE, V3; V2 +10.0%) and again under a protocol frozen
before data access on fresh CIDDS-001 (+8.0% vs binding baseline,
day-clustered CI [+6.4%, +8.8%], 7 eval days) — dynamics gate PASS,
reliability PASS. Risk gate FAIL (fresh hybrid 0.8429 vs elastic-A
0.8843; standalone ties elastic-A), packet-value FAIL bound (no
packet stream, ADR-0080), quiet-state MAE far worse than persistence.
This is form-and-protocol confirmation in a second emulated
environment, not a sealed CSE partition and not zero-shot weight
transfer; champion, metrics, and limits above are unchanged. Full
record: `docs/research/packet_aware_experiment_report.md`,
`docs/research/final_promotion_assessment.md`.

## Architecture

```
PCAP / flow CSV / Zeek / live packets
        |
        v
30-second state builder ---- 24 flow-aggregate features
        |                  +- 24 host-behaviour features + coverage mask
        v
10-state history (5 minutes)
        |
        +--> SentinelNet champion (default) --> risk + intensity at
        |    30/60/120/300 s, gradient-times-input drivers,
        |    MITRE candidate + abstention, audit log
        |
        +--> research only, explicit selection, never default:
             probabilistic GRU transition model (ADR-0076-0078),
             ridge-anchored residual dynamics (ADR-0079-0084)
```

Live ingestion emits provisional states at window close (partial-flow
aggregation, sensor-health and abstention handling, ADR-0078 era
Stage 5); offline PCAP/CSV inference uses the same state builder and
champion contract. Packet-block features exist in the extraction
pipeline and were evaluated, but are not inputs to the serving
architecture (ADR-0042, ADR-0080).

Submission package (SIH PS 26153): this README,
[architecture document](docs/architecture-document.md) (2 pages),
[presentation](docs/sentinelgraph-deck.pptx) (5 slides),
[demo video](docs/sentinelgraph-demo.mp4) (under 2 minutes), and the
[submission index + checklist](docs/submission/final_submission_checklist.md).

## Product direction

One console, no demo modes (ADR-0010). Live, recorded, and labelled test
data enter one pipeline; research benchmarks every candidate model
(LSTM, GRU/RNN, host-graph GNN, latent world model) and production runs
one champion, with challengers in shadow (ADR-0011). Every forecast carries per-horizon top-5 driver magnitudes
(gradient-times-input, unsigned; no SHAP, no signed direction, no
change-vs-previous-window field), provenance and an audit log;
calibration is reported per regime in the Evaluation view, not per
forecast (ADR-0055). MITRE ATT&CK mapping returns via an attack-family
classifier with confidence and evidence — never hardcoded labels.

Docs: [docs/README.md](docs/README.md) (quickstart, operator/analyst/admin guides, API reference + OpenAPI, model card) ·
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

Demo samples are in `samples/` (true/false positive/negative, with
manifest). Aggregate-only samples run degraded under the champion;
actual champion outputs recorded 2026-12-16 are in the manifest and
docs/demo-walkthrough.md (the selecting model's FP sample scores TN
under the champion).

## Offline CLI (PCAP / CSV in, timeline out)

No server, no network:

```bash
PYTHONPATH=. .venv/bin/python scripts/sentinel_cli.py samples/dashboard_attack_true_positive.csv --format text
PYTHONPATH=. .venv/bin/python scripts/sentinel_cli.py capture.pcap --out timeline.json
PYTHONPATH=. .venv/bin/python scripts/sentinel_cli.py cicflowmeter_export.csv
```

Accepts a PCAP capture, a CICFlowMeter flow CSV (Timestamp column), or a
24-column sequence CSV (samples/ format, aggregate-only degraded and
labelled). Output is the risk timeline per window, flagged windows,
ordinal stage progression (ADR-0062 proxy, not a MITRE assignment),
MITRE candidate with abstention, and top driving features
(gradient-times-input attribution, not SHAP). Packet pipeline detail:
docs/packet-pipeline.md.

## Retrain from scratch

```bash
python scripts/download_data.py          # 10 days, 6.41 GiB, resumable, size-verified
python -m src.pipeline.cli inventory     # verify all 10 files
python -m src.pipeline.cli build         # chunked, low-memory state/sequence build
python -m src.pipeline.cli audit         # split integrity
python -m src.training.multi_horizon     # train + thresholds + metrics
python -m pytest tests -q     # test suite
```

Source: official UNB/CIC CSE-CIC-IDS2018 processed CSVs
(https://www.unb.ca/cic/datasets/ids-2018.html). Note the official
20 Feb filename is misspelled `Thuesday-...`; the download script saves it
as `Tuesday-...`. Several published day files contain exactly 1,048,575
flows (a spreadsheet row cap in the source data).

## API

- `GET /health`, `/health/live`, `/health/ready` — status, liveness, readiness
- `GET /ops/metrics` — operational metrics (requests, latency, degraded/alert rates, shadow agreement; ADR-0035)
- `GET /metrics` — canonical metrics report
- `POST /forecast` — body `{"sequence": [[24 numbers] × 10]}`; returns
  per-horizon risk vs threshold, intensity, attributions, alert state
- Live session (ADR-0032): `POST /live/start|ingest|replay|stop`,
  `GET /live/status`, `GET /live/forecast` — packet/Zeek/CIC adapters
  into the streaming 30s state builder (aggregate + host streams);
  degraded mode labelled when the host stream is absent

Auth (ADR-0034): multi-tenancy with per-tenant API keys (hashed at
rest, shown once) and RBAC — viewer (read/forecast), operator (+ live
ingest), admin (+ tenants/keys, promotion/rollback). Create tenants
with `scripts/manage_tenants.py`; TLS via `SENTINEL_TLS_CERT/KEY` or a
reverse proxy (see `docs/deployment.md`). Legacy
`SENTINEL_API_TOKEN` still works as a single admin token. Neither set
means explicitly labelled local demo mode (localhost only).
Deployment package (ADR-0035): non-root pinned Docker image, compose
with optional Caddy TLS profile, systemd unit, fail-closed production
mode, backup/restore script — see `docs/deployment.md`. Not deployed;
go-live needs an owner-chosen target/domain/tenants.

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

- Attack type is not predicted by the champion; presence and intensity
  only. MITRE output is candidate + abstention (ADR-0014): family
  classifier precision/recall 0 on unseen test families, so no
  technique is assigned.
- No early-warning evidence: onset counts (0/5 champion in the final
  run, up to 2/5 challengers) are consistent with chance at matched
  alert budgets (ADR-0055), and the precursor existence test was
  negative and placebo-invalidated (ADR-0065). Sustained-risk only.
- Stage progression is a consistency diagnostic, not a forecast
  (ADR-0067); no stage-accuracy claim.
- Transfer bounds: external ranking weak with dead zero-shot
  operating point (ADR-0069), cross-dataset asymmetric (ADR-0071),
  adaptive calibration not transferable without local labels
  (ADR-0073). Threshold/calibration transfer is the weakest link;
  a new network needs labelled local data before alerting use.
- Empty 30s bins are treated as zero-traffic states — an explicit
  assumption; the CSVs do not prove capture was alive in those bins.
- Live ingestion is built with measured parity (ADR-0032): flow path
  exact, host path exact in combined/scoped deployment, packet-only
  aggregate parity bounded by capture coverage until full-coverage
  capture is proven. Real interface capture needs privileges/mirror
  port on the target network.

## Licence

MIT — see [LICENSE](LICENSE).
