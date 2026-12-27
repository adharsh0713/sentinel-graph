# SentinelGraph architecture document

AI-based network attack forecasting from network traffic data
(SIH PS 26153). Two-page summary; full detail in `docs/` and
`docs/adr/` (ADR-0001 to ADR-0085).

## Problem and honest claim

Static intrusion classifiers label each flow in isolation and discard
how an attack unfolds. SentinelGraph learns network-state evolution
and forecasts attack risk 30, 60, 120 and 300 seconds ahead, with
inspectable evidence. The supported claim is **sustained-risk
forecasting**. Early warning of attack onset was tested and not
demonstrated (onsets chance-level, ADR-0055; precursor test negative
and placebo-invalidated, ADR-0065). Risk scores are not calibrated
probabilities (champion ECE 0.143), MITRE stage accuracy is not
validated, and the system is not deployed in any enterprise network.

## Data, state, feature provenance

CSE-CIC-IDS2018, all 10 days, chronological 5/2/3 day split so test
attack families are unseen in training. A 12-hour timestamp flaw in
the published CSVs was found and corrected before canonical results
(ADR-0019). State = one 30-second window; forecast input = 10
consecutive states. Two input streams per state:

- **Flow aggregate (24 features)** from flow records: volume, packet
  size, direction ratios, rates, SYN/ACK/RST behaviour, duration.
- **Host behaviour (24 features + coverage mask)** derived from PCAP
  host/edge activity: active/new hosts and edges, fan-in/out, host
  share, per-host flag ratios, port entropy.

Labels, IPs and ports are never inputs. A separate 24-feature packet
block (TTL, TCP window, fragmentation, payload, scan signatures,
retransmission estimates) was extracted over 353 GiB / 819.7M packets
and evaluated in three representations; it added no incremental
value conditional on flow+host (ADR-0042, ADR-0080). **Packet-block
features are therefore not inputs to the final architecture.**

## Architecture

```
PCAP / flow CSV / Zeek / live packets
  -> 30 s state builder (flow 24 + host 24 + coverage)
  -> 10-state history
  -> SentinelNet champion (DEFAULT, serving)
       risk + intensity at 30/60/120/300 s
       gradient-times-input drivers (not SHAP)
       MITRE candidate + evidence + abstention
       audit log, registry, shadow scoring, gated promotion
  -> research only, explicit selection, never default:
       probabilistic GRU transition model (ADR-0076-0078)
       ridge-anchored residual dynamics (ADR-0079-0084)
```

**Serving champion:** SentinelNet `sentinelnet-ens5-v1`, dual-stream
delta-augmented GRU with learned-query attention, 5-seed ensemble.
Aggregate-only requests run labelled degraded mode (host stream
train-mean imputed). **Offline inference:** CLI
(`scripts/sentinel_cli.py`) accepts PCAP, CICFlowMeter CSV or
sequence CSV and emits a risk timeline with flagged windows, stage
progression proxy and top drivers, no network needed. **Live
ingestion:** packet/Zeek/CIC adapters feed the same state builder
with provisional emission at window close (partial-flow aggregation;
measured p95 window-close-to-forecast about 0.27 s in benchmark),
sensor-health tracking, missing-telemetry semantics distinct from
zero activity, and abstention with reasons. One console surface, no
demo modes; per-tenant API keys with RBAC and TLS are implemented
but no production deployment exists.

## Models and results, stated plainly

Locked protocol: 5 seeds, validation FPR at most 5% alert-budget
thresholds, per-day/quiet-day/onset/episode reporting, persistence
baseline beside every headline (copying the last window scores h1
F1 0.996 on sustained attacks). Final pre-registered test run
(ADR-0074/0075), champion mean over horizons: **F1 0.707, ROC-AUC
0.832, PR-AUC 0.833, ECE 0.143**, per-day h1 F1 0.232 / 0.195 /
0.966 (headline carried by the botnet day), onsets 0/5, onset AUC
0.382. Full-coverage challengers scored higher on the same exposed
test days (GRU+host 0.757, SentinelNet 0.739, temporal GNN 0.134)
and were not promoted; test reuse is disclosed (ADR-0055), so those
are upper-bound same-test comparisons. Matched logistic regression
(490 flattened flow/host features) is the benchmark comparator;
its F1 is 0.675 at fixed 0.5 and 0.742 under the older protocol,
while 0.012 is an aggregate-only model under the validation-FPR
rule. Protocols are never mixed in one table.

**World-model research.** RSSM latent dynamics beat persistence
controls on transition steps; readout stayed ranking-limited. The
probabilistic GRU challenger (distributional next-state decoder,
recursive generated-state rollout, risk from generated states) is
INCONCLUSIVE under frozen gates, dev evidence adverse. The
ridge-anchored residual dynamics candidate is the one validated
dynamics result: transition MAE +9.3% vs ridge AR on CSE dev and
**+8.0%, day-clustered CI [+6.4%, +8.8%]**, on fresh CIDDS-001
under a protocol frozen before data access (ADR-0083/0084).
Disclosure: CIDDS-001 validates the model **form** in a second
emulated environment with an adapted schema; it is not zero-shot
weight transfer and not the CSE serving contract. Generated-state
attack-risk improvement FAILs on both surfaces (fresh hybrid
PR-AUC 0.8429 vs matched baseline 0.8843); packet-value FAILs for
tested representations; reliability PASSes. **No challenger was
promoted; SentinelNet remains champion.**

## Limits (tested bounds)

- No early warning; sustained-risk only. Stage progression is a
  consistency diagnostic (4.16% monotonicity violations), not a
  stage forecast; MITRE output is candidate + abstention.
- Transfer: external DDoS ranking weak (ROC 0.660), zero-shot
  operating point dead, cross-dataset asymmetric, adaptive
  calibration not transferable without local labels. A new network
  needs labelled local data before alerting use.
- Quiet-state dynamics error is far worse than persistence for the
  residual candidate; its validated claim is transition dynamics.
- Empty 30 s bins are treated as zero-traffic states, an explicit
  assumption; live capture needs privileges/mirror port on target.
