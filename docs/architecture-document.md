# SentinelGraph architecture document

AI based network attack forecasting from network traffic data.
Two-page summary; full detail in docs/ and docs/adr/ (ADR-0001 to 0063).

## Problem and approach

Static intrusion classifiers label each flow in isolation and discard the
temporal structure of an attack unfolding. SentinelGraph instead learns
how network state evolves and forecasts attack risk over the next
30, 60, 120 and 300 seconds, with explanations a defender can inspect.
The honest claim is sustained-risk forecasting: early warning of attack
onset was tested and not demonstrated (onsets chance-level, ADR-0055).

## Data and state representation

CSE-CIC-IDS2018, all 10 days, chronological 5/2/3 split by day so test
attack families are unseen in training. A 12-hour timestamp flaw in the
published CSVs was found and corrected before any canonical result
(ADR-0019). Network state is a 30-second window; a forecast uses 10
consecutive states. Two feature streams per state: 24 flow-aggregate
features (volume, packet size, direction ratios, rates, SYN/ACK/RST,
duration) and 24 host features from PCAP (active and new hosts and
edges, fan-in/out, host share, per-host flag ratios, port entropy),
plus a coverage mask. Labels, IPs and ports are never inputs. A
24-feature packet block (TTL, window, fragmentation, payload, scan
signatures, retransmissions) was built over 353 GiB of captures and
recorded as a negative result (ADR-0042, docs/packet-pipeline.md).

## Models

Champion: SentinelNet, a dual-stream delta-augmented GRU with
learned-query attention pooling, 5-seed ensemble, separate risk and
intensity heads per horizon. Challengers evaluated under one locked
protocol (5 seeds, validation FPR at most 5% alert-budget thresholds,
per-day, quiet-day, onset and episode reporting): LSTM, GRU, TCN,
temporal GNN over the host graph, classical models including logistic
regression, and RSSM world models that learn latent transition dynamics
P(z_t+1 | z_t) with K-step rollout. World-model dynamics beat
persistence and damped-persistence controls on transition steps
(ADR-0055); the readout remains ranking-limited. Leave-one-family-out
evaluation showed brute-force and DoS transfer (ROC 0.88 and 0.93)
while unseen DDoS inverts (ROC 0.545, two days, unresolved). Cross-fit
threshold calibration fixed score saturation for two families; DDoS
family shift remains (ADR-0061). No challenger was promoted on test
ordering, which leave-one-family-out showed to be noise.

## Results, stated plainly

| Model | Test F1 | Quiet h1 | Onsets | Episodes |
|---|---:|---:|---:|---:|
| Champion SentinelNet | 0.707 | 0.213 | 0/5 | 16 |
| GRU + host, full coverage | 0.757 | 0.674 | 1/5 | 39 |
| SentinelNet, full coverage | 0.739 | 0.623 | 1/5 | 42 |
| Temporal GNN, full coverage | 0.134 | 0.257 | 0/5 | 50 |
| Logistic regression baseline | 0.012 at val-FPR rule | | | |

Persistence is reported with every result because copying the last
window scores deceptively high on sustained attacks. Test performance
is also reported as an operating curve at 1/5/10% alarm rate, not as a
single always-on number. Stage progression monotonicity violations are
4.16% of windows pooled, one-stage boundary crossings (ADR-0063).

## System

One surface, no modes. Live packet, Zeek and CIC CSV ingestion feed the
same state builder as recorded replay and uploads (ADR-0032 parity).
Serving: champion ensemble with labelled degraded mode when the host
stream is absent, model registry with shadow scoring and gated
promotion, rollback, per-tenant API keys with RBAC, TLS, audit log,
ops metrics and alert rules. Explainability is gradient-times-input
attribution per horizon plus rollout-change attribution (300 s minus
30 s), labelled as such, never SHAP. MITRE output is a family candidate
with confidence, evidence and explicit abstention, because family
classification does not transfer to unseen families. An offline CLI
(scripts/sentinel_cli.py) runs PCAP or CSV to a risk timeline with
flagged windows, stage progression and top features, no network needed.

## Limits

Onset early warning not demonstrated. Unseen-family generalisation is
partial and family-dependent. Calibration does not transfer across
prevalence regimes without local labelled data. A new network needs
local training data; zero-shot transfer to CIC-IDS2017 failed at the
operating point (ADR-0029). Promotion of any challenger is a final
owner decision after all model tests, through the registry gate.
