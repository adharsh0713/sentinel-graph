# SentinelGraph architecture document

AI based network attack forecasting from network traffic data.
Two-page summary; full detail in docs/ and docs/adr/ (ADR-0001 to 0075).

## Problem and approach

Static intrusion classifiers label each flow in isolation and discard the
temporal structure of an attack unfolding. SentinelGraph instead learns
how network state evolves and forecasts attack risk over the next
30, 60, 120 and 300 seconds, with explanations a defender can inspect.
The honest claim is sustained-risk forecasting: early warning of attack
onset was tested and not demonstrated (onsets chance-level, ADR-0055;
precursor existence negative and placebo-invalidated, ADR-0065).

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
while unseen DDoS inverts inside CSE-CIC (ROC 0.545, two days).
External CIC-DDoS2019 bounded that result: ranking transfers weakly
(ROC 0.660, day CI [0.577, 0.821]) while the zero-shot operating
point is dead (F1 0.000, alarm rate 0), and domain-adversarial
training did not survive the better-identified surface (ADR-0069).
No challenger was promoted on test ordering, which
leave-one-family-out showed to be noise.

## Results, stated plainly

| Model | Test F1 | Quiet h1 | Onsets | Episodes |
|---|---:|---:|---:|---:|
| Champion SentinelNet | 0.707 | 0.213 | 0/5 | 16 |
| GRU + host, full coverage | 0.757 | 0.674 | 1/5 | 39 |
| SentinelNet, full coverage | 0.739 | 0.623 | 1/5 | 42 |
| Temporal GNN, full coverage | 0.134 | 0.257 | 0/5 | 50 |
| Logistic regression baseline | 0.012 at val-FPR rule | | | |

Persistence is reported with every result because copying the last
window scores deceptively high on sustained attacks (final run h1
F1 0.996). The final pre-registered test run (ADR-0074/0075) scored
the serving recipe once: mean F1 0.707, ROC 0.832, PR 0.833,
ECE 0.143 over horizons; per-day h1 F1 0.232 / 0.195 / 0.966, so
the pooled headline is carried by the botnet day. Operating-curve
reporting at 1/5/10% validation alarm budgets gives h1 F1
0.691 / 0.719 / 0.735 at realised pooled alarm 21-25%: an alarm
budget does not transfer as a pooled rate across prevalence
regimes, though quiet-day realised alarm stays near nominal.
Onsets were 0/5 at the serving threshold and at every budget,
onset AUC 0.382. Stage monotonicity violations are 4.16% of
windows pooled (ADR-0063), a consistency diagnostic only.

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

Each limit is a tested bound, not a caveat of convenience.

- Early warning (W0, ADR-0065): no precursor signal beyond matched
  activity is established at horizons of 60 s or more; the apparent
  positive was placebo-invalidated at 17 episodes, so onset
  forecasting was not run. Sustained-risk language only.
- Stage progression (W2, ADR-0067): a rollout-latent stage head
  scored 0.18 accuracy at k=2 against 0.89 persistence and 0.45
  base rate, below persistence on every family, violations 6.47%.
  Consistency diagnostic only; no stage-accuracy claim ships.
- External DDoS (W3, ADR-0069): ranking transfers weakly, the
  zero-shot operating point does not transfer at all, DANN did not
  survive the identified surface, and one labelled local day
  rescues the operating point only partly (F1 0.265), on a primary
  surface resting on 29 benign windows across two days.
- Cross-dataset (W4, ADR-0071): transfer is asymmetric. CSE-CIC to
  external keeps weak ranking with a dead operating point; external
  to CSE-CIC supports neither zero-shot nor few-day (k in {1,2,5})
  operating points. No generalisation claim beyond these bounds.
- Calibration (W5, ADR-0073): adaptive thresholds failed the
  pre-registered rule on every fold set; realised alarm overshot
  budget in 8 of 9 cells. Not transferable without local labels.
- A new network needs labelled local data for threshold and
  calibration before alerting use (ADR-0029 stands, fine-tune curve
  now quantified). Champion unchanged, no promotion. Test-set
  reuse is disclosed (ADR-0055): winner scores are upper-bound
  same-test comparisons; confirming them needs a fresh holdout.
