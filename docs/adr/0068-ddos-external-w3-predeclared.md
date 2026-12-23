# ADR-0068: W3 external DDoS resolution — predeclared protocol

Date: 2026-12-23
Status: Accepted (predeclared before download/experiments; header
schema of candidate mirrors inspected for dataset choice only;
no external labels, states, or scores examined before this ADR)

## Context / governing rules

LOFO (ADR-0056/0057, corrected 0058–0061): unseen DDoS is the one
family that inverts (fold ROC 0.33–0.46 across architectures;
V6-shrunk 0.545), on only 2 CSE-CIC DDoS days (20+21 Feb), so
"unseen DDoS does not transfer" vs "those 2 days are idiosyncratic"
is unresolved. DANN was parked until more DDoS days exist
(ADR-0060/0061). Cross-dataset R5 (ADR-0029) failed zero-shot on
CIC-IDS2017 (ROC 0.61–0.64, FPR 17–27%): no generalisation claim.
Live parity contract: ADR-0032 (same state builder, exactness
criteria, semantic vs coverage gaps named).

Governing: CSE-CIC test days sealed (not loaded in W3);
day-clustered bootstrap CI is the decision surface; fixed
threshold 0.5 (ADR-0052, nothing selected on external data);
negative result = a bound, reported as such; never fake host
identity or coverage.

## Dataset choice

| Candidate | DDoS days/episodes | Schema vs 48-feature state | Access |
|---|---|---|---|
| **CIC-DDoS2019** | 2 days (2018-11-03: 7 attacks; 2018-12-01: 12 attacks), many episodes | CICFlowMeter-V3, same 80+ flow schema as CSE-CIC-IDS2018 incl. Src/Dst IP, ports, Timestamp, flag counts; rename-only mapping expected | Official download form-gated; licence explicitly permits redistribution/mirroring with citation |
| CICIoT2023 | Many attack captures, no clean day structure | Different flow extractor/feature set; released flow CSVs lack the CICFlowMeter columns the 24-aggregate contract needs | Public |
| UNSW-NB15 | 2 capture days but released as shuffled train/test, DoS is 1 of 9 families, not DDoS-specific | Argus/Bro features, different semantics (no CIC flag-count/rate columns) | Public |

**Chosen: CIC-DDoS2019** — only candidate with both multiple
DDoS days/episodes and rename-level schema parity. Citation:
Sharafaldin et al., ICCST 2019, DOI 10.1109/CCST.2019.8888419.

Source (smallest sufficient): public mirror
`huggingface.co/datasets/bencorn/CICDDoS2019`, whole-day CSV zips
`csvs/CSV-03-11.zip` (918,815,761 B) and `csvs/CSV-01-12.zip`
(2,330,434,641 B), sizes from the HF API before download. No
published checksum found; sha256 computed on download and
recorded in ADR-0069/report (integrity of what we used, not
publisher verification — stated plainly). Sanity checks against
published facts: per-day attack label sets, total flows
(~50M), benign total (~56,863) — large deviations = wrong/
corrupt mirror, stop and report. Fallback if zip contents lack
Timestamp/IP columns: per-attack CSVs from
`baalajimaestro/CICDDoS2019` mirror (header verified to carry
Source IP/Destination IP/Timestamp/Label), smallest files first;
any fallback is a documented deviation in ADR-0069.
Downloads resumable foreground (`curl -C -`), extract-process-
discard: CSVs deleted after states are built; only 30s states +
audit kept under `data/external_ddos/` (not committed).

Known dataset hazards, predeclared handling:
- Per-attack CSVs may duplicate benign flows across files:
  exact-duplicate drop on (Flow ID, Timestamp, Label), count
  reported. No other dedup.
- Benign scarcity (~0.1% of flows): state label = any attack
  flow in bin (same as 2018). Prevalence reported per day; a
  day with <30 benign-labelled h1 windows is flagged
  low-support and its ROC read as a bound, not a point claim.
- Timestamps ISO 24h with microseconds (header sample): no
  12-hour correction (`correct_12h=False`); hour range audited.
  If audit shows 12h-clock structure, stop, amend this ADR
  before proceeding.
- Reflection attacks: source IPs are reflectors, not attackers;
  host features describe observed endpoints only.

## Exp B (logically first): schema/state parity

Recompute the 48-feature state (flow24 + host24, +mask = 49)
with the same builder (`clean_flows`/`engineer_flow_features`/
`aggregate_network_states`, 30s bins, empty bins zero-traffic
only inside a day's covered span) after rename mapping
(CIC-DDoS2019 → 2018 names, e.g. `Total Fwd Packets`→
`Tot Fwd Pkts`, `Total Backward Packets`→`Tot Bwd Pkts`,
`Flow Bytes/s`→`Flow Byts/s`, `SYN Flag Count`→`SYN Flag Cnt`;
full table in script/report).

Host24 from flows (no PCAP): computable from Src/Dst IP, ports,
packet counts, flag counts — distinct/new hosts and edges,
fan-in/out, external peers, port entropy/distinct/rare
(packet-weighted by flow packet totals), max host packet share,
per-host SYN/RST ratio maxima. Approximated, named as such:
`small_packet_frac` (flow mean packet length, not packets),
`burstiness_cv` (flow-start 1s sub-bins, not packets),
`syn_noack_frac` (flows, not packets). Impossible:
`coverage_ratio` (no packet-capture denominator) set to 1.0
(full flow coverage by construction) and
`log_coverage_packets` = log total flow packets; both are a
named distribution shift vs subset-capture training host
features (ADR-0032 warning). Mask = 1 (host block computed,
flow-derived semantics — not packet semantics).

Parity criteria (fixed now): (1) all 24 aggregate inputs present
by rename; (2) ≥99% timestamps parse, both classes present each
day; (3) ≥200 h1 windows/day; (4) synthetic-flow unit test:
same flows through 2018-name and 2019-name mappings give
identical aggregate states. Distribution audit (quantiles vs
2018 train) reported, not gated. Fail (1)–(3) ⇒ schema result:
G3 closes as "incomparable schema", Exp A/C not run on
fabricated features. Aggregate-only arm (below) is the
schema-clean comparator regardless of host-semantics shift.

## Exp A: within-family transfer (primary)

Train on CSE-CIC train days only, evaluate both external days.
Arms, 3 seeds (42/1/7) ensemble mean probability, 20 epochs,
final-epoch weights, no validation/test selection, LOFO recipe
(AdamW lr 1e-3, wd 1e-4, batch 256, pos_weight from train,
loss BCE + 2·L1 intensity), normalisation from CSE-CIC train:

- A1 (primary): SentinelNet 49-dim, train = brute+DoS+DDoS
  (14,15,16,20,21 Feb) — DDoS family seen, dataset unseen.
- A2 (schema-clean): GRU 24-dim aggregate-only, same train days.
- A3 (family-unseen control): SentinelNet 49-dim, train =
  brute+DoS only (LOFO-DDoS analogue on external days).

Windows 10×dim, horizons 1/2/4/10 steps; **h1 primary**.
Metrics per day and pooled: ROC, F1@0.5, PR, FPR@0.5,
prevalence, alarm rate. **Decision surface: day-clustered
bootstrap (resample 2 external days, 10,000 draws, pooled
metric) 95% CI for ROC and F1.** With 2 clusters the CI is
coarse by construction — it bounds, it does not pinpoint;
per-day values always shown beside it. Episode-level
(contiguous attack-label blocks) metrics descriptive only.

## Exp C: 1-day adaptation

- C1 fine-tune: A1 models fine-tuned on one external day
  (all parameters, lr 3e-4, 5 epochs, pos_weight from that
  day, source normalisation kept), evaluated on the other
  day; both directions.
- C2 local-train reference: SentinelNet 49-dim from scratch
  on one external day (20 epochs, normalisation from that
  day), evaluated on the other; both directions.
Same metrics; day-bootstrap over the 2 direction-days;
paired day-bootstrap delta C1−A1 on matched eval days.

## DANN (conditional, amendment required)

Only if Exp A1 ROC day-CI excludes 0.5 in either direction
**and** a GRL/stop amendment is appended to this ADR before
running: modest DANN (SentinelNet encoder + gradient-reversal
domain head, source CSE-CIC train labelled, target one
external day unlabelled, eval other day, both directions,
3 seeds). If CI includes 0.5, DANN stays parked and ADR-0069
states why. If eligible but compute-prohibitive, state
re-eligible-not-run with reason.

## Decision table for G3

- **Transfers**: A1 ROC CI lower bound > 0.5.
- **Inverts**: A1 ROC CI upper bound < 0.5.
- **Requires adaptation**: A1 not transfers, and C1 ROC CI
  lower > 0.5 with paired C1−A1 delta CI lower > 0.
- **Unresolved bound**: otherwise (incl. low-support days) —
  report the bound and what data would resolve it.
A2/A3/C2 qualify the verdict (schema vs family vs local data);
they do not override the A1 decision surface. No promotion,
no champion change, no CSE-CIC test use in any branch.

Outputs: `scripts/ddos_external*.py`,
`reports/ddos_external*.json`, `tests/test_ddos_external*.py`,
ADR-0069 results. Coordinator commits; W3 agent does not.

## Amendment 2026-12-23 (after Exp B state audit, before any model score)

Exp B audit finding: external attack-state prevalence saturates
(2018-11-03: 0.970, 30 benign states; 2018-12-01: 0.999, 1 benign
state) because scheduled attacks cover nearly the whole capture
and the label is any-attack-flow-in-bin, as in 2018. Both days
trip the predeclared low-support flag (<30 benign h1 windows);
primary ROC/F1 decision surface is therefore weakly identified
and F1@0.5 has a trivial alarm-all ceiling. The decision table
above is unchanged. Added as qualifying sensitivity only (never
overrides the primary verdict): ROC/F1 against high-intensity
states (h1 intensity >= 0.5) and Spearman(score, h1 intensity),
same day-clustered bootstrap. This amendment is written before
Exp A/C are run and before any external score is examined.

## DANN amendment 2026-12-23 (trigger met, written before DANN run)

Trigger: Exp A1 ROC day-bootstrap CI excludes 0.5 (result in
ADR-0069/report), so DANN is eligible under the conditional
above. Predeclared modest DANN, fixed before running:
SentinelNet 49-dim encoder (fuse output z, 64-d) + domain head
MLP 64->64->1 on gradient-reversal layer; source = CSE-CIC
train days labelled (same loss/pos_weight as A1), target = one
external day unlabelled (domain label only), eval = other
external day, both directions, 3 seeds (42/1/7) ensemble.
Paired batches 128 source + 128 target (target cycled),
20 epochs over source, AdamW lr 1e-3 wd 1e-4, GRL lambda
Ganin ramp 2/(1+exp(-10p))-1 over training progress p,
domain BCE weight 1.0. Source normalisation (as A1).
Stop rule: fixed 20 epochs, final weights, no selection on
target/eval labels, no lambda tuning, single run per
direction/seed. Same metrics/day-bootstrap; paired delta vs A1.
DANN qualifies the verdict; it does not override the A1
decision surface.
