# Stage 6 — fresh evaluation data identification (documentation/metadata only)

Date: 2026-12-26. Programme 2, Stages 6+7. No candidate data was
downloaded, parsed, or inspected for this assessment; sources are the
datasets' official pages/papers/technical reports and survey metadata
only. One metadata-only HTTP HEAD was issued against a stale
third-party-cited CIDDS-001 zip URL (404; no body fetched). Champion
`sentinelnet-ens5-v1` untouched; no promotion even on PASS (owner
decision). Exposed CSE-CIC-IDS2018 test (28 Feb–2 Mar 2018) is never
confirmation data. CIC-IDS2017 and CIC-DDoS2019 were already examined
(R5/W3/W4) and are **not fresh**. Frozen protocol: ADR-0083, committed
before first data load.

## Requirements (from Stage 6 brief)

Genuinely untouched by this programme; PCAP or rich telemetry;
benign+attack annotations; chronological coverage; documented
environment/CIDRs/timeline; licence/terms permitting research use;
aim ≥5 independent days/captures in the evaluation partition for
day-clustered CIs; feature-builder compatibility with the 30 s
aggregate24 + host24 + mask schema, adaptation cost stated honestly;
bounded effort (extract-process-discard, targeted subset).

## Provenance / prior-access check

Repo (`docs/`, `src/`, `scripts/`, README, model card) and
`~/memory/topics/sentinelgraph.md` were searched for every candidate
name below. Prior programme data access is exactly: CSE-CIC-IDS2018
(all partitions; test exposed), CIC-IDS2017 (R5/W4), CIC-DDoS2019
(W3/G3). No occurrence of CTU-13, UNSW-NB15, UGR'16, IoT-23, CIDDS,
Bot-IoT, ToN_IoT, Edge-IIoTset, CICIoT2023, ISCX-2012, Kyoto, MAWI or
CAIDA as accessed data (grep hits were unrelated substrings). Every
candidate below is therefore untouched by this programme, subject to
the feasibility limits stated.

## Candidates

### CIDDS-001 (Coburg) — SELECTED

- Source: Hochschule Coburg official page
  https://www.hs-coburg.de/cidds/ — "CIDDS-001 (384 MB, ZIP)".
  Technical report (Ring, Wunderlich, Grüdl, 28 Apr 2017) and Ring et
  al. 2017. Terms: openly available to the community; cite the paper.
  No restrictive licence stated; research use with citation.
- Environment (documented): OpenStack-emulated small business, four
  subnets — servers 192.168.100.0/24, management 192.168.200.0/24,
  office 192.168.210.0/24, developer 192.168.220.0/24 — plus an
  external internet server. Scripted benign user behaviour with
  working hours/lunch breaks. Public IPs anonymised (first three
  octets replaced, subnet structure retained; special tokens for
  OPENSTACK NET / DNS / EXT SERVER / ATTACKER1-3); internal IPs real.
- Data: unidirectional NetFlow CSVs, ~32M flows over four weeks
  (~31M OpenStack-internal, ~0.7M external-server). Attributes: Src IP,
  Src Port, Dest IP, Dest Port, Proto, Date first seen, Duration,
  Bytes, Packets, Flags (OR-concatenation of TCP flags), plus labels
  Class (normal/attacker/victim/suspicious/unknown), AttackType
  (portScan/pingScan/dos/bruteForce), AttackID, AttackDescription.
  Internal labelling is exact by construction (known attack
  origin/target/timestamp; everything else normal — no unknown
  background class internally). External-server labels include
  suspicious/unknown and are excluded from this protocol.
- Timeline (documented, decisive): internal attacks occur in week1
  (16 portScan, 10 pingScan, 11 DoS, 5 bruteForce) and week2 (8/6/7/7);
  weeks3–4 internal are benign-only. Chronological split week1=train,
  week2=eval therefore gives ~7+7 independent calendar days, both
  partitions benign+attack, from documentation alone. Documented
  artefacts: 1 h missing at DST change 26 Mar 2017 01:00–03:00;
  OpenStack network failure 22 Mar 11:00–14:00 (traffic missing).
- Schema compatibility: rich flow telemetry, no PCAP. Aggregate24 is
  mostly derivable per flow (packets/bytes/avg size/rates/duration);
  adaptations required and frozen in ADR-0083: fwd/bwd ratio from
  internal/external direction of the unidirectional record (not
  bidirectional flow split), syn/ack/rst rate from flag-presence
  (OR-concatenated flags, not counts). Host24 is derivable from flow
  records (host/edge/port/flag behaviour) with packet-level quantities
  approximated flow-weighted; coverage_ratio is degenerate (=1, full
  flow coverage) and mask=1 throughout. Adaptation cost: one new
  feature builder (~a day of careful code + synthetic tests), no
  packet parsing. The adapted schema is **not** numerically identical
  to the CSE schema; the confirmation therefore tests the frozen
  model *form and training protocol* on a fresh environment, not
  zero-shot weight transfer (see ADR-0083 for why transfer is not the
  gated claim).
- Effort: 384 MB archive; extract only internal week1+week2 CSVs,
  hash before parsing, build states, discard raw. Bounded.

### CTU-13 (Stratosphere) — feasible fallback, not selected

13 real botnet captures (2011, CTU university), PCAP + bidirectional
Argus binetflow (StartTime, Dur, Proto, SrcAddr, Sport, Dir, DstAddr,
Dport, State, sTos, dTos, TotPkts, TotBytes, SrcBytes, Label),
botnet/normal/background labels, CC BY per catalogues, ~1.9 GB
tarball extracting to ~76 GB (binetflow ~2.5 GB; stream-extract
only). ≥5 eval captures feasible. Rejected as primary because:
background traffic (the majority) is unlabelled, so benign state
labels are contaminated by construction; botnet label = traffic
from/to infected hosts (includes any benign activity of those hosts);
several scenarios have very few botnet flows (documented counts as low
as tens), making per-capture risk degenerate; attack family is
botnet-only. It remains the named fallback if CIDDS-001 download or
schema fails, under a new amendment ADR before any access.

### UNSW-NB15 — rejected (independent days)

IXIA-generated, 100 GB PCAP, 49-feature CSVs, 9 attack families,
free for academic research with citation. Capture is two runs only
(16 h on 22 Jan 2015, 15 h on 17 Feb 2015). Two independent days
cannot support day-clustered CIs at the ≥5 aim. Rejected.

### UGR'16 — rejected (size, label ambiguity, anonymisation)

Real tier-3 ISP NetFlow, Mar–Jun 2016 calibration (mostly normal
operation) + Jul–Aug 2016 test with injected attacks, weekly files,
packed size ~236 GB, CC-BY-NC per derivative works. Labels are
background/anomaly with acknowledged unknown attack content in
calibration; IPs anonymised with nfanon (host identity retained but
internal/external structure undocumented); unidirectional NetFlow
with the same schema adaptations as CIDDS but at two orders of
magnitude more download/processing for a bounded subset whose attack
days cannot be identified from documentation alone. Rejected on
bounded effort + label semantics.

### IoT-23 — rejected (degenerate state dynamics)

20 malware + 3 benign IoT captures, PCAP + labelled Zeek conn.log,
CC BY, 20 GB full / 8.7 GB flows-only. Captures are single-device
scenarios; benign captures are separate from malware captures;
30 s network-state dynamics of one infected device do not test the
aggregate+host transition claim, and sustained-attack prevalence is
near-constant within malware captures. Rejected.

### Others considered and rejected briefly

Bot-IoT / ToN_IoT / Edge-IIoTset / CICIoT2023: per-attack or
attack-dominated captures, benign separated or prevalence-degenerate,
several very large. ISCX-2012: 7 days total, cannot yield ≥5 eval
days plus a train partition. Kyoto 2006+: honeypot flows, no internal
benign network dynamics. MAWI/CAIDA: no attack labels (CAIDA also
restricted). DARPA 1998/99: synthetic, dated, label semantics not
comparable. NF-* derivatives inherit their parents' limits.

## Selection

CIDDS-001 internal week1 (train) / week2 (eval) is the only candidate
meeting every requirement within bounded effort: untouched, fully
labelled benign+attack in both partitions by documented design,
~7 independent eval days, documented subnets/timeline/artefacts,
citation terms, 384 MB, flow telemetry compatible with an honestly
adapted aggregate24+host24 builder. Its known limits are frozen into
ADR-0083 rather than discovered later: emulated/scripted benign
behaviour (dynamics may be more regular than a real network),
unidirectional-flow schema adaptations, no PCAP (packet-value gate
cannot be retested here and remains FAIL-bound), attack families
limited to scan/DoS/brute-force, internal attackers are two known
developer clients (host-identity leakage is possible in principle;
features contain no host IDs, but fan-out/share features can encode
attacker behaviour — that is the signal under test, disclosed).
