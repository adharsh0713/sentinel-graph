# Packet value assessment — Programme 2 final

Date: 2026-12-26/27. Evidence: forensic audit (Stages 0+1), Stage 2
ablations (ADR-0079), architecture decision (ADR-0080), Stage 4
packet residual diagnostic (ADR-0081/0082), Stage 6/7 fresh
confirmation (ADR-0083; CIDDS-001 has no PCAP, so no fresh packet
test was predeclared or feasible). Champion `sentinelnet-ens5-v1`
unchanged; nothing here promotes or deploys anything.

## Verdict

**Packet-value gate: FAIL (bound stands).** No packet representation
tested in this programme demonstrated incremental value conditional
on flow aggregate + host features, on any surface, in any model
class. The serving/challenger architecture remains aggregate24 +
host24 + mask per 30 s state with **no packet stream** (ADR-0080).
This is a bound on the representations tested, not a proof that
packet-level information is useless in principle (audit §8).

## Exists / extracted / consumed / incremental / validated

- **Exists**: yes. The ADR-0038 pooled 30 s packet24 block, C-style
  5 s subwindow summaries (direction, flag transitions, IAT, burst),
  and D packet-event sequences are all defined representations.
- **Extracted**: yes. Packet24 at full coverage (3,558/3,558 entries,
  353.41 GiB pass, 819.7M packets); C/D on a bounded ~1%-coverage
  targeted sample (20 entries, ~1.46 GiB, extract-process-discard).
- **Consumed**: yes. Packet24 in GRU/SentinelNet (ADR-0042), in
  LR/RF/XGB/GRU matched ablations (Stage 2), and in the Stage 4
  linear residual diagnostic; C in GRU and A+C concat; D in an
  event-GRU.
- **Incremental**: **no**, for every form tested. Packet24 B−A was
  negative in all four model classes on both validation days
  (LR −0.010, RF −0.021, XGB −0.014, GRU −0.030 PR-AUC), negative
  without host (F<G), negative under matched elastic regularisation
  (elastic-B 0.226 vs elastic-A 0.234, both days), and negative as a
  dynamics residual input (packet24 −1.5%, C-pooled −2.2%,
  packet+C −4.4% transition MAE). A+C concat was below A in LR and
  GRU. TTL group actively harmful; retransmission value is a
  volume/duplication proxy (H2); frag/scan/proto-mix ~neutral (H4).
- **Validated**: **no**. Nothing packet-derived has shown a
  per-day-consistent incremental gain on any surface, sealed or
  fresh. The C feasibility signal (0.229 PR-AUC alone from ~1%
  sampled-host coverage vs packet-only E 0.159) is a representation
  lead, not validated incremental value: coverage failed its
  predeclared validity bound by ~10×, hosts were biased, per-day
  results were unstable (0.141/0.297), and subwindow ordering
  carried ~no value (shuffle −0.003, reverse −0.000).

## What the negative does and does not prove

It proves: globally pooled 30 s header moments, consumed as extra
channels alongside flow+host, subtract value at this train size and
regime shift — through added variance and redundancy, not absent
signal (packet-only E LR 0.173 vs prevalence 0.150; fitted B models
lean on packet input yet rank worse). It does not prove that
direction-split, per-host, flow-conditioned, or properly covered
sub-state packet features cannot help; those were only probed at
~1% biased coverage. Reopening requires the ADR-0080 criteria:
new ADR frozen before extraction, sealed/fresh surface, coverage
meeting the validity bound, C-form representation, concat fusion
first with coverage-aware gating only after concat succeeds,
matched controls, per-day-consistent incremental PR-AUC with
false alarms/benign-hour not worse.

## Costs that bought this bound

Two full-coverage PCAP passes (~353 GiB each, days of hourly
streaming chunks) plus bounded re-extraction. That cost is not
repeated without the reopening gate. Retained assets: ablation and
bounded-extraction harnesses with manifests, matched-control
discipline (regularisation-matched baselines, per-day paired
deltas), and this negative record at the same prominence as the C
lead.

## Owner decisions pending (packet-specific)

1. **Orphaned `_tmp_*.pcap`**: 267 files, 70.9 GiB in
   `data/packet_features_full/`, contradicting the
   extract-process-discard record in `docs/packet-pipeline.md` /
   ADR-0042. Delete (restore documented state) or formally retain
   as a biased-sample corpus, and correct the docs either way.
   Not used in Programme 2; not deleted here.
2. **C-coverage programme**: whether a future predeclared test of
   C-form features at proper host coverage on a sealed/fresh
   surface is worth its extraction cost. Not started; ADR-0080
   reopening criteria govern.
