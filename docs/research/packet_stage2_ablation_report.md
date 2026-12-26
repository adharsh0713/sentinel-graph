# Packet Research Programme 2, Stage 2 — controlled ablations report

Date: 2026-12-26. Protocol predeclared in ADR-0079 (committed before any
Stage 2 training). Champion `sentinelnet-ens5-v1` untouched, no
promotion. Exposed test days 28 Feb–2 Mar 2018 were never loaded.
Everything below is exploratory dev evidence: train = packet-covered
14/15/16 Feb (2,818 sequences), validation = 22/23 Feb (2,171
sequences, web-attack regime, inverted vs train, ADR-0052). Windows
10 × 30 s, targets attack presence at 30/60/120/300 s, primary metric
sustained-risk PR-AUC mean over horizons (h1 prevalence 0.150).
Day-clustered CIs over 2 validation days are degenerate by construction
(e.g. A-LR bootstrap CI [0.182, 0.284] is just the two per-day values);
per-day values are the honest comparison unit and are reported
throughout. No early-warning, MITRE, or calibration claim is made.

Status vocabulary: packet features **exist** and were **extracted**
(ADR-0038/0042) and are **consumed** in arms B/E/F below. The question
was **incremental** value conditional on flow+host, and **validated**
incremental value. Stage 2 finds no validated incremental value for
the 30 s pooled packet block; see C feasibility for the one open lead.

Artifacts: `scripts/packet_stage2_ablations.py` →
`reports/packet_stage2_ablations.json`;
`scripts/packet_stage2_cd_feasibility.py` →
`reports/packet_stage2_cd.json` (manifest included);
post-hoc controls `scripts/packet_stage2_controls.py` →
`reports/packet_stage2_controls.json` (labelled post-hoc wherever used).

## 1. Matched ablations A/B/E/F/G

GRU arms share projection-to-32 + identical 2-layer GRU-64 (parameter
counts 44.8k–46.4k across arms, reported in JSON), 5 seeds, ensemble
mean. Tabular arms are flattened 10 × channels, one model per horizon.

| Arm | LR | RF | XGB | GRU ens5 (per-seed sd) |
|---|---:|---:|---:|---:|
| A flow+host+mask (49ch, LR=490) | 0.215 | 0.214 | 0.218 | 0.268 (0.017) |
| B A+packet24 (73ch) | 0.205 | 0.193 | 0.203 | 0.238 (0.016) |
| E packet-only (24ch) | 0.173 | 0.139 | 0.142 | 0.159 (0.010) |
| F flow+packet+mask (49ch) | 0.188 | 0.155 | 0.162 | 0.206 (0.020) |
| G flow+mask (25ch, context) | 0.195 | 0.167 | 0.172 | 0.214 (0.013) |

Paired B−A deltas (mean horizons): LR −0.010 (22 Feb −0.004,
23 Feb −0.048), RF −0.021 (−0.016/−0.026), XGB −0.014 (−0.015/−0.016),
GRU −0.030 (−0.044/−0.070). The packet block hurts in every model
class, on both validation days, at nearly every horizon (only LR
300 s is +0.001). This is on the clean covered-train surface, so the
ADR-0042 negative is not explained by the 20/21 Feb imputation defect.

Two further readings:

- **Host beats packet at equal dimension**: F (49ch) < A (49ch) in all
  classes; and packet hurts even without host redundancy to blame:
  F < G (flow-only) in all classes (LR 0.188 vs 0.195, GRU 0.206 vs
  0.214). Whatever the pooled block encodes, as constructed it is
  net-negative input at this train size/regime shift.
- **Packet-only carries some signal** (E LR 0.173 vs prevalence
  0.150) but with poor operating characteristics: E-LR h1 FPR at 0.5
  is 0.341 (40.9 false alarms/benign-hour proxy), ECE 0.266; E-GRU
  FPR 0.225. Existence of signal ≠ incremental value.
- Brier/ECE do not rescue B on ranking, but note B-LR Brier 0.179 <
  A-LR 0.188 and B-RF ECE 0.046 < A-RF 0.090: packet input shifts
  scores up on attack states (see transition analysis) while worsening
  rank separation. No calibration claim either way (2 val days).

Sensitivity (full 5-day train, 20/21 imputed, ADR-0042 handling):
A LR 0.187 / GRU 0.184; B LR 0.178 / GRU 0.174. Adding the DDoS train
days hurts validation transfer for both arms (regime shift), and B<A
again. The imputation defect was real but not the cause of the
negative.

## 2. Audit ranked probes

**Probe 1 — volume-residualised retransmission (H2).** A+raw retrans
LR 0.218 (+0.003 vs A), A+residualised retrans 0.214 (−0.002 vs A).
Pooled reading supports H2 (retrans value is volume/duplication
proxy). Per-day neither is consistent: raw +0.016 on 22 Feb / −0.018
on 23 Feb; residualised +0.015 / −0.035. H2 is supported as the
pooled explanation; no retrans variant shows per-day-consistent
incremental value, so none is retained.

**Probe 2 — regularised/subset (H3).** Mechanical subset rule (train
only) dropped 5 features (`log_window_max` modal 0.99; frag group
zero-frac 0.59–0.78; `payload_zero_frac` host Spearman 0.85), kept 19:
LR 0.207 — recovers part of B's drop (0.205) but stays below A
(0.215). Elastic-net LR on B, C=0.03 chosen by leave-one-train-day-out
CV (never validation; LODO PR-AUC 0.55–0.78 across grid, train regime
far easier than validation): val 0.226, above plain A-LR 0.215 pooled,
but per-day inconsistent (22 Feb 0.196 vs A 0.182; 23 Feb 0.254 vs A
0.284) and confounded — elastic also shrinks flow/host coefficients.
The post-hoc elastic-on-A control (§6) resolves the confound against
packet attribution. No regularised packet variant is per-day
consistent or above its matched no-packet control.

## 3. Group permutation and leave-one-group-out

Conditional permutation within validation day (20 reps, mean PR-AUC
drop; negative = permuting improves):

| Group | LR-B | GRU-B ens5 | LOGO LR (B=0.205, A=0.215) |
|---|---:|---:|---:|
| ttl | −0.010 | −0.008 | 0.213 |
| window | +0.005 | −0.003 | 0.204 |
| frag | −0.000 | +0.001 | 0.206 |
| payload | −0.006 | +0.028 | 0.213 |
| scan | −0.000 | +0.011 | 0.206 |
| retrans | +0.015 | −0.001 | 0.205 |
| proto_mix | 0.000 | −0.004 | 0.206 |
| ALL_PACKET | +0.012 | +0.026 | — |

TTL is actively harmful in both classes (permuting helps; removing it
recovers B-LR to 0.213, near A). Payload removal likewise recovers to
0.213. Frag/scan/proto-mix are ~neutral. The fitted B models do lean
on packet input (ALL_PACKET permutation drop +0.012/+0.026) yet remain
worse than A — the Stage 1 pattern replicated across classes: some
validation-aligned structure is extracted, at higher variance cost.
Group value is model-class-dependent (retrans for LR, payload/scan
for GRU), which is itself a sign of unstable, regime-specific fitting
rather than robust conditional information.

## 4. Transition ablations (predeclared groups/weights, ADR-0079)

Groups by (last observed attack, +1 attack): sustained-benign n=1,653,
onset n=193, offset n=193, sustained-attack n=132. Composite =
weighted Brier, weights onset 0.40 / sustained-attack 0.30 / offset
0.20 / sustained-benign 0.10, fixed before running. A-group Brier is
flow/host error; B−A delta is packet-attributable error change.

GRU composite Brier: B better than A at every horizon (30 s 0.570 vs
0.609; 60 s 0.390 vs 0.418; 120 s 0.370 vs 0.396; 300 s 0.345 vs
0.373), driven by sustained-attack (delta −0.04…−0.10) and onset
(−0.01…−0.03) groups, paid for in sustained-benign (+0.014…+0.027).
LR composite: B better at 30/60 s, worse at 120/300 s. Interpretation:
packet input raises scores broadly — helping Brier where attacks
persist/start, hurting benign separation and therefore PR-AUC/FPR
(B-GRU h1 FPR 0.031 vs A-GRU 0.012; 3.8 vs 1.5 false
alarms/benign-hour proxy). This is a score-shift effect, not evidence
of early warning: onset here is attack starting in the next state,
scored after observing the current one, on flickering web-attack
labels. No lead-time claim.

## 5. Arms C and D — bounded re-extraction feasibility

Targeted extract-process-discard from the official bucket, dev days
only, sample rule fixed before extraction: per day the entries nearest
the 20/40/60/80th compressed-size percentiles, ≤128 MiB each, 20
entries total, ~1.46 GiB downloaded, raw deleted per entry, manifest
in `reports/packet_stage2_cd.json`. The 267 orphaned `_tmp_*.pcap`
were not used and not deleted (owner decision pending).

Coverage: 0.80–1.05% of capture packets per day (median 225–426
sampled packets/state; 25–41% of states ≥500 sampled packets;
subwindows 92–100% non-empty). The predeclared validity bound (≥10%
packets and ≥80% states ≥500) **failed by an order of magnitude**, as
expected for any bounded sample: C/D are feasibility + shuffle
diagnostic only, not matched ablations, and no incremental claim is
made from them. Sampled hosts are a size-stratified but still biased
subset (4 of ~450 hosts/day; attacker/victim inclusion unknown and
not selected on).

- **C (5 s subwindows, 6 ordered summaries/state, 24 features:
  intensity, flag fractions + flag-transition rate, handshake proxy,
  IAT mean/CV, 100 ms burst share, distinct ports/srcs/dsts, TTL,
  window, payload, proto mix, internal/external direction)**:
  60-step GRU ens5 PR-AUC **0.229** (per-seed 0.194–0.246; per-day
  22 Feb 0.141 / 23 Feb 0.297) from ~1% of packets, vs E packet-only
  GRU 0.159 and A GRU 0.268. Direction-split/transition/IAT content
  at 5 s from a handful of hosts carries materially more signal than
  the full-coverage pooled 30 s block. But per-day instability is
  large, hosts are biased, and this is not incremental evidence.
- **Temporal shuffle/reverse**: shuffling subwindow order within
  states 0.225 (−0.003), reversing 0.228 (−0.000). At this coverage,
  subwindow *ordering* carries ~no measured value; the content of the
  summaries does. A multi-rate/sequence architecture is therefore not
  earned by C; pooled subwindow summaries are the candidate form.
- **D (bounded packet-event sequence, ≤64 events/state, event GRU →
  state GRU, 3 seeds, 8 epochs after effort cap)**: 0.188
  (0.179–0.185). Above E, below C, far more compute per state.
  Event-sequence modelling is not earned at this coverage/effort.

## 6. Post-hoc controls (exploratory, not predeclared)

Two controls were run after the primary results, labelled post-hoc
exploratory, to check confounds before Stage 3:

- **Elastic-net on A** (identical LODO selection; C=0.03 chosen for
  both arms): val **0.234** (22 Feb 0.202 / 23 Feb 0.271), above
  elastic-B 0.226 (0.196/0.254) on both days and above plain A-LR
  0.215. The probe-2 elastic "recovery" is therefore a
  regularisation effect on flow/host features, not packet-attributable:
  like-for-like under matched regularisation, packet still hurts
  (−0.008 pooled, both days). H3 verdict updated accordingly in §7.
- **A+C pooled concat feasibility** (state mean+max of C summaries,
  48 extra channels, ~1% sampled-host coverage): LR 0.199, GRU ens5
  0.236 (per-seed 0.193–0.270) — both below A (0.215/0.268), GRU
  per-day 0.183/0.343 vs A 0.250/0.339. Even the C content, in concat
  fusion at this coverage/bias, shows no incremental value. This does
  not falsify C at proper coverage; it removes any basis for adopting
  it now.

## 7. Hypotheses

- **H1 (representation)**: partially supported. Pooled 30 s moments
  are net-negative in every class/surface; C-style content
  (direction, transitions, IAT, burst at 5 s) shows feasibility
  signal from 1% coverage where the pooled block shows none
  incrementally. Not validated: no unbiased-coverage incremental test
  exists.
- **H2 (retrans = volume proxy)**: supported pooled; no
  per-day-consistent retrans value in any form.
- **H3 (added-input variance)**: partially supported as mechanism,
  rejected as rescue. Subset and LOGO ttl/payload removal recover part
  of the pooled drop; elastic regularisation recovers all of it
  pooled — but the §6 control shows the same regularisation improves
  A more (0.234 vs 0.226), so under matched regularisation the packet
  block still subtracts value. Variance explains why plain B < plain
  A by as much as it does; it does not reveal hidden packet signal.
- **H4 (scan/TTL/frag no conditional value at 30 s pooling)**:
  supported for TTL (harmful) and frag (neutral/unmeasured); scan
  mixed by class, ~neutral overall.

## 8. Uncertainty and limits

2 validation days (web regime, inverted), 3 packet train days (no
DDoS/infiltration/botnet packet support), label/feature support
mismatch (flow-start labels vs packet presence), C/D host-selection
bias at ~1% coverage, elastic saga convergence at max_iter 1500, GRU
fixed 25 epochs with no validation checkpoint selection. Every number
is exploratory. The strongest supported claims are negative and
specific: *the ADR-0038 pooled 30 s packet block, consumed as extra
channels, does not add validated incremental value conditional on
flow+host on this dev surface, in any of four model classes* — and
the C feasibility signal is a lead for a future predeclared test, not
a result.

## 9. Next

Stage 3 architecture decision in
`docs/research/packet_aware_architecture.md` + ADR-0080. Owner
decisions pending: delete vs formally retain the 267 orphaned
`_tmp_*.pcap` (70.9 GiB); whether a future predeclared C-coverage
programme (proper host coverage, sealed surface) is worth its cost.
