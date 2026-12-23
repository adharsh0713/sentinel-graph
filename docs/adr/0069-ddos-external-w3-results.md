# ADR-0069: W3 external DDoS resolution — results

Date: 2026-12-23
Status: Accepted (results of ADR-0068 predeclared protocol +
two amendments; CSE-CIC test sealed throughout; no promotion)

Report: `reports/ddos_external.json`. Scripts:
`scripts/ddos_external.py`, `scripts/ddos_external_dann.py`.
Tests: `tests/test_ddos_external.py` (5/5).

## Dataset (Exp B source + parity)

CIC-DDoS2019 (Sharafaldin et al., ICCST 2019,
DOI 10.1109/CCST.2019.8888419), chosen over CICIoT2023 /
UNSW-NB15 on attack days + schema (ADR-0068 table). Official
download form-gated; licence permits mirroring with citation.
Mirror: `huggingface.co/datasets/bencorn/CICDDoS2019`
whole-day zips, sizes exact vs HF API, member sizes exact vs
second mirror (`baalajimaestro/CICDDoS2019`); no publisher
checksum exists to verify against — sha256 of what was used:
`CSV-03-11.zip` (918,815,761 B)
`a81d8ce59a819d13e6bfea4e4812d6d144d0572b6d2c42d8e0c0a8cf1c26c263`,
`CSV-01-12.zip` (2,330,434,641 B)
`d5224f73b59f2be783b620bc7046f4bf467c1fe226cfdbc036359ab40f32930d`.
Zips/CSVs discarded after state build (extract-process-discard);
30s states + audits kept in `data/external_ddos/` (not to be
committed; `*.npz` gitignored, audit JSONs need coordinator
exclusion).

| Day | States | Flows | Benign flows | Attack-state prev. | Labels |
|---|---|---|---|---|---|
| 2018-11-03 | 998 | 19,881,726 | 52,561 | 0.970 | Syn, UDP, MSSQL, NetBIOS, LDAP, Portmap, UDPLag |
| 2018-12-01 | 960 | 50,063,112 | 56,863 | 0.999 | TFTP, DrDoS_DNS/SNMP/MSSQL/NetBIOS/SSDP/LDAP/UDP/NTP, Syn, UDP-lag, WebDDoS |

2018-12-01 totals match published dataset totals exactly
(50,063,112 flows, 56,863 benign). Exact-duplicate flows
dropped: 482,799 (Nov) / 0 (Dec). Timestamps ISO 24h,
09:18–17:36, no 12h correction. Parity criteria (ADR-0068):
**PASS** — all 24 aggregate inputs by rename, same builder,
synthetic 2018-vs-2019-name parity unit test identical,
both classes/day, 979/941 h1 windows. Host24 flow-derived
(internal = 192.168.50.0/24): distinct/new/fan/edge/port
features computed; `small_packet_frac`/`burstiness_cv`/
`syn_noack_frac` approximated from flows;
`coverage_ratio`=1 by construction (training full-coverage
median is 2.0 clipped — named shift). Distribution shift is
large regardless: e.g. `byte_rate_mean` median 4.96M/11.06M
external vs 0.19M CSE-CIC train; `log_distinct_src_all`
median ~2.2–2.3 vs 7.2 (reflection endpoints, few reflectors
vs 2018 host population).

**Identification bound (amendment):** any-attack-in-bin labels
saturate — benign h1 windows 28 (Nov) and 1 (Dec), both days
low-support by the predeclared flag. Primary ROC/F1 below are
the decision surface but rest on 29 benign windows; F1@0.5
has a trivial alarm-all ceiling (~0.99). Intensity≥0.5
sensitivity (prevalence 0.40/0.60) is the better-identified
ranking read.

## Exp A: within-family transfer (h1, 3-seed ensemble)

| Arm | ROC Nov / Dec | ROC pooled [day-CI] | F1@0.5 pooled [day-CI] | Alarm |
|---|---|---|---|---|
| A1 SentinelNet49 full-train (primary) | 0.577 / 0.821 | 0.660 [0.577, 0.821] | 0.000 [0, 0] | 0.000 |
| A2 GRU24 aggregate-only | 0.608 / 0.599 | 0.641 [0.599, 0.641] | 0.013 [0, 0.025] | 0.006 |
| A3 SentinelNet49 no-DDoS train | 0.579 / 0.807 | 0.618 [0.579, 0.807] | 0.000 [0, 0] | 0.000 |

Sensitivity (intensity≥0.5 ROC Nov/Dec, day-CI):
A1 0.690/0.767 [0.690, 0.767], Spearman 0.35/0.62;
A2 0.664/0.755; A3 0.649/0.747. Seeing 2018 DDoS (A1 vs A3)
helps slightly; host block (A1 vs A2) helps on Dec, not Nov.

Reading: **ranking transfers weakly, operating point does
not transfer at all** — zero-shot scores never reach 0.5
(A1 alarm rate exactly 0). This is the ADR-0029 pattern
again, sharper: not inversion (LOFO unseen-DDoS ROC
0.33–0.46 does not reproduce externally; even family-unseen
A3 ranks >0.5), but calibration/threshold collapse under
volume/schema shift. The 2 CSE-CIC DDoS days were
idiosyncratic in the inversion; external DDoS ranking is
positive but weak, and the primary CI is a 29-benign-window
bound, not a precise estimate.

## Exp C: 1-day adaptation (eval other day, both directions)

| Arm | ROC Nov / Dec | ROC pooled [day-CI] | F1@0.5 [day-CI] | ΔROC vs A1 [paired day-CI] |
|---|---|---|---|---|
| C1 fine-tune 1 day | 0.597 / 0.727 | 0.682 [0.597, 0.727] | 0.265 [0.153, 0.365] | −0.007 [−0.095, +0.022] |
| C2 local-train 1 day | 0.635 / 0.781 | 0.477 [0.477, 0.781] | 0.992 [0.985, 0.999] | −0.090 [−0.183, +0.057] |

Sensitivity ROC: C1 0.665/0.753, C2 0.671/0.763.
Fine-tuning mainly rescues the operating point (alarm
0 → 0.15, F1 0 → 0.27), not ranking (ΔROC CI includes 0).
C2's F1 0.992 is the alarm-all ceiling (alarm rate 1.000,
FPR 1.000) — not evidence of detection; its ranking is
comparable to C1 on sensitivity surface.

## DANN (trigger met; amendment predeclared before run)

ROC Nov/Dec 0.623/0.888, pooled 0.789, day-CI
[0.623, 0.888]; F1@0.5 0.424 [0.133, 0.639]; paired
ΔROC vs A1 +0.094 [0.046, 0.129], ΔF1 +0.404
[0.133, 0.639]. **But** sensitivity ROC 0.629/0.683 is
worse than A1 (0.690/0.767) and Spearman drops
(0.25/0.42 vs 0.35/0.62): the primary-surface gain is
carried by the 29 benign windows and does not survive the
better-identified surface. DANN is therefore **not**
evidence of improved transfer; it is re-eligible in
principle and was run, with a negative/bounded result.
Do not adopt; do not tune lambda on this surface.

## G3 verdict

Per ADR-0068 decision table: **transfers** (A1 ROC day-CI
lower bound 0.577 > 0.5) — with the bound stated in the
same breath: weak ranking (pooled ROC 0.66 primary /
0.69–0.77 sensitivity), zero-shot operating point dead
(F1@0.5 = 0, alarm 0), primary CI resting on 29 benign
windows across 2 days. Not inversion; not "requires
adaptation" for ranking, but **adaptation is required for
any usable alert threshold** (C1: F1 0.27 after 1 labelled
day, ranking unchanged). LOFO DDoS inversion is best read
as 2-day idiosyncrasy + unseen-family effect inside
CSE-CIC, not a general DDoS law. No generalisation claim
beyond this: deployment on a new network still requires
labelled local data for threshold/calibration (ADR-0029
stands), now with external evidence that 1 day partially
rescues the operating point. What would tighten the bound:
external days with substantial benign-only periods (this
dataset's schedule saturates attack labels), or
intensity-labelled evaluation as primary in a future
pre-registration.

Incidents: day-2 build OOM-killed once (dedup/host sets),
fixed with hashed-IP int encoding + numpy dedup; SIGTERM
once at 67 min, fixed with per-member checkpoint/resume;
both rerun to completion, results above from completed runs.
