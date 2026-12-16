# ADR-0029: R5 cross-dataset validation on CIC-IDS2017

Date: 2026-12-16
Status: Accepted (findings; no generalisation claim)

## Dataset and mapping

CIC-IDS2017, Engelen/Rimmer/Joosen corrected release (WTMC2021),
`dataset.zip` 319 MiB, sha256
`4d535da19795d85376ae1397d161329e3b06fc47d9a5a68cd9be2cd7ecee0f2a`
(matches published checksum; download well under the 5 GiB cap).
UNB CIC states the dataset is publicly available for researchers.
Method: `scripts/cross_dataset_r5.py`, report
`reports/cross_dataset_r5.json`.

2017 columns map onto the 24-feature contract by renaming only
(e.g. `Total Fwd Packet`→`Tot Fwd Pkts`, `Flow Bytes/s`→`Flow Byts/s`,
`SYN Flag Count`→`SYN Flag Cnt`); same CICFlowMeter semantics.
Timestamps carry explicit AM/PM and parse to hours 13–22 (capture
~13:55–22:05 local as recorded); no 12-hour correction applied or
needed — the ADR-0019 flaw is 2018-processed-CSV-specific. States:
967–1,016 per day, 4,808 windows, h1 prevalence 0.183, 153 onsets
(2017 attacks toggle far more than 2018's sustained blocks).
Mismatches: older flow-meter version, different families (PortScan,
Heartbleed present), no PCAP host features (SentinelNet host block
mean-imputed, mask=0, labelled degraded), different capture hours.

## Zero-shot results (2018-trained, 2018-val thresholds unchanged)

| Model | F1 | FPR | ROC | PR | ECE | Episodes | Onsets |
|---|---|---|---|---|---|---|---|
| GRU aggregate | 0.273 | 0.174 | 0.608 | 0.232 | 0.122 | 104 (62 false) | 30/153 |
| SentinelNet host-imputed | 0.348 | 0.274 | 0.635 | 0.275 | 0.186 | 163 (109 false) | 70/153 |
| Persistence h1 | 0.826 | — | — | — | — | — | — |

Per-day h1 F1 (GRU): Tue brute-force 0.563, Wed DoS 0.426,
Thu web/infiltration 0.071, Fri portscan/DDoS/bot 0.283.
Ranking transfers weakly (ROC 0.61–0.64 vs 0.80–0.84 in-domain);
the alert-budget operating point does not transfer at all
(FPR 17–27% vs 5% budget). Onset "catches" at 17–27% FPR are not
early-warning evidence.

In-domain reference (train Mon–Wed, val Thu, test Fri, 2017 only):
GRU F1 0.180, ROC 0.540, FPR 0.037 — Friday families are unseen in
training and Thursday validation is quiet web attacks, the same
family-disjoint disease as 2018 (ADR-0020). Cross-dataset weakness
is therefore partly dataset-split structure, not only domain shift;
but zero-shot FPR blow-up is a genuine transfer failure.

## Verdict

**No generalisation claim.** SentinelGraph models are
CSE-CIC-IDS2018-regime models. Deployment on a new network requires
labelled local data for threshold/calibration setting (consistent
with ADR-0028) and likely retraining. Product language must say
so. Remaining R5 follow-up if pursued: fine-tuning curve vs local
labelled days, and a second dataset with sustained-attack structure.
