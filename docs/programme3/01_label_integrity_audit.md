# Programme 3 Phase 1 — label integrity audit (R1-A)

## Defect

Raw CSE-CIC-IDS2018 label `DDOS attack-LOIC-UDP` (singular "attack",
Wednesday-21-02-2018, 1,730 flows) was absent from `LABEL_TO_FAMILY`
(which had plural `ddos attacks-loic-udp`). `family_for_label` returned
None and `family_counts_for_day` dropped it, so ~70 bins were
family-target benign while presence-target attack (CONFIRMED, postmortem
label audit §7; reproduced below).

Taxonomy: the label names a LOIC UDP flood on the DDoS day alongside
`DDOS attack-HOIC`; dataset semantics and the existing HOIC/LOIC-HTTP
mappings place it in family `ddos`. This is documented dataset semantics,
not a string guess alone: same tool family, same capture day, volumetric
flood behaviour (STRONGLY SUPPORTED; no independent re-annotation exists).

## Fix (ADR-0086)

- `src/pipeline/mitre.py`: added `"ddos attack-loic-udp": "ddos"`;
  `canonical_label` (strip/casefold/single-space); `audit_label` returns
  original/canonical/family/binary_attack/status, unknown attack =>
  binary 1, family None, status `unknown_attack`, never benign;
  `require_known_labels` raises on unmapped attack labels.
- `scripts/train_family_classifier.py`: unknown labels now raise instead
  of warning-and-drop; family cache key bumped to
  `.corrected12h.v2.json` so the defective v1 cache cannot be reused
  (v1 files preserved on disk, historical metrics unchanged).
- Binary presence vs family remain separate: binary was already correct
  (`label != Benign`), so champion/sustained-risk targets and metrics are
  unaffected. Only the family target/diagnostics change.

## Reconciliation (raw label counts, all 10 days, counted 2026-12-27)

Repeated-header rows (`Label`, 59 total across 16 Feb/28 Feb/1 Mar) are
dropped by `clean_flows` and listed separately; they are not attack labels.

| Split | Day | Raw label | Count | Binary | Canonical family | Mapping |
|---|---|---|---:|---:|---|---|
| train | 14 Feb | Benign | 667,626 | 0 | benign | mapped |
| train | 14 Feb | FTP-BruteForce | 193,360 | 1 | brute_force | mapped |
| train | 14 Feb | SSH-Bruteforce | 187,589 | 1 | brute_force | mapped |
| train | 15 Feb | Benign | 996,077 | 0 | benign | mapped |
| train | 15 Feb | DoS attacks-GoldenEye | 41,508 | 1 | dos | mapped |
| train | 15 Feb | DoS attacks-Slowloris | 10,990 | 1 | dos | mapped |
| train | 16 Feb | DoS attacks-Hulk | 461,912 | 1 | dos | mapped |
| train | 16 Feb | Benign | 446,772 | 0 | benign | mapped |
| train | 16 Feb | DoS attacks-SlowHTTPTest | 139,890 | 1 | dos | mapped |
| train | 20 Feb | Benign | 7,372,557 | 0 | benign | mapped |
| train | 20 Feb | DDoS attacks-LOIC-HTTP | 576,191 | 1 | ddos | mapped |
| train | 21 Feb | DDOS attack-HOIC | 686,012 | 1 | ddos | mapped |
| train | 21 Feb | Benign | 360,833 | 0 | benign | mapped |
| train | 21 Feb | DDOS attack-LOIC-UDP | 1,730 | 1 | ddos | **was unmapped, now mapped** |
| val | 22 Feb | Benign | 1,048,213 | 0 | benign | mapped |
| val | 22 Feb | Brute Force -Web | 249 | 1 | web | mapped |
| val | 22 Feb | Brute Force -XSS | 79 | 1 | web | mapped |
| val | 22 Feb | SQL Injection | 34 | 1 | web | mapped |
| val | 23 Feb | Benign | 1,048,009 | 0 | benign | mapped |
| val | 23 Feb | Brute Force -Web | 362 | 1 | web | mapped |
| val | 23 Feb | Brute Force -XSS | 151 | 1 | web | mapped |
| val | 23 Feb | SQL Injection | 53 | 1 | web | mapped |
| test (exposed) | 28 Feb | Benign | 544,200 | 0 | benign | mapped |
| test (exposed) | 28 Feb | Infilteration | 68,871 | 1 | infiltration | mapped |
| test (exposed) | 1 Mar | Benign | 238,037 | 0 | benign | mapped |
| test (exposed) | 1 Mar | Infilteration | 93,063 | 1 | infiltration | mapped |
| test (exposed) | 2 Mar | Benign | 762,384 | 0 | benign | mapped |
| test (exposed) | 2 Mar | Bot | 286,191 | 1 | botnet | mapped |

No other unknown, discarded, or silently misclassified attack labels
exist in the 10 day files (CONFIRMED by full count). `Infilteration`
(dataset spelling) and `Infiltration` both map to infiltration.

## Corrected diagnostic (21 Feb, no retraining)

Re-aggregating Timestamp+Label with corrected clock and mapping:
308 bins, **115 attack bins, 115 ddos bins**, exactly reconciling with
115 presence-attack states. Old v1 cache: 45 attack bins. The 70-bin gap
is fully explained by LOIC-UDP. Historical family metrics
(`reports/family_mitre_metrics.json`) are preserved as originally
computed; corrected family training/evaluation is future work, not done here.
