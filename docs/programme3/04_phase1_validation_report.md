# Programme 3 Phase 1 — validation report and decision

Branch `research/programme3-phase1`. No model training. Phase 2/3 not begun.

## Acceptance gates

| Gate | Verdict | Evidence |
|---|---|---|
| LOIC-UDP corrected per authoritative semantics | PASS | `ddos attack-loic-udp -> ddos`; 21 Feb corrected 115 attack bins = 115 presence states (old cache 45) |
| Unknown labels cannot silently become benign | PASS | `audit_label` unknown_attack binary=1 family=None; `require_known_labels` raises; family build raises; cache v2 key |
| Label reconciliation complete | PASS | Full count all 10 days in `01_label_integrity_audit.md`; no other unknown/discarded attack labels; 59 repeated-header rows handled separately |
| One primary onset definition frozen, reproducible | PASS | `02_onset_target_specification.md` + `src/pipeline/onset.py` + tests |
| Sustained presence vs onset separate | PASS | Distinct targets specified; sensitivity definitions labelled |
| Adaptation protocol disjoint periods | PASS (specified) | `03_local_adaptation_protocol.md`; not run, no eligible untouched environment (CONFIRMED) |
| Tests pass | PASS | 233 passed (219 base + 14 new), 2 pre-existing warnings |
| Champion/registry/SIH freeze unchanged | PASS | Tag commit `641f3bcb981a77faeae63cfe404e6a66a708bda3`; registry SHA-256 `2aeed05a...1edb6`; manifest SHA-256 `815dde4a...15c`, verified before/after |

## Evidence classification

- CONFIRMED: defect mechanism and scope (family target only, binary
  unaffected); reconciliation counts; no other unknown labels; no
  untouched confirmation surface in-repo.
- STRONGLY SUPPORTED: LOIC-UDP family assignment from dataset semantics;
  onset definition defensible from flow-label sharpness.
- PLAUSIBLE: empty bins are true zero traffic (capture-alive unproven).
- UNKNOWN: host-scoped onset, packet-level precursors, adaptation
  label budget in a real new environment.

## Claim change

SentinelGraph can now state exact family-label integrity for CSE and one
comparable onset event definition. It still cannot claim early warning,
MITRE stage accuracy, packet increment, calibrated probabilities, or
operating-point transfer. Champion claim unchanged: sustained-risk only.

## Next action (not begun)

Owner review of Phase 1, then approve/reject Phase 2 preregistration and
confirm an eligible confirmation surface. Without one, Phase 2 is
exploratory-only and no predictive claim may be made.
