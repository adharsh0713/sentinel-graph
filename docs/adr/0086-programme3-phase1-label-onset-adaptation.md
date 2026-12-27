# ADR-0086 — Programme 3 Phase 1: label integrity, frozen onset, adaptation protocol

Status: accepted, 2026-12-27. Branch `research/programme3-phase1`.
SIH freeze tag `sih-submission-freeze` (commit `641f3bc`) untouched.
Champion `sentinelnet-ens5-v1` and registry unchanged. No training.

## Problem

Postmortem confirmed: raw label `DDOS attack-LOIC-UDP` missing from
`LABEL_TO_FAMILY`, silently benign in family target; four onset
definitions make onset results incomparable; operating-point transfer
repeatedly failed with no measured local-label budget.

## Evidence before decision

Postmortem label audit §3/§7; full raw-label count of all 10 CSE days;
21 Feb corrected re-aggregation (115 attack bins = presence states,
old cache 45). Binary presence was already correct.

## Decision

1. Map `ddos attack-loic-udp -> ddos` centrally; unknown attack labels
   surface explicitly (`audit_label`/`require_known_labels`, raise in
   family-cache build), never silently benign; family cache v2 key so
   defective v1 cache cannot be reused. Historical metrics preserved.
2. Freeze primary onset: first attack bin after >=20 observed benign
   30 s bins, same day, gaps <20 merge, missing bins break eligibility
   (`src/pipeline/onset.py`). Other definitions sensitivity only.
   Sustained presence and onset remain separate targets.
3. Adopt local-adaptation protocol (`docs/programme3/03_...`): disjoint
   chronological adaptation/evaluation, budgets 0/1/2/3/5 days, fixed
   threshold criterion (<=1 false alarm/benign hour), minimum operating
   point recall >=0.50 at that budget. Specified, not run: no eligible
   untouched environment exists yet.

## Alternatives rejected

- Warning-and-drop unknown labels: the original defect mechanism.
- Next-bin onset as primary: counts flicker/returns as new events.
- Threshold transfer claims: refuted on three external surfaces.

## Expected effect, risks, validation

Family diagnostics for 21 Feb become exact; future onset numbers
comparable; adaptation claim becomes measurable. Risk: corrected family
cache invalidates direct comparison with historical family metrics
(disclosed, preserved separately). Validation: reconciliation table,
14 new tests, full suite, tag/registry hash verification in
`docs/programme3/04_phase1_validation_report.md`.

## Acceptance / failure / reversal

Accept if gates in validation report pass. Reversal only via superseding
ADR with new evidence; historical artifacts never rewritten.
