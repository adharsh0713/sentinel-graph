# Programme 3 Phase 0 — repository and evidence audit

Date: 2026-12-27. Confidence: CONFIRMED / STRONGLY SUPPORTED / PLAUSIBLE / UNKNOWN.

## Repository state (verified before any change)

| Item | Value |
|---|---|
| Base branch / HEAD | `main` at `977216e` (postmortem commit) |
| Research branch created | `research/programme3-phase1` from `977216e` |
| `sih-submission-freeze` tag object | `6cb2b06d3e83ef3a0f6494c94a1be3649a0380b2` |
| Freeze tag commit | `641f3bcb981a77faeae63cfe404e6a66a708bda3` (HEAD is 1 commit past freeze; freeze not moved) |
| Champion | `sentinelnet-ens5-v1`, registry `champion_id` matches |
| `models/registry.json` SHA-256 | `2aeed05a261c856d09ef3965cab0c8de6a7956363df793b1136e2bbf9791edb6` |
| `models/champion/manifest.json` SHA-256 | `815dde4a8c3de100e9048ddeec044d532e07c3e85ba72e7f2bdcf3180230b15c` |
| Highest ADR | 0085 (next: 0086) |
| Test suite | 219 tests at base; full run recorded in `04_phase1_validation_report.md` |
| Other research branches | none local or remote (only `main`) |
| Working tree | clean except untracked data caches (`data/external_ddos/`, `data/fresh_cidds001_cache/`, `data/lofo_v6_cache/`, `data/residual_stage45_cache/`, `data/world_model_v{3,4,5}_cache/`), untouched |

## Evaluation exposure ledger

| Dataset/surface | Purpose | Previously accessed? | Used for selection? | Valid use now |
|---|---|---|---|---|
| CSE train (14/15/16/20/21 Feb) | Training/development | Yes | Yes | Development only |
| CSE validation (22/23 Feb) | Model/threshold selection | Yes | Yes | Development only |
| CSE exposed test (28 Feb, 1/2 Mar) | Historical reporting | Yes, ~69 configs pre-sealing | Yes | Historical comparison only; never confirmation |
| CIDDS-001 weeks 1-2 | Programme 2 fresh confirmation (form, adapted schema) | Yes, run once per ADR-0083 | No (frozen before access) | Development/reproduction only now |
| CIC-IDS2017 corrected | Zero-shot cross-dataset (ADR-0029) | Yes | No | No untouched confirmation claim |
| CIC-DDoS2019 | External DDoS ranking/adaptation (ADR-0068/0071) | Yes | Partly (adaptation arms) | No untouched confirmation claim |
| CTU-13, UNSW-NB15, UGR'16, IoT-23, Bot-IoT, ToN_IoT, Edge-IIoTset, CICIoT2023, ISCX-2012, Kyoto, MAWI/CAIDA, DARPA | Considered from documentation only | No | No | Candidate fresh surfaces only after eligibility + freeze; not evaluated negatives |

No untouched confirmation surface currently exists in-repo (CONFIRMED).
A new split of any examined dataset is not independent confirmation.

## Evidence inventory

- Labels/mappings: raw `Label` column in 10 CSE day CSVs (`data/raw/CIC-IDS2018/`);
  binary presence `label != Benign` (`src/pipeline/data_pipeline.py:242`);
  family table `LABEL_TO_FAMILY` (`src/pipeline/mitre.py`); family bin caches
  `data/family_labels/*.corrected12h.json` (v1, defective for 21 Feb, see 01).
- Onset definitions: four historical (next-bin, onset-vs-current, precursor
  >=20 benign states, ProbGRU head) — postmortem label audit §3.
- Per-host artifacts: `data/host_graph_full/` (graph + host features, 8 days,
  full coverage), `data/host_packet_features/`; host24 is packet-derived.
  Explicit per-host temporal identity state: not retained as a model contract (UNKNOWN coverage for R3 until Phase 2 audit).
- Packet data: `data/packet_features_full/` derived packet24, 8 days;
  raw temporary PCAP deleted under ADR-0085; pooled packet24 proven
  non-incremental (ADR-0042/0080).
- Flow/host states: `data/states_unified/`, sequences `data/sequences_unified/`,
  splits `data/splits/{train,val,test}`.
- Residual dynamics: `reports/residual_stage45.json`,
  `reports/fresh_confirmation_stage67.json`, caches under `data/residual_stage45_cache/`, `data/fresh_cidds001_cache/`.
- Baselines: matched LR490 (ADR-0054/0055), ridge AR, persistence;
  `reports/logistic_regression_benchmark.json`, `reports/dynamics_controls.json`.
- Timestamps: AST 12-hour flaw corrected ADR-0019; canonical UTC binning in pipeline.
- Ground truth: flow labels only; no stage annotation, no orchestration logs,
  no benign CSE day (CONFIRMED).

## Safe execution base

Branch `research/programme3-phase1` from `977216e`. Freeze tag, champion,
registry, historical reports untouched. Phase 1 = label integrity, onset
freeze, adaptation protocol only. No training.
