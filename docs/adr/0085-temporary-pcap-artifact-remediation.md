# ADR-0085: Temporary PCAP artifact remediation

Date: 2026-12-27. Status: Accepted (owner decision issued as
"ADR-0084"; that number was already taken by the fresh CIDDS-001
confirmation results, so this record is 0085 to avoid renumbering
published ADRs).

## Discovery

Research Programme 2's packet forensic audit
(`docs/research/packet_research_forensic_audit.md`) found 267
orphaned `_tmp_*.pcap` files totalling 70.922 GiB
(76,151,482,268 bytes) under `data/packet_features_full/`. These
were per-entry temporary captures written by the extract-process-
discard streaming scripts (`scripts/pcap_full_stream.py`,
`scripts/pcap_packet_stream.py`, which name them
`_tmp_{day}_{name}.{pid}.pcap`) that survived the original
extraction instead of being discarded after aggregation. This
contradicted the "raw PCAP was discarded / no raw PCAP retained"
statements in ADR-0042 and `docs/packet-pipeline.md`.

The files were not used in Programme 2 (explicitly excluded as a
biased subset, ADR-0079/0080) and no training, evaluation,
feature-extraction or reproducibility workflow referenced them;
the only code touching the pattern was the forensic diagnostics
glob that counted them.

## Decision and pre-deletion checks

Owner decision 2026-12-27: delete all 267 files, with a hashed
inventory first and deletion stopped if any safety check failed.
No upload, archive or relocation.

Checks performed 2026-12-27, all passed:

- Inventory: 267 files, 76,151,482,268 bytes (70.922 GiB), with
  relative paths, sizes, SHA-256 hashes and modification
  timestamps preserved in
  `reports/cleanup/tmp_pcap_deletion_manifest.json`.
- All matches matched the stream scripts' temporary naming
  pattern; none were source-dataset or canonical PCAP files.
- No running process was using them (`ps`/`lsof` clean, checked
  before inventory and again immediately before deletion).
- Repository grep: no workflow referenced these exact files
  (only the diagnostics counter and documentation mentions).
- Canonical source dataset intact (10 CSE-CIC-IDS2018 CSVs in
  `data/raw/CIC-IDS2018/`) and derived packet-feature artifacts
  present (8 `*_packet_features.npy` + `manifest.json`).
- None of the files were Git-tracked.

## Outcome

Deleted exactly the 267 inventoried files (size re-verified
against the manifest before each removal); nothing else was
deleted, uploaded, archived or relocated. Verification:

- Zero `_tmp_*.pcap` files remain under
  `data/packet_features_full/` (directory now 868 MiB: derived
  features, manifest, failures log, partials).
- 70.922 GiB of temporary captures removed. (Filesystem free
  space rose by less than that over the same window because
  unrelated work was writing concurrently; the manifest total
  is the authoritative reclaimed figure.)
- Derived artifacts unchanged: SHA-256 of all 8
  `*_packet_features.npy`, `manifest.json` and
  `models/registry.json` identical before and after.
- Full test suite: 219 passed.

Raw temporary captures have now been removed. Derived packet
features, experiment reports, checkpoints and manifests remain
intact, and ADR-0042's results stand as recorded; only its
raw-retention statement was inaccurate, corrected by note there
and in `docs/packet-pipeline.md`.
