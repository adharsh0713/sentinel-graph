# ADR-0030: Full-coverage host/GNN streaming extraction

Date: 2026-12-16
Status: Completed 2026-12-19 (3,558/3,558 entries, coverage 1.0 all 8 days; retrain results in ADR-0037)

## Plan

Extract-process-discard for all per-host entries in the 8 selected
days (3,558 entries, 353.4 GiB compressed): HTTP-Range fetch one
entry, decompress to temp, aggregate sufficient statistics for
ADR-0023 host-packet features and the host graph, delete raw, keep
partial aggregate. 4 parallel streams, largest entries first,
resumable via partials + manifest
(`data/host_graph_full/manifest.json`, gitignored aggregates).
Peak disk = one temp entry per worker + partials (observed <1 GiB
early; largest single entry 4.0 GiB uncompressed among selected days
except Wed-21, which is excluded). Runner:
`scripts/pcap_full_stream.py`; merge: `scripts/pcap_full_merge.py`
(reconstructs exact host features + graph npz, coverage reported per
day, never faked). An hourly keeper cron
(`sentinelgraph-pcap-stream`) relaunches the runner if it dies and,
on completion, merges, retrains GNN + SentinelNet/GRU+host at full
coverage, and removes itself.

Measured end-to-end rate is bandwidth-bound (~3–4 MiB/s aggregate),
so full coverage is a ~25–30h wall-clock job. Capture-observed
counting (no dedup), consistent with ADR-0017/0023.

## Progress log

- 2026-12-16 evening: runner + merge built and proven on smallest
  entries; merge validated on partials (coverage fractions reported
  correctly). Streaming relaunched after a service restart killed
  the first attempt; partials made resume lossless.
- 2026-12-17: stall at 181/3,558 — largest-first scheduling retried
  the same truncating ~350 MiB entries first every chunk (drops land
  ~5 MiB short of complete; restart-from-scratch re-failed at the
  same place), and the time-budget check only fired on successes, so
  all-failure chunks burned their whole budget. Fix: smallest-first
  by default, per-entry failure counts persisted in
  `data/host_graph_full/failures.json` deferring previously-failed
  entries to the end of the queue, HTTP Range resume inside
  `stream_entry` (same decompressor, CRC/size verification
  unchanged), budget checks on every result, single-instance lock,
  manifest counts self-healed from partials at startup. Progress
  resumed immediately (181 -> 287+ partials within the hour).
- 2026-12-19: streaming completed (3,558/3,558, failures empty).
  Merge rewritten to exact sufficient statistics after the dict-merge
  OOM-killed at full coverage (6 GiB); coverage 1.0 every day,
  475 nodes. Full-coverage retrains (GRU+host, SentinelNet, temporal
  GNN; locked protocol) recorded in ADR-0037; keeper cron removed.
