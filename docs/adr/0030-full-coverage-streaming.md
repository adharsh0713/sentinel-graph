# ADR-0030: Full-coverage host/GNN streaming extraction

Date: 2026-12-16
Status: In progress (resumable runner live; results appended on completion)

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
