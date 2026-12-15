# ADR-0007: Chunked low-memory ingestion and reproducible setup

Date: 2026-12-15
Status: Accepted

## Context
The canonical pipeline loaded each day CSV fully into memory. That survived
the 8 smaller days but 20 Feb is a 3.8 GiB CSV; on a normal laptop (or this
7.8 GB VM) it would be killed. The repo also had no data-download path, no
frontend/package.json, and unpinned dependencies — recreating the project on
a fresh machine was a headache by construction.

## Decision
- Ingestion reads CSVs in chunks, only the ~19 columns the pipeline uses,
  aggregates each chunk to 30s states, and merges aggregates exactly (sums
  add, maxes max, means flow-count-weighted). Peak memory stays in the
  hundreds of MB; results are identical to whole-file processing.
- scripts/download_data.py fetches all 10 processed days from the official
  UNB/CIC public AWS bucket, resumable, size-verified, handling the official
  "Thuesday-20-02-2018" misspelling by saving it as Tuesday-20-02-2018.
- Dependencies are pinned to the environment that produced the metrics.
- Demo path (checkpoint + sample CSVs) needs no dataset download; only
  retraining does. Both paths are documented as one-command flows.

## Alternatives considered
- Bigger machine / swap: treats the symptom; every future cloner hits the
  same wall.
- Shipping prebuilt sequence tensors in git: small (~10 MB) but redistributes
  derived dataset content; the download script is cleaner.

## Consequences
The chunked path becomes canonical and must be covered by a test proving
chunked and whole-file states match on a sample day.
