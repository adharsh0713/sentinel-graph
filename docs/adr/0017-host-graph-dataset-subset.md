# ADR-0017: Host-graph dataset from range-extracted PCAP subset (R3)

Date: 2026-12-15
Status: Accepted (subset benchmark; not full-coverage)

## Inventory (scripts/pcap_inventory.py, central directories only)
Each day's official `pcap.zip` is 36–55 GiB with ~440–450 per-host capture
entries; median entry 42–91 MiB compressed. Full archives are never
downloaded. Tuesday-20-02 is RAR and excluded. Wednesday-21-02's
server-subnet subset alone is 2.2 GiB and is excluded this run.

## Selection (scripts/pcap_extract_hosts.py)
All `UCAP172.31.69.*` server-subnet host captures (includes 172.31.69.25,
the consistently largest capture, and 172.31.69.27, which spikes only on
the 23 Feb web-attack day) plus the 15 cheapest host captures common to
all selected days. Days: train 14/15/16 Feb, validation 22/23 Feb,
test 28 Feb/1/2 Mar — a 3/2/3 subset of the locked 5/2/3 split.
Entries fetched by HTTP Range, CRC32 and size verified; manifest in
reports/pcap_extraction_manifest.json. Total selected compressed size is
recorded there (cap 10 GiB; actual well under).

## Coverage limits (must accompany any result)
- Host coverage is a subset (~23 capture hosts/day plus their peers), not
  the full ~440-host network. Windows/states are complete for the 8 days;
  hosts are not.
- Packet counts are capture-observed without cross-capture deduplication
  (bounded double-count for internal-internal traffic inside the subset).
- Labels are the existing global state labels; there is no per-host
  ground truth.
- Timestamp alignment (verified 2026-12-15): processed-CSV timestamps are
  AST (UTC-4) on a 12-hour clock — afternoon flows are recorded as
  01:00-05:00, so the state grid orders afternoon before morning. PCAP
  epoch -> AST -> 12-hour wrap mapping gives packet-profile correlation
  0.93-0.94 with the state grid on 14/15 Feb. The builder uses this fixed
  mapping and records correlation per day.
- Implication beyond R3: champion sequences inherit the scrambled
  afternoon-before-morning ordering (consistent across splits, but
  adjacency at the wrap boundaries is false). Fixing the state ordering
  and retraining is a separate owner decision; not done in this run.
- Any GNN result is a subset-coverage challenger result, compared with the
  champion on the same covered windows. It cannot promote the champion.

## Full benchmark cost
All entries for the 8 selected days sum to roughly 340 GiB compressed;
the full 5/2/3 (10 days incl. RAR Tuesday) is ~450 GiB. That is the
download required for a like-for-like full-coverage GNN benchmark.
