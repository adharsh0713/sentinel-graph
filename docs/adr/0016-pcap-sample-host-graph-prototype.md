# ADR-0016: PCAP sample extraction and host-graph prototype (R3 gate)

Date: 2026-12-15
Status: Accepted (prototype only)

## Extraction within download cap
Official bucket `cse-cic-ids2018`, key
`Original Network Traffic and Log data/Friday-16-02-2018/pcap.zip`
(35.9 GiB, 445 entries). Via HTTP Range: fetched zip64 central directory
(~57 KB), then the 5 smallest entries (~1.3 MB compressed total,
3.7 MB uncompressed) into gitignored `data/pcap_sample/`. Well within the
owner's ~2 GiB cap; full-day PCAP was not downloaded.

## Prototype result (scripts/pcap_host_graph_prototype.py, dpkt)
34,460 packets across 5 per-host captures; 279–642 unique hosts and
553–1,275 directed edges per file; top destination ports 22/445/23
(SSH/SMB/Telnet exposure visible); SYN/RST counts extracted. Host identity
and edge formation are recoverable — the raw material for a genuine host
graph exists, unlike the processed CSVs.

## Gate
Full GNN benchmark is not tonight and not claimed: it needs the
host-identity pipeline over full days (per-host capture merge, time-aligned
graph snapshots, labels per host/window), then locked-protocol comparison
vs champion. Graph UI stays research-labelled until the GNN earns it.
