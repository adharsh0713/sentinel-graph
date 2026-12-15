"""R3 prototype: packet features + host graph from a small PCAP sample.

Sample provenance: 5 smallest entries range-extracted from the official
CSE-CIC-IDS2018 Friday-16-02-2018 pcap.zip (35.9 GiB archive; ~1.3 MB
compressed fetched via HTTP Range + zip64 central directory). Files live in
data/pcap_sample/ (gitignored). This proves parsing/graph construction only;
full GNN benchmark needs the host-identity pipeline over full days (issue #2).

Writes reports/pcap_prototype.json.
"""
from __future__ import annotations

import json
import socket
import sys
from collections import Counter, defaultdict
from pathlib import Path

import dpkt

ROOT = Path(__file__).resolve().parents[1]


def analyse(path: Path) -> dict:
    packets = 0
    bytes_total = 0
    hosts: Counter = Counter()
    edges: Counter = Counter()
    ports: Counter = Counter()
    protos: Counter = Counter()
    syn = ack = rst = 0
    first_ts = last_ts = None
    sizes = []
    with open(path, "rb") as fh:
        try:
            reader = dpkt.pcap.Reader(fh)
            linktype = reader.datalink()
        except Exception:
            fh.seek(0)
            reader = dpkt.pcapng.Reader(fh)
            linktype = dpkt.pcap.DLT_EN10MB
        for ts, buf in reader:
            packets += 1
            bytes_total += len(buf)
            sizes.append(len(buf))
            first_ts = ts if first_ts is None else first_ts
            last_ts = ts
            try:
                eth = dpkt.ethernet.Ethernet(buf)
                ip = eth.data
                if not isinstance(ip, dpkt.ip.IP):
                    continue
            except Exception:
                continue
            src = socket.inet_ntoa(ip.src)
            dst = socket.inet_ntoa(ip.dst)
            hosts[src] += 1
            hosts[dst] += 1
            edges[(src, dst)] += 1
            protos[ip.p] += 1
            if isinstance(ip.data, (dpkt.tcp.TCP, dpkt.udp.UDP)):
                ports[ip.data.dport] += 1
            if isinstance(ip.data, dpkt.tcp.TCP):
                flags = ip.data.flags
                syn += bool(flags & dpkt.tcp.TH_SYN)
                ack += bool(flags & dpkt.tcp.TH_ACK)
                rst += bool(flags & dpkt.tcp.TH_RST)
    duration = (last_ts - first_ts) if first_ts and last_ts else 0
    return {
        "file": path.name, "packets": packets, "bytes": bytes_total,
        "duration_seconds": duration,
        "packet_rate": packets / duration if duration else None,
        "mean_packet_size": bytes_total / packets if packets else None,
        "unique_hosts": len(hosts),
        "top_hosts": hosts.most_common(5),
        "unique_edges": len(edges),
        "top_edges": [[f"{a}->{b}", c] for (a, b), c in edges.most_common(5)],
        "top_dst_ports": ports.most_common(5),
        "tcp_syn": syn, "tcp_ack": ack, "tcp_rst": rst,
    }


def main() -> None:
    sample_dir = ROOT / "data/pcap_sample"
    files = sorted(sample_dir.glob("*.pcap"))
    if not files:
        print("No sample PCAPs in data/pcap_sample/ — see ADR-0016 for extraction steps.")
        sys.exit(1)
    results = [analyse(f) for f in files]
    report = {
        "provenance": "Range-extracted smallest entries, official CSE-CIC-IDS2018 Friday-16-02-2018 pcap.zip",
        "files": results,
        "totals": {
            "packets": sum(r["packets"] for r in results),
            "unique_hosts_across_files": len({h for r in results for h, _ in r["top_hosts"]}),
        },
        "gate": "Prototype only. GNN benchmark requires host-identity pipeline over full days; no graph claims yet.",
    }
    (ROOT / "reports/pcap_prototype.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
