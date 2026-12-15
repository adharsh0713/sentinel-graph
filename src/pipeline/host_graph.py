"""Host-graph builder: per-host PCAP captures -> 30s graph snapshots.

Nodes: internal hosts (172.31.0.0/16) observed in captures + one external
supernode. Node features per 30s state summarise in/out volume, peer and
port diversity, and TCP flag counts. Edges: directed internal->internal and
external<->internal aggregates per state. Packets duplicated across host
captures are deduplicated. Timestamp offset between PCAP epoch and the
processed-CSV state grid is estimated per day by profile correlation.
"""
from __future__ import annotations

import hashlib
import socket
from collections import defaultdict
from pathlib import Path

import dpkt
import numpy as np
import pandas as pd

NODE_FEATURES = [
    "in_packets", "out_packets", "in_bytes", "out_bytes",
    "in_peers", "out_peers", "in_external_peers", "out_external_peers",
    "dst_ports", "src_ports", "syn_in", "syn_out", "rst_in", "rst_out",
    "ack_in", "ack_out", "mean_pkt_size_in", "mean_pkt_size_out",
]
EDGE_FEATURES = ["packets", "bytes", "dst_ports", "syn", "rst", "mean_pkt_size"]
EXTERNAL = "EXTERNAL"


def is_internal(ip: str) -> bool:
    return ip.startswith("172.31.")


def iter_packets(path: Path):
    with open(path, "rb") as fh:
        try:
            reader = dpkt.pcap.Reader(fh)
        except Exception:
            fh.seek(0)
            reader = dpkt.pcapng.Reader(fh)
        for ts, buf in reader:
            try:
                eth = dpkt.ethernet.Ethernet(buf)
                ip = eth.data
                if not isinstance(ip, dpkt.ip.IP):
                    continue
            except Exception:
                continue
            sport = dport = 0
            flags = 0
            seq = 0
            if isinstance(ip.data, (dpkt.tcp.TCP, dpkt.udp.UDP)):
                sport, dport = ip.data.sport, ip.data.dport
            if isinstance(ip.data, dpkt.tcp.TCP):
                flags, seq = ip.data.flags, ip.data.seq
            yield (ts, socket.inet_ntoa(ip.src), socket.inet_ntoa(ip.dst),
                   sport, dport, ip.p, len(buf), flags, seq)


def collect_day(day_dir: Path) -> list[tuple]:
    seen: set[bytes] = set()
    packets = []
    for path in sorted(day_dir.glob("*.pcap")):
        for pkt in iter_packets(path):
            ts, src, dst, sport, dport, proto, length, flags, seq = pkt
            key = hashlib.blake2b(
                f"{round(ts * 1000)}|{src}|{dst}|{sport}|{dport}|{proto}|{length}|{seq}".encode(),
                digest_size=12).digest()
            if key in seen:
                continue
            seen.add(key)
            packets.append(pkt)
    packets.sort(key=lambda p: p[0])
    return packets


def estimate_offset(packets: list[tuple], states: pd.DataFrame) -> tuple[float, float]:
    """Shift (seconds) to add to PCAP ts to align with state grid (naive=UTC)."""
    grid_start = states["timestamp"].iloc[0].timestamp()
    n = len(states)
    profile = np.log1p(states["total_packets_sum"].to_numpy(dtype=float))
    ts = np.array([p[0] for p in packets])
    best_shift, best_corr = 0.0, -2.0
    for shift in range(-14 * 3600, 14 * 3600 + 1, 30):
        idx = ((ts + shift - grid_start) // 30).astype(int)
        valid = (idx >= 0) & (idx < n)
        if valid.sum() < len(ts) * 0.5:
            continue
        counts = np.bincount(idx[valid], minlength=n)
        corr = np.corrcoef(np.log1p(counts), profile)[0, 1]
        if corr > best_corr:
            best_shift, best_corr = float(shift), float(corr)
    return best_shift, best_corr


def build_day(day_dir: Path, states: pd.DataFrame, node_index: dict[str, int] | None = None):
    packets = collect_day(day_dir)
    shift, corr = estimate_offset(packets, states)
    grid_start = states["timestamp"].iloc[0].timestamp()
    n_states = len(states)

    if node_index is None:
        hosts = defaultdict(int)
        for _, src, dst, *_ in packets:
            if is_internal(src):
                hosts[src] += 1
            if is_internal(dst):
                hosts[dst] += 1
        top = [h for h, _ in sorted(hosts.items(), key=lambda kv: -kv[1])[:255]]
        node_index = {h: i for i, h in enumerate(sorted(top))}
        node_index[EXTERNAL] = len(node_index)
    n_nodes = len(node_index)
    ext = node_index[EXTERNAL]

    node_feat = np.zeros((n_states, n_nodes, len(NODE_FEATURES)), dtype=np.float32)
    # peer/port diversity via sets keyed (state,node,kind)
    peers: dict[tuple, set] = defaultdict(set)
    ports: dict[tuple, set] = defaultdict(set)
    edges: dict[tuple, list] = {}

    def node_of(ip: str) -> int:
        return node_index.get(ip, ext) if is_internal(ip) else ext

    for ts, src, dst, sport, dport, proto, length, flags, seq in packets:
        s = int((ts + shift - grid_start) // 30)
        if s < 0 or s >= n_states:
            continue
        u, v = node_of(src), node_of(dst)
        f = node_feat[s]
        f[u, 1] += 1; f[u, 3] += length
        f[v, 0] += 1; f[v, 2] += length
        peers[(s, u, "out")].add(dst); peers[(s, v, "in")].add(src)
        if not is_internal(dst):
            peers[(s, u, "out_ext")].add(dst)
        if not is_internal(src):
            peers[(s, v, "in_ext")].add(src)
        ports[(s, u, "src")].add(sport); ports[(s, v, "dst")].add(dport)
        if flags & dpkt.tcp.TH_SYN:
            f[u, 11] += 1; f[v, 10] += 1
        if flags & dpkt.tcp.TH_RST:
            f[u, 13] += 1; f[v, 12] += 1
        if flags & dpkt.tcp.TH_ACK:
            f[u, 15] += 1; f[v, 14] += 1
        ekey = (s, u, v)
        e = edges.get(ekey)
        if e is None:
            e = edges[ekey] = [0, 0, set(), 0, 0]
        e[0] += 1; e[1] += length; e[2].add(dport)
        e[3] += bool(flags & dpkt.tcp.TH_SYN); e[4] += bool(flags & dpkt.tcp.TH_RST)

    for (s, node, kind), vals in peers.items():
        col = {"in": 4, "out": 5, "in_ext": 6, "out_ext": 7}[kind]
        node_feat[s, node, col] = len(vals)
    for (s, node, kind), vals in ports.items():
        node_feat[s, node, 8 if kind == "dst" else 9] = len(vals)
    with np.errstate(divide="ignore", invalid="ignore"):
        node_feat[:, :, 16] = np.where(node_feat[:, :, 0] > 0,
                                       node_feat[:, :, 2] / np.maximum(node_feat[:, :, 0], 1), 0)
        node_feat[:, :, 17] = np.where(node_feat[:, :, 1] > 0,
                                       node_feat[:, :, 3] / np.maximum(node_feat[:, :, 1], 1), 0)

    ekeys = sorted(edges)
    edge_state = np.array([k[0] for k in ekeys], dtype=np.int32)
    edge_index = np.array([[k[1], k[2]] for k in ekeys], dtype=np.int32).reshape(-1, 2)
    edge_feat = np.array([[edges[k][0], edges[k][1], len(edges[k][2]), edges[k][3],
                           edges[k][4], edges[k][1] / max(edges[k][0], 1)]
                          for k in ekeys], dtype=np.float32).reshape(-1, len(EDGE_FEATURES))
    labels = (states["attack_flow_count"].to_numpy() > 0).astype(np.int8)
    intensity = states["is_attack_mean"].to_numpy(dtype=np.float32)
    return {
        "node_features": node_feat, "edge_state": edge_state,
        "edge_index": edge_index, "edge_features": edge_feat,
        "labels": labels, "intensity": intensity,
        "node_index": node_index, "offset_seconds": shift,
        "offset_correlation": corr, "packets": len(packets),
    }
