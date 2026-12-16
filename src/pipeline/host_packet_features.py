"""Per-state host/packet features from the PCAP subset (ADR-0023).

Designed a priori against the quiet-attack failure (ADR-0020): aggregate
volume drowns 2-3 attack flows, but host behaviour (new hosts/edges,
fan-in/out, rare-port use, SYN patterns, burstiness) may not. Feature list
fixed before any test evaluation; onset descriptives use train days only.

Coverage: only the extracted subset hosts (~23 of ~440/day, ADR-0017) on
8 of 10 days. Features describe the *observed subset*, never the whole
network; `coverage_*` features expose how much was observed so the model
can discount thin states. Uncovered days are excluded, not zero-filled.
Packet counts are capture-observed (internal-internal packets between two
captured hosts are counted twice, as in host_graph).
"""
from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from src.pipeline.host_graph import iter_day_packets, state_index

RARE_PORTS = {21, 22, 23, 25, 135, 139, 445, 1433, 3306, 3389, 5900}
TH_SYN, TH_ACK, TH_RST = 0x02, 0x10, 0x04

# Count-like features are log1p-transformed; ratios/entropies are raw.
FEATURES = [
    "log_active_src_hosts", "log_active_dst_hosts",
    "log_distinct_src_all", "log_distinct_dst_all",
    "log_new_src_hosts", "new_src_rate",
    "log_edge_count", "log_new_edges", "new_edge_rate",
    "log_fan_out_max", "log_fan_in_max",
    "max_host_packet_share", "syn_ratio_host_max", "rst_ratio_host_max",
    "log_external_peers_max",
    "dst_port_entropy", "log_distinct_dst_ports",
    "rare_port_packet_frac", "log_rare_port_hosts",
    "small_packet_frac", "burstiness_cv", "syn_noack_frac",
    "log_coverage_packets", "coverage_ratio",
]


def build_day_features(day_dir: Path, states: pd.DataFrame,
                       host_graph_npz: Path) -> np.ndarray:
    """Return (n_states, len(FEATURES)) float32 aligned to states rows."""
    n = len(states)
    grid_start = (states["timestamp"].iloc[0].hour * 3600
                  + states["timestamp"].iloc[0].minute * 60
                  + states["timestamp"].iloc[0].second)

    # --- packet pass: entropy / rare ports / small / burst / distinct ---
    packets = np.zeros(n, dtype=np.int64)
    small = np.zeros(n, dtype=np.int64)
    rare = np.zeros(n, dtype=np.int64)
    syn_noack = np.zeros(n, dtype=np.int64)
    sub_bins = np.zeros((n, 30), dtype=np.int64)
    port_counts: list[Counter] = [Counter() for _ in range(n)]
    src_sets: list[set] = [set() for _ in range(n)]
    dst_sets: list[set] = [set() for _ in range(n)]
    rare_hosts: list[set] = [set() for _ in range(n)]

    for ts, src, dst, sport, dport, proto, length, flags, seq in \
            iter_day_packets(day_dir):
        s = state_index(ts, grid_start)
        if s < 0 or s >= n:
            continue
        packets[s] += 1
        ast_tod = (ts - 4 * 3600) % 86400
        sub_bins[s, int(ast_tod % 30)] += 1
        if length < 128:
            small[s] += 1
        if dport in RARE_PORTS:
            rare[s] += 1
            rare_hosts[s].add(src)
        if flags & TH_SYN and not flags & TH_ACK:
            syn_noack[s] += 1
        if dport:
            port_counts[s][dport] += 1
        src_sets[s].add(src)
        dst_sets[s].add(dst)

    # --- host-graph aggregates: activity / fan / share / edges ---
    hg = np.load(host_graph_npz)
    node = hg["node_features"]            # (states, nodes, 18)
    assert node.shape[0] == n, (node.shape, n)
    internal = node[:, :-1, :]            # drop EXTERNAL supernode
    out_pkts, in_pkts = internal[:, :, 1], internal[:, :, 0]
    active_src = (out_pkts > 0).sum(1)
    active_dst = (in_pkts > 0).sum(1)
    fan_out = internal[:, :, 5].max(1)    # out_peers
    fan_in = internal[:, :, 4].max(1)     # in_peers
    ext_peers = np.maximum(internal[:, :, 6], internal[:, :, 7]).max(1)
    host_total = out_pkts + in_pkts
    max_share = host_total.max(1) / np.maximum(host_total.sum(1), 1)
    # shrinkage denominator: a 1-packet host must not yield ratio 1.0
    syn_ratio = (internal[:, :, 11] / (out_pkts + 20)).max(1)
    rst_ratio = (internal[:, :, 13] / (out_pkts + 20)).max(1)

    edge_state, edge_index = hg["edge_state"], hg["edge_index"]
    edge_count = np.bincount(edge_state, minlength=n).astype(float)
    new_edges = np.zeros(n)
    seen_edges: set = set()
    edges_by_state: dict[int, list] = defaultdict(list)
    for s, (u, v) in zip(edge_state.tolist(), edge_index.tolist()):
        edges_by_state[s].append((u, v))
    for s in range(n):
        cur = set(edges_by_state.get(s, []))
        new_edges[s] = len(cur - seen_edges)
        seen_edges |= cur

    # --- new source hosts in state order ---
    new_src = np.zeros(n)
    seen_src: set = set()
    distinct_src = np.array([len(x) for x in src_sets], dtype=float)
    distinct_dst = np.array([len(x) for x in dst_sets], dtype=float)
    for s in range(n):
        new_src[s] = len(src_sets[s] - seen_src)
        seen_src |= src_sets[s]

    entropy = np.zeros(n)
    distinct_ports = np.zeros(n)
    for s in range(n):
        counts = np.array(list(port_counts[s].values()), dtype=float)
        distinct_ports[s] = len(counts)
        if counts.sum() > 0:
            p = counts / counts.sum()
            entropy[s] = float(-(p * np.log(p)).sum())

    mean_bin = sub_bins.mean(1)
    burst_cv = np.where(mean_bin > 0, sub_bins.std(1) / np.maximum(mean_bin, 1e-9), 0)
    total_packets_state = states["total_packets_sum"].to_numpy(dtype=float)
    safe_pkts = np.maximum(packets, 1)

    cols = {
        "log_active_src_hosts": np.log1p(active_src),
        "log_active_dst_hosts": np.log1p(active_dst),
        "log_distinct_src_all": np.log1p(distinct_src),
        "log_distinct_dst_all": np.log1p(distinct_dst),
        "log_new_src_hosts": np.log1p(new_src),
        "new_src_rate": new_src / np.maximum(distinct_src, 1),
        "log_edge_count": np.log1p(edge_count),
        "log_new_edges": np.log1p(new_edges),
        "new_edge_rate": new_edges / np.maximum(edge_count, 1),
        "log_fan_out_max": np.log1p(fan_out),
        "log_fan_in_max": np.log1p(fan_in),
        "max_host_packet_share": max_share,
        "syn_ratio_host_max": np.clip(syn_ratio, 0, 1),
        "rst_ratio_host_max": np.clip(rst_ratio, 0, 1),
        "log_external_peers_max": np.log1p(ext_peers),
        "dst_port_entropy": entropy,
        "log_distinct_dst_ports": np.log1p(distinct_ports),
        "rare_port_packet_frac": rare / safe_pkts,
        "log_rare_port_hosts": np.log1p([len(x) for x in rare_hosts]),
        "small_packet_frac": small / safe_pkts,
        "burstiness_cv": burst_cv,
        "syn_noack_frac": syn_noack / safe_pkts,
        "log_coverage_packets": np.log1p(packets),
        # clipped: capture-observed double-counting and flow-CSV undercount
        # (Fri-16 DoS) make the raw ratio explode; it is an indicator, not a rate
        "coverage_ratio": np.clip(packets / np.maximum(total_packets_state, 1), 0, 2),
    }
    return np.column_stack([cols[name] for name in FEATURES]).astype(np.float32)
