"""Merge full-coverage partial aggregates -> host features + graph npz.

Reads data/host_graph_full/partials/<day>/*.pkl (scripts/pcap_full_stream.py),
writes data/host_graph_full/<day>_host_features.npy and <day>_graph.npz,
plus reports/pcap_full_coverage.json with per-day coverage fraction.
Safe to run on partial progress; coverage is reported, never faked.
Node index: all internal hosts observed across merged days (sorted),
plus EXTERNAL supernode. Grid: state index 0 = 08:00 AST; states files
may start later, alignment by timestamp offset is applied.
"""
from __future__ import annotations

import json
import pickle
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.pcap_full_stream import DAYS, OUT  # noqa: E402
from src.pipeline.host_packet_features import FEATURES  # noqa: E402


def load_partials(day):
    merged = None
    files = sorted((OUT / "partials" / day).glob("*.pkl"))
    for f in files:
        agg = pickle.loads(f.read_bytes())
        if merged is None:
            merged = agg
            continue
        for k in ("packets", "small", "rare", "syn_noack"):
            merged[k].update(agg[k])
        for k in ("sub_bins", "port_counts"):
            for s, c in agg[k].items():
                merged[k].setdefault(s, Counter()).update(c)
        for k in ("src_sets", "dst_sets", "rare_hosts", "in_peers",
                  "out_peers", "in_ext", "out_ext", "dst_ports",
                  "src_ports", "edge_ports"):
            for key, vals in agg[k].items():
                merged[k].setdefault(key, set()).update(vals)
        for k in ("node", "edge"):
            for key, vals in agg[k].items():
                cur = merged[k].setdefault(key, [0] * len(vals))
                for i, v in enumerate(vals):
                    cur[i] += v
        merged["total_packets"] += agg["total_packets"]
    return merged, len(files)


def main():
    manifest = json.loads((OUT / "manifest.json").read_text()) \
        if (OUT / "manifest.json").exists() else {}
    report = {"days": {}}
    # global node index from all merged partials
    hosts = set()
    cache = {}
    for day in DAYS:
        agg, nfiles = load_partials(day)
        cache[day] = (agg, nfiles)
        if agg:
            hosts.update(h for (_, h) in agg["node"] if h != "EXTERNAL")
    node_index = {h: i for i, h in enumerate(sorted(hosts))}
    node_index["EXTERNAL"] = len(node_index)
    report["nodes"] = len(node_index)

    for day in DAYS:
        agg, nfiles = cache[day]
        states = pd.read_parquet(
            ROOT / f"data/states_unified/{day}_TrafficForML_CICFlowMeter.parquet")
        n = len(states)
        start = states["timestamp"].iloc[0]
        offset = int(((start.hour * 3600 + start.minute * 60 + start.second)
                      - 8 * 3600) // 30)
        total_entries = manifest.get(day, {}).get("entries_total", 0)
        info = {"partials": nfiles, "entries_total": total_entries,
                "coverage_fraction": (nfiles / total_entries) if total_entries else 0,
                "states": n, "grid_offset_states": offset}
        report["days"][day] = info
        if agg is None:
            continue
        info["packets"] = agg["total_packets"]

        def at(counter, s):
            return counter.get(s + offset, 0)

        packets = np.array([at(agg["packets"], s) for s in range(n)], float)
        small = np.array([at(agg["small"], s) for s in range(n)], float)
        rare = np.array([at(agg["rare"], s) for s in range(n)], float)
        syn_noack = np.array([at(agg["syn_noack"], s) for s in range(n)], float)
        sub_bins = np.zeros((n, 30))
        for s in range(n):
            for b, c in agg["sub_bins"].get(s + offset, {}).items():
                sub_bins[s, b] = c
        src_sets = [agg["src_sets"].get(s + offset, set()) for s in range(n)]
        dst_sets = [agg["dst_sets"].get(s + offset, set()) for s in range(n)]
        rare_hosts = [agg["rare_hosts"].get(s + offset, set()) for s in range(n)]

        # node features (states, nodes, 18)
        n_nodes = len(node_index)
        node_feat = np.zeros((n, n_nodes, 18), np.float32)
        for (s_abs, host), vals in agg["node"].items():
            s = s_abs - offset
            if 0 <= s < n and host in node_index:
                f = node_feat[s, node_index[host]]
                f[0], f[1], f[2], f[3] = vals[0], vals[1], vals[2], vals[3]
                f[10], f[11], f[12], f[13], f[14], f[15] = \
                    vals[4], vals[5], vals[6], vals[7], vals[8], vals[9]
        for key, col in (("in_peers", 4), ("out_peers", 5), ("in_ext", 6),
                         ("out_ext", 7), ("dst_ports", 8), ("src_ports", 9)):
            for (s_abs, host), vals in agg[key].items():
                s = s_abs - offset
                if 0 <= s < n and host in node_index:
                    node_feat[s, node_index[host], col] = len(vals)
        with np.errstate(divide="ignore", invalid="ignore"):
            node_feat[:, :, 16] = np.where(node_feat[:, :, 0] > 0,
                                           node_feat[:, :, 2] / np.maximum(node_feat[:, :, 0], 1), 0)
            node_feat[:, :, 17] = np.where(node_feat[:, :, 1] > 0,
                                           node_feat[:, :, 3] / np.maximum(node_feat[:, :, 1], 1), 0)
        edges = {}
        for (s_abs, u, v), vals in agg["edge"].items():
            s = s_abs - offset
            if 0 <= s < n and u in node_index and v in node_index:
                edges[(s, node_index[u], node_index[v])] = (
                    vals, len(agg["edge_ports"].get((s_abs, u, v), set())))
        ekeys = sorted(edges)
        edge_state = np.array([k[0] for k in ekeys], np.int32)
        edge_index = np.array([[k[1], k[2]] for k in ekeys], np.int32).reshape(-1, 2)
        edge_feat = np.array([[edges[k][0][0], edges[k][0][1], edges[k][1],
                               edges[k][0][2], edges[k][0][3],
                               edges[k][0][1] / max(edges[k][0][0], 1)]
                              for k in ekeys], np.float32).reshape(-1, 6)
        labels = (states["attack_flow_count"].to_numpy() > 0).astype(np.int8)
        np.savez_compressed(OUT / f"{day}_graph.npz",
                            node_features=node_feat, edge_state=edge_state,
                            edge_index=edge_index, edge_features=edge_feat,
                            labels=labels,
                            intensity=states["is_attack_mean"].to_numpy(np.float32))
        info["edges"] = int(len(ekeys))
        info["active_nodes"] = int((node_feat[:, :, 0] + node_feat[:, :, 1] > 0).any(0).sum())

        # host-packet features (ADR-0023 formulas, internal nodes only)
        internal = node_feat[:, :-1, :]
        out_pkts, in_pkts = internal[:, :, 1], internal[:, :, 0]
        active_src = (out_pkts > 0).sum(1).astype(float)
        active_dst = (in_pkts > 0).sum(1).astype(float)
        fan_out = internal[:, :, 5].max(1) if internal.shape[1] else np.zeros(n)
        fan_in = internal[:, :, 4].max(1) if internal.shape[1] else np.zeros(n)
        ext_peers = np.maximum(internal[:, :, 6], internal[:, :, 7]).max(1) \
            if internal.shape[1] else np.zeros(n)
        host_total = out_pkts + in_pkts
        max_share = host_total.max(1) / np.maximum(host_total.sum(1), 1) \
            if internal.shape[1] else np.zeros(n)
        syn_ratio = (internal[:, :, 11] / (out_pkts + 20)).max(1) \
            if internal.shape[1] else np.zeros(n)
        rst_ratio = (internal[:, :, 13] / (out_pkts + 20)).max(1) \
            if internal.shape[1] else np.zeros(n)
        edge_count = np.bincount(edge_state, minlength=n).astype(float)
        new_edges = np.zeros(n); seen = set()
        by_state = defaultdict(set)
        for s, u, v in ekeys:
            by_state[s].add((u, v))
        for s in range(n):
            new_edges[s] = len(by_state[s] - seen); seen |= by_state[s]
        new_src = np.zeros(n); seen_src = set()
        distinct_src = np.array([len(x) for x in src_sets], float)
        distinct_dst = np.array([len(x) for x in dst_sets], float)
        for s in range(n):
            new_src[s] = len(src_sets[s] - seen_src); seen_src |= src_sets[s]
        entropy = np.zeros(n); distinct_ports = np.zeros(n)
        for s in range(n):
            counts = np.array(list(agg["port_counts"].get(s + offset, {}).values()), float)
            distinct_ports[s] = len(counts)
            if counts.sum() > 0:
                p = counts / counts.sum()
                entropy[s] = float(-(p * np.log(p)).sum())
        mean_bin = sub_bins.mean(1)
        burst_cv = np.where(mean_bin > 0, sub_bins.std(1) / np.maximum(mean_bin, 1e-9), 0)
        total_state = states["total_packets_sum"].to_numpy(float)
        safe = np.maximum(packets, 1)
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
            "rare_port_packet_frac": rare / safe,
            "log_rare_port_hosts": np.log1p([len(x) for x in rare_hosts]),
            "small_packet_frac": small / safe,
            "burstiness_cv": burst_cv,
            "syn_noack_frac": syn_noack / safe,
            "log_coverage_packets": np.log1p(packets),
            "coverage_ratio": np.clip(packets / np.maximum(total_state, 1), 0, 2),
        }
        feats = np.column_stack([cols[name] for name in FEATURES]).astype(np.float32)
        np.save(OUT / f"{day}_host_features.npy", feats)
        print(day, info, flush=True)
    (ROOT / "reports/pcap_full_coverage.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
