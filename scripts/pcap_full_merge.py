"""Merge full-coverage partial aggregates -> host features + graph npz.

Reads data/host_graph_full/partials/<day>/*.pkl (scripts/pcap_full_stream.py),
writes data/host_graph_full/<day>_host_features.npy and <day>_graph.npz,
plus reports/pcap_full_coverage.json with per-day coverage fraction.
Safe to run on partial progress; coverage is reported, never faked.
Node index: all internal hosts observed across merged days (sorted),
plus EXTERNAL supernode. Grid: state index 0 = 08:00 AST; states files
may start later, alignment by timestamp offset is applied.

Memory: merged per-day aggregates as Python dicts of sets OOM-killed at
full coverage (2026-12-19, 6 GiB limit). This version accumulates exact
sufficient statistics in dense arrays and int64-encoded tuple streams
(distinct counts via np.unique), so outputs are identical to the
dict-merge version at a fraction of the memory.
"""
from __future__ import annotations

import gc
import json
import pickle
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.pcap_full_stream import DAYS, OUT  # noqa: E402
from src.pipeline.host_packet_features import FEATURES  # noqa: E402

MAX_STATE = 1440  # state_index grid bound in pcap_full_stream


def _unique_counts(encoded_chunks, divisor):
    """Distinct values per group: encoded = group * divisor + value."""
    if not encoded_chunks:
        return np.empty(0, np.int64), np.empty(0, np.int64)
    uniq = np.unique(np.concatenate(encoded_chunks))
    groups, counts = np.unique(uniq // divisor, return_counts=True)
    return groups, counts


def merge_day(day, node_index):
    """Accumulate one day's partials into dense/encoded statistics."""
    n_nodes = len(node_index)
    counters = {k: np.zeros(MAX_STATE, np.int64)
                for k in ("packets", "small", "rare", "syn_noack")}
    sub_bins = np.zeros((MAX_STATE, 30), np.int64)
    port_counts = [Counter() for _ in range(MAX_STATE)]
    node_vals = np.zeros((MAX_STATE, n_nodes, 10), np.int64)
    edge_keys, edge_vals = [], []
    # int64-encoded distinct-count streams
    streams = {k: [] for k in ("in_peers", "out_peers", "in_ext", "out_ext",
                               "dst_ports", "src_ports", "edge_ports",
                               "src_sets", "dst_sets", "rare_hosts")}
    ip_ids: dict[str, int] = {}
    total_packets = 0
    files = sorted((OUT / "partials" / day).glob("*.pkl"))

    def ip_id(ip):
        idx = ip_ids.get(ip)
        if idx is None:
            idx = len(ip_ids)
            ip_ids[ip] = idx
        return idx

    for f in files:
        agg = pickle.loads(f.read_bytes())
        total_packets += agg["total_packets"]
        for k, arr in counters.items():
            for s, c in agg[k].items():
                arr[s] += c
        for s, bins in agg["sub_bins"].items():
            for b, c in bins.items():
                sub_bins[s, b] += c
        for s, counts in agg["port_counts"].items():
            port_counts[s].update(counts)
        for (s, host), vals in agg["node"].items():
            node_vals[s, node_index[host]] += vals
        keys = np.empty(len(agg["edge"]), np.int64)
        vals_arr = np.empty((len(agg["edge"]), 4), np.int64)
        for i, ((s, u, v), vals) in enumerate(agg["edge"].items()):
            keys[i] = (s * n_nodes + node_index[u]) * n_nodes + node_index[v]
            vals_arr[i] = vals
        edge_keys.append(keys)
        edge_vals.append(vals_arr)
        for name in ("in_peers", "out_peers"):
            enc = []
            for (s, host), peers in agg[name].items():
                base = (s * n_nodes + node_index[host]) * n_nodes
                enc.extend(base + node_index[p] for p in peers)
            streams[name].append(np.array(enc, np.int64))
        for name in ("in_ext", "out_ext"):
            enc = []
            for (s, host), ips in agg[name].items():
                base = (s * n_nodes + node_index[host]) << 32
                enc.extend(base | ip_id(ip) for ip in ips)
            streams[name].append(np.array(enc, np.int64))
        for name in ("dst_ports", "src_ports"):
            enc = []
            for (s, host), ports in agg[name].items():
                base = (s * n_nodes + node_index[host]) * 65536
                enc.extend(base + p for p in ports)
            streams[name].append(np.array(enc, np.int64))
        enc = []
        for (s, u, v), ports in agg["edge_ports"].items():
            base = ((s * n_nodes + node_index[u]) * n_nodes
                    + node_index[v]) * 65536
            enc.extend(base + p for p in ports)
        streams["edge_ports"].append(np.array(enc, np.int64))
        for name in ("src_sets", "dst_sets", "rare_hosts"):
            enc = []
            for s, ips in agg[name].items():
                base = s << 32
                enc.extend(base | ip_id(ip) for ip in ips)
            streams[name].append(np.array(enc, np.int64))
        del agg
    gc.collect()
    return {"nfiles": len(files), "total_packets": total_packets,
            "counters": counters, "sub_bins": sub_bins,
            "port_counts": port_counts, "node_vals": node_vals,
            "edge_keys": edge_keys, "edge_vals": edge_vals,
            "streams": streams}


def main():
    manifest = json.loads((OUT / "manifest.json").read_text()) \
        if (OUT / "manifest.json").exists() else {}
    days = sys.argv[1:] or DAYS
    assert all(d in DAYS for d in days), days
    report_path = ROOT / "reports/pcap_full_coverage.json"
    report = json.loads(report_path.read_text()) \
        if report_path.exists() and days != DAYS else {"days": {}}
    # Global node index: scan partials one at a time for host names only;
    # cached so chunked/resumed merges (VM restarts kill long runs) skip it.
    cache = OUT / "node_index.json"
    if cache.exists():
        node_index = json.loads(cache.read_text())
        print("node index from cache", len(node_index), flush=True)
    else:
        hosts = set()
        for day in DAYS:
            for f in sorted((OUT / "partials" / day).glob("*.pkl")):
                agg = pickle.loads(f.read_bytes())
                hosts.update(h for (_, h) in agg["node"] if h != "EXTERNAL")
                del agg
            gc.collect()
            print("host scan", day, "hosts so far", len(hosts), flush=True)
        node_index = {h: i for i, h in enumerate(sorted(hosts))}
        node_index["EXTERNAL"] = len(node_index)
        cache.write_text(json.dumps(node_index))
    n_nodes = len(node_index)
    report["nodes"] = n_nodes

    for day in days:
        states = pd.read_parquet(
            ROOT / f"data/states_unified/{day}_TrafficForML_CICFlowMeter.parquet")
        n = len(states)
        start = states["timestamp"].iloc[0]
        offset = int(((start.hour * 3600 + start.minute * 60 + start.second)
                      - 8 * 3600) // 30)
        total_entries = manifest.get(day, {}).get("entries_total", 0)
        merged = merge_day(day, node_index)
        info = {"partials": merged["nfiles"], "entries_total": total_entries,
                "coverage_fraction": (merged["nfiles"] / total_entries)
                if total_entries else 0,
                "states": n, "grid_offset_states": offset}
        report["days"][day] = info
        if merged["nfiles"] == 0:
            continue
        info["packets"] = merged["total_packets"]
        sl = slice(offset, offset + n)
        packets = merged["counters"]["packets"][sl].astype(float)
        small = merged["counters"]["small"][sl].astype(float)
        rare = merged["counters"]["rare"][sl].astype(float)
        syn_noack = merged["counters"]["syn_noack"][sl].astype(float)
        sub_bins = merged["sub_bins"][sl].astype(float)

        # node features (states, nodes, 18)
        node_feat = np.zeros((n, n_nodes, 18), np.float32)
        vals = merged["node_vals"][sl]
        node_feat[:, :, 0:4] = vals[:, :, 0:4]
        node_feat[:, :, 10:16] = vals[:, :, 4:10]
        del vals, merged["node_vals"]
        divisors = {"in_peers": n_nodes, "out_peers": n_nodes,
                    "in_ext": 1 << 32, "out_ext": 1 << 32,
                    "dst_ports": 65536, "src_ports": 65536}
        for col, name in enumerate(
                ("in_peers", "out_peers", "in_ext", "out_ext",
                 "dst_ports", "src_ports"), start=4):
            groups, counts = _unique_counts(merged["streams"].pop(name),
                                            divisors[name])
            s_abs, host = groups // n_nodes, groups % n_nodes
            keep = (s_abs >= offset) & (s_abs < offset + n)
            node_feat[s_abs[keep] - offset, host[keep], col] = counts[keep]
        with np.errstate(divide="ignore", invalid="ignore"):
            node_feat[:, :, 16] = np.where(node_feat[:, :, 0] > 0,
                                           node_feat[:, :, 2] / np.maximum(node_feat[:, :, 0], 1), 0)
            node_feat[:, :, 17] = np.where(node_feat[:, :, 1] > 0,
                                           node_feat[:, :, 3] / np.maximum(node_feat[:, :, 1], 1), 0)

        # edges: sum vals per (state, u, v), distinct dst ports per edge
        all_keys = np.concatenate(merged["edge_keys"])
        all_vals = np.concatenate(merged["edge_vals"]).astype(np.float64)
        del merged["edge_keys"], merged["edge_vals"]
        uniq_keys, inverse = np.unique(all_keys, return_inverse=True)
        del all_keys
        edge_sums = np.zeros((len(uniq_keys), 4))
        for j in range(4):
            edge_sums[:, j] = np.bincount(inverse, weights=all_vals[:, j],
                                          minlength=len(uniq_keys))
        del all_vals, inverse
        ep_groups, ep_counts = _unique_counts(
            merged["streams"].pop("edge_ports"), 65536)
        edge_ports = np.zeros(len(uniq_keys))
        if len(ep_groups):
            pos = np.searchsorted(uniq_keys, ep_groups)
            edge_ports[pos] = ep_counts
        del ep_groups, ep_counts
        e_state_abs = uniq_keys // (n_nodes * n_nodes)
        e_u = (uniq_keys // n_nodes) % n_nodes
        e_v = uniq_keys % n_nodes
        keep = (e_state_abs >= offset) & (e_state_abs < offset + n)
        edge_state = (e_state_abs[keep] - offset).astype(np.int32)
        edge_index = np.column_stack([e_u[keep], e_v[keep]]).astype(np.int32)
        sums = edge_sums[keep]
        edge_feat = np.column_stack([
            sums[:, 0], sums[:, 1], edge_ports[keep], sums[:, 2], sums[:, 3],
            sums[:, 1] / np.maximum(sums[:, 0], 1)]).astype(np.float32)
        del uniq_keys, edge_sums, edge_ports, sums
        labels = (states["attack_flow_count"].to_numpy() > 0).astype(np.int8)
        np.savez_compressed(OUT / f"{day}_graph.npz",
                            node_features=node_feat, edge_state=edge_state,
                            edge_index=edge_index, edge_features=edge_feat,
                            labels=labels,
                            intensity=states["is_attack_mean"].to_numpy(np.float32))
        info["edges"] = int(len(edge_state))
        info["active_nodes"] = int((node_feat[:, :, 0] + node_feat[:, :, 1] > 0).any(0).sum())

        # distinct src/dst/rare-host counts per state + new-src cumulative
        def state_distinct(name):
            uniq = np.unique(np.concatenate(merged["streams"].pop(name)))
            s_abs = (uniq >> 32).astype(np.int64)
            counts = np.bincount(s_abs, minlength=MAX_STATE)[sl].astype(float)
            return uniq, s_abs, counts

        src_uniq, src_s, distinct_src = state_distinct("src_sets")
        _, _, distinct_dst = state_distinct("dst_sets")
        _, _, rare_host_counts = state_distinct("rare_hosts")
        # first state each src ip appears within the relative grid
        in_range = (src_s >= offset) & (src_s < offset + n)
        src_uniq, src_s = src_uniq[in_range], src_s[in_range]
        src_ip = (src_uniq & 0xFFFFFFFF).astype(np.int64)
        order = np.lexsort((src_s, src_ip))
        first = np.ones(len(src_uniq), bool)
        first[1:] = src_ip[order][1:] != src_ip[order][:-1]
        new_src = np.bincount(src_s[order][first],
                              minlength=MAX_STATE)[sl].astype(float)
        del src_uniq, src_s, src_ip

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
        # new edges: first state each (u, v) pair appears
        pair = edge_index[:, 0].astype(np.int64) * n_nodes + edge_index[:, 1]
        order = np.lexsort((edge_state, pair))
        first = np.ones(len(pair), bool)
        if len(pair):
            first[1:] = pair[order][1:] != pair[order][:-1]
        new_edges = np.bincount(edge_state[order][first],
                                minlength=n).astype(float)
        del pair
        entropy = np.zeros(n)
        distinct_ports = np.zeros(n)
        for s in range(n):
            counts = np.array(list(
                merged["port_counts"][s + offset].values()), float)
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
            "log_rare_port_hosts": np.log1p(rare_host_counts),
            "small_packet_frac": small / safe,
            "burstiness_cv": burst_cv,
            "syn_noack_frac": syn_noack / safe,
            "log_coverage_packets": np.log1p(packets),
            "coverage_ratio": np.clip(packets / np.maximum(total_state, 1), 0, 2),
        }
        feats = np.column_stack([cols[name] for name in FEATURES]).astype(np.float32)
        np.save(OUT / f"{day}_host_features.npy", feats)
        print(day, info, flush=True)
        del merged, node_feat
        gc.collect()
    (ROOT / "reports/pcap_full_coverage.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
