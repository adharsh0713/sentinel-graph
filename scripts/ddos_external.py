"""W3 external DDoS resolution (ADR-0068 predeclared; results ADR-0069).

Exp B: rebuild 48-feature 30s state (flow24 + flow-derived host24,
+mask) for CIC-DDoS2019 two days with the same state builder as
CSE-CIC-IDS2018. Exp A: within-family transfer (train CSE-CIC train
days only; CSE-CIC test sealed, never loaded). Exp C: 1-day
fine-tune / local-train, eval other day. DANN only under the
ADR-0068 conditional amendment. Decision surface: day-clustered
bootstrap CI (2 external days), fixed threshold 0.5.

Data: public mirror of CIC-DDoS2019 (licence permits mirroring with
citation: Sharafaldin et al., ICCST 2019). Extract-process-discard:
CSVs streamed from zip, only states+audit kept in
data/external_ddos/ (not committed).
"""
from __future__ import annotations

import argparse
import hashlib
import os
import pickle
import json
import random
import sys
import time
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import scripts.programme_gru_host_own as prog  # noqa: E402
from scripts.benchmark_challengers import FEATURES as AGG_FEATURES  # noqa: E402
from scripts.benchmark_quiet_features import COVERED  # noqa: E402
from src.pipeline.data_pipeline import (  # noqa: E402
    aggregate_network_states, clean_flows, engineer_flow_features)
from src.pipeline.host_packet_features import (  # noqa: E402
    FEATURES as HOST_FEATURES, RARE_PORTS)
from src.pipeline.sentinelnet import SentinelNet  # noqa: E402

EXT = ROOT / "data/external_ddos"
REPORT = ROOT / "reports/ddos_external.json"
HIST, FUT = 10, 10
HORIZON_STEPS = (1, 2, 4, 10)
SEEDS = (42, 1, 7)
TRAIN_DAYS = prog.DAYS["train"]  # brute, DoS x2, DDoS x2 (test sealed)
NO_DDOS_DAYS = TRAIN_DAYS[:3]
# zip member day -> external day id (dates verified from timestamps)
ZIPS = {"2018-11-03": "CSV-03-11.zip", "2018-12-01": "CSV-01-12.zip"}
INTERNAL_PREFIX = "192.168.50."  # victim net (UNB testbed table)
INTERNAL_NET24 = (192 << 16) | (168 << 8) | 50


def ip_to_int(series: pd.Series) -> np.ndarray:
    """IPv4 dotted-quad -> int64; non-IPv4 hashed into high range."""
    parts = series.astype(str).str.split(".", expand=True)
    if parts.shape[1] != 4:
        parts = parts.reindex(columns=range(4))
    nums = parts.apply(pd.to_numeric, errors="coerce")
    ok = nums.notna().all(axis=1).to_numpy()
    vals = np.nan_to_num(nums.to_numpy(dtype=float)).astype(np.int64)
    out = (vals[:, 0] << 24) | (vals[:, 1] << 16) | (vals[:, 2] << 8) \
        | vals[:, 3]
    if not ok.all():
        hashed = pd.util.hash_pandas_object(
            series[~ok].astype(str), index=False).to_numpy()
        out[~ok] = (hashed >> 1) | (1 << 62)
    return out

RENAME = {  # CIC-DDoS2019 -> CSE-CIC-IDS2018 column names
    "Total Fwd Packets": "Tot Fwd Pkts",
    "Total Backward Packets": "Tot Bwd Pkts",
    "Total Length of Fwd Packets": "TotLen Fwd Pkts",
    "Total Length of Bwd Packets": "TotLen Bwd Pkts",
    "Flow Bytes/s": "Flow Byts/s",
    "Flow Packets/s": "Flow Pkts/s",
    "SYN Flag Count": "SYN Flag Cnt",
    "ACK Flag Count": "ACK Flag Cnt",
    "RST Flag Count": "RST Flag Cnt",
    "FIN Flag Count": "FIN Flag Cnt",
    "Packet Length Mean": "Pkt Len Mean",
    "Packet Length Std": "Pkt Len Std",
}
USECOLS = list(RENAME) + [
    "Flow ID", "Source IP", "Source Port", "Destination IP",
    "Destination Port", "Protocol", "Timestamp", "Flow Duration",
    "Flow IAT Mean", "Flow IAT Std", "Label"]


def seed_everything(seed: int) -> torch.Generator:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(2)
    g = torch.Generator()
    g.manual_seed(seed)
    return g


# ---------------------------------------------------------- host block ----
class HostAccumulator:
    """Flow-derived host24 per 30s bin (ADR-0068 Exp B semantics).

    Internal hosts = victim net 192.168.50.0/24 (mirror of 2018
    internal-host semantics). Packet-weighted where flow packet
    totals allow; small_packet/burstiness/syn_noack approximated
    from flows, named in ADR-0068. coverage_ratio=1 by construction.
    """

    def __init__(self):
        self.src_sets: dict[int, set] = defaultdict(set)
        self.dst_sets: dict[int, set] = defaultdict(set)
        self.edges: dict[int, set] = defaultdict(set)
        self.port_pkts: dict[int, Counter] = defaultdict(Counter)
        self.rare_hosts: dict[int, set] = defaultdict(set)
        # per (bin, internal host): [out_pkts, in_pkts, syn, rst]
        self.host_stats: dict[tuple, np.ndarray] = {}
        self.fan_out: dict[tuple, set] = defaultdict(set)
        self.fan_in: dict[tuple, set] = defaultdict(set)
        self.ext_peers: dict[tuple, set] = defaultdict(set)
        self.packets = Counter()
        self.rare_pkts = Counter()
        self.small_pkts = Counter()
        self.syn_noack_flows = Counter()
        self.flows = Counter()
        self.sub_bins: dict[int, np.ndarray] = {}

    def add(self, flows: pd.DataFrame, bins: np.ndarray):
        pkts = (flows["fwd_packets"].fillna(0)
                + flows["bwd_packets"].fillna(0)).to_numpy(dtype=float)
        src = ip_to_int(flows["Source IP"])
        dst = ip_to_int(flows["Destination IP"])
        src_int_net = (src >> 8) == INTERNAL_NET24
        dst_int_net = (dst >> 8) == INTERNAL_NET24
        dport = pd.to_numeric(flows["Destination Port"],
                              errors="coerce").fillna(0).astype(int).to_numpy()
        syn = flows["syn_count"].fillna(0).to_numpy(dtype=float)
        ack = flows["ack_count"].fillna(0).to_numpy(dtype=float)
        rst = flows["rst_count"].fillna(0).to_numpy(dtype=float)
        avg_len = flows["avg_packet_size"].to_numpy(dtype=float)
        sec = flows["timestamp"].dt.second.to_numpy()
        src_sets, dst_sets, edges = self.src_sets, self.dst_sets, self.edges
        port_pkts, rare_hosts = self.port_pkts, self.rare_hosts
        host_stats, fan_out = self.host_stats, self.fan_out
        fan_in, ext_peers = self.fan_in, self.ext_peers
        packets_c, rare_c = self.packets, self.rare_pkts
        small_c, synna_c, flows_c = (self.small_pkts,
                                     self.syn_noack_flows, self.flows)
        sub_bins = self.sub_bins
        for b, s_, d, p, dp, sy, ak, rs, al, sc, si, di in zip(
                bins.tolist(), src.tolist(), dst.tolist(), pkts.tolist(),
                dport.tolist(), syn.tolist(), ack.tolist(), rst.tolist(),
                avg_len.tolist(), sec.tolist(), src_int_net.tolist(),
                dst_int_net.tolist()):
            src_sets[b].add(s_)
            dst_sets[b].add(d)
            edges[b].add((s_ << 32) | d)
            packets_c[b] += p
            flows_c[b] += 1
            if dp:
                port_pkts[b][dp] += p
                if dp in RARE_PORTS:
                    rare_c[b] += p
                    rare_hosts[b].add(s_)
            if al == al and al < 128:  # finite and small
                small_c[b] += p
            if sy > 0 and ak == 0:
                synna_c[b] += 1
            sb = sub_bins.get(b)
            if sb is None:
                sb = sub_bins[b] = np.zeros(30)
            sb[sc % 30] += 1
            if si:
                key = (b, s_)
                st = host_stats.get(key)
                if st is None:
                    st = host_stats[key] = np.zeros(4)
                st[0] += p
                st[2] += sy
                st[3] += rs
                fan_out[key].add(d)
                if not di:
                    ext_peers[key].add(d)
            if di:
                key = (b, d)
                st = host_stats.get(key)
                if st is None:
                    st = host_stats[key] = np.zeros(4)
                st[1] += p
                fan_in[key].add(s_)
                if not si:
                    ext_peers[key].add(s_)

    def finalise(self, n_bins: int) -> np.ndarray:
        active_src = np.zeros(n_bins)
        active_dst = np.zeros(n_bins)
        fan_out = np.zeros(n_bins)
        fan_in = np.zeros(n_bins)
        ext_peers = np.zeros(n_bins)
        max_share = np.zeros(n_bins)
        syn_ratio = np.zeros(n_bins)
        rst_ratio = np.zeros(n_bins)
        by_bin: dict[int, list] = defaultdict(list)
        for (b, host), st in self.host_stats.items():
            if 0 <= b < n_bins:
                by_bin[b].append((host, st))
        for b, hosts in by_bin.items():
            totals = np.array([st[0] + st[1] for _, st in hosts])
            active_src[b] = sum(st[0] > 0 for _, st in hosts)
            active_dst[b] = sum(st[1] > 0 for _, st in hosts)
            fan_out[b] = max(len(self.fan_out.get((b, h), ())) for h, _ in hosts)
            fan_in[b] = max(len(self.fan_in.get((b, h), ())) for h, _ in hosts)
            ext_peers[b] = max(len(self.ext_peers.get((b, h), ()))
                               for h, _ in hosts)
            max_share[b] = totals.max() / max(totals.sum(), 1)
            syn_ratio[b] = max(st[2] / (st[0] + 20) for _, st in hosts)
            rst_ratio[b] = max(st[3] / (st[0] + 20) for _, st in hosts)
        distinct_src = np.array([len(self.src_sets.get(b, ()))
                                 for b in range(n_bins)], dtype=float)
        distinct_dst = np.array([len(self.dst_sets.get(b, ()))
                                 for b in range(n_bins)], dtype=float)
        edge_count = np.array([len(self.edges.get(b, ()))
                               for b in range(n_bins)], dtype=float)
        new_src = np.zeros(n_bins)
        new_edges = np.zeros(n_bins)
        seen_src: set = set()
        seen_edges: set = set()
        for b in range(n_bins):
            cur = self.src_sets.get(b, set())
            new_src[b] = len(cur - seen_src)
            seen_src |= cur
            cure = self.edges.get(b, set())
            new_edges[b] = len(cure - seen_edges)
            seen_edges |= cure
        entropy = np.zeros(n_bins)
        distinct_ports = np.zeros(n_bins)
        for b in range(n_bins):
            counts = np.array(list(self.port_pkts.get(b, {}).values()),
                              dtype=float)
            counts = counts[counts > 0]
            distinct_ports[b] = len(self.port_pkts.get(b, {}))
            if counts.sum() > 0:
                p = counts / counts.sum()
                entropy[b] = float(-(p * np.log(p)).sum())
        packets = np.array([self.packets.get(b, 0) for b in range(n_bins)],
                           dtype=float)
        flows_n = np.array([self.flows.get(b, 0) for b in range(n_bins)],
                           dtype=float)
        burst = np.zeros(n_bins)
        for b, sb in self.sub_bins.items():
            if 0 <= b < n_bins and sb.mean() > 0:
                burst[b] = sb.std() / max(sb.mean(), 1e-9)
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
            "rare_port_packet_frac": np.array(
                [self.rare_pkts.get(b, 0) for b in range(n_bins)]) / safe,
            "log_rare_port_hosts": np.log1p(
                [len(self.rare_hosts.get(b, ())) for b in range(n_bins)]),
            "small_packet_frac": np.array(
                [self.small_pkts.get(b, 0) for b in range(n_bins)]) / safe,
            "burstiness_cv": burst,
            "syn_noack_frac": np.array(
                [self.syn_noack_flows.get(b, 0)
                 for b in range(n_bins)]) / np.maximum(flows_n, 1),
            "log_coverage_packets": np.log1p(packets),
            "coverage_ratio": np.where(packets > 0, 1.0, 0.0),
        }
        return np.column_stack([cols[n] for n in HOST_FEATURES]
                               ).astype(np.float32)


# ------------------------------------------------------------- build ----
def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def build_day(day_id: str) -> dict:
    cache = EXT / f"states_{day_id}.npz"
    audit_path = EXT / f"states_{day_id}_audit.json"
    if cache.exists() and audit_path.exists():
        return json.loads(audit_path.read_text())
    zip_path = EXT / ZIPS[day_id]
    audit = {"day": day_id, "zip": ZIPS[day_id],
             "zip_bytes": zip_path.stat().st_size,
             "zip_sha256": sha256_of(zip_path), "members": []}
    parts, labels, hours = [], Counter(), Counter()
    host = HostAccumulator()
    seen_keys = np.empty(0, dtype=np.uint64)  # sorted
    dup_dropped = 0
    t_min = t_max = None
    done_members: list[str] = []
    ckpt = EXT / f"partial_{day_id}.pkl"
    if ckpt.exists():
        state = pickle.loads(ckpt.read_bytes())
        (parts, labels, hours, host, seen_keys, dup_dropped,
         t_min, t_max, done_members) = state
        print(f"resumed {day_id} after {done_members}", flush=True)
    # first pass per member to learn covered span is avoided: bins are
    # epoch-aligned 30s; offset fixed after seeing global min via a
    # provisional epoch bin index, rebased at finalise.
    with zipfile.ZipFile(zip_path) as zf:
        members = [m for m in zf.namelist() if m.lower().endswith(".csv")]
        audit["members"] = members
        for member in members:
            if member in done_members:
                continue
            with zf.open(member) as fh:
                reader = pd.read_csv(
                    fh, low_memory=False, encoding="utf-8-sig",
                    chunksize=400_000,
                    usecols=lambda c: c.strip() in USECOLS)
                for chunk in reader:
                    chunk.columns = [c.strip() for c in chunk.columns]
                    missing = set(USECOLS) - set(chunk.columns)
                    if missing:
                        raise ValueError(f"{member} missing {sorted(missing)}")
                    chunk = chunk.rename(columns=RENAME)
                    flows, stats = clean_flows(
                        chunk, member, day_first=False, year_min=2018,
                        year_max=2019, correct_12h=False)
                    # exact-duplicate drop (benign repeated across files)
                    key = pd.util.hash_pandas_object(
                        flows[["Flow ID", "timestamp", "label"]],
                        index=False).to_numpy()
                    _, first_idx = np.unique(key, return_index=True)
                    keep = np.zeros(len(key), dtype=bool)
                    keep[first_idx] = True
                    if len(seen_keys):
                        pos = np.searchsorted(seen_keys, key)
                        pos_c = np.minimum(pos, len(seen_keys) - 1)
                        keep &= seen_keys[pos_c] != key
                    seen_keys = np.union1d(seen_keys, key[keep])
                    dup_dropped += int((~keep).sum())
                    flows = flows[keep]
                    if flows.empty:
                        continue
                    for lab, n in flows["label"].value_counts().items():
                        labels[str(lab)] += int(n)
                    hours.update(flows["timestamp"].dt.hour.tolist())
                    lo, hi = flows["timestamp"].min(), flows["timestamp"].max()
                    t_min = lo if t_min is None else min(t_min, lo)
                    t_max = hi if t_max is None else max(t_max, hi)
                    flows = engineer_flow_features(flows)
                    parts.append(aggregate_network_states(
                        flows, window_seconds=30))
                    epoch_bin = (flows["timestamp"].astype("int64")
                                 // (30 * 10**9)).to_numpy()
                    host.add(flows, epoch_bin)
            done_members.append(member)
            tmp = ckpt.with_suffix(".tmp")
            tmp.write_bytes(pickle.dumps(
                (parts, labels, hours, host, seen_keys, dup_dropped,
                 t_min, t_max, done_members), protocol=4))
            os.replace(tmp, ckpt)
            print(f"built chunk-set {day_id} {member} "
                  f"labels={dict(labels)}", flush=True)
    # merge chunk states exactly as cross_dataset_r5 (sums/max/weighted)
    all_states = pd.concat(parts, ignore_index=True)
    sum_cols = [c for c in all_states.columns if c.endswith("_sum")] + \
        ["flow_count", "attack_flow_count"]
    max_cols = [c for c in all_states.columns if c.endswith("_max")]
    mean_cols = [c for c in all_states.columns
                 if c.endswith("_mean") and c != "is_attack_mean"]
    grouped = all_states.groupby("timestamp", sort=True)
    merged = grouped[sum_cols].sum()
    for c in max_cols:
        merged[c] = grouped[c].max()
    weights = all_states["flow_count"].to_numpy(dtype=float)
    for c in mean_cols:
        tmp = pd.DataFrame({
            "timestamp": all_states["timestamp"],
            "w": all_states[c].fillna(0).to_numpy(dtype=float) * weights})
        merged[c] = tmp.groupby("timestamp")["w"].sum() / \
            merged["flow_count"].replace(0, np.nan)
    merged = merged.reset_index()
    full = pd.date_range(merged["timestamp"].min(),
                         merged["timestamp"].max(), freq="30s",
                         name="timestamp")
    merged = merged.set_index("timestamp").reindex(full).reset_index()
    empty = merged["flow_count"].isna() | merged["flow_count"].eq(0)
    feature_cols = [c for c in merged.columns if c not in
                    ("timestamp", "flow_count", "attack_flow_count",
                     "is_empty_window", "is_attack_mean")]
    merged.loc[empty, feature_cols] = 0.0
    merged["flow_count"] = merged["flow_count"].fillna(0).astype("int64")
    merged["attack_flow_count"] = merged["attack_flow_count"].fillna(0) \
        .astype("int64")
    merged["is_attack_mean"] = np.where(
        merged["flow_count"] > 0,
        merged["attack_flow_count"] / merged["flow_count"], 0.0)
    merged["is_empty_window"] = empty.to_numpy(dtype=bool)
    # rebase host bins onto merged grid
    grid_epoch = (merged["timestamp"].astype("int64")
                  // (30 * 10**9)).to_numpy()
    offset = int(grid_epoch[0])
    for attr in ("src_sets", "dst_sets", "edges", "port_pkts",
                 "rare_hosts", "sub_bins"):
        d = getattr(host, attr)
        setattr(host, attr, {k - offset: v for k, v in d.items()})
    for attr in ("host_stats", "fan_out", "fan_in", "ext_peers"):
        d = getattr(host, attr)
        setattr(host, attr, {(b - offset, h): v for (b, h), v in d.items()})
    for attr in ("packets", "rare_pkts", "small_pkts",
                 "syn_noack_flows", "flows"):
        d = getattr(host, attr)
        setattr(host, attr, Counter({k - offset: v for k, v in d.items()}))
    host_arr = host.finalise(len(merged))
    agg = merged[list(AGG_FEATURES)].to_numpy(dtype=np.float32)
    X = np.concatenate([agg, host_arr,
                        np.ones((len(merged), 1), np.float32)], 1)
    intensity = merged["is_attack_mean"].to_numpy(dtype=np.float32)
    np.savez_compressed(
        cache, X=X, intensity=intensity,
        attack=(intensity > 0).astype(np.float32),
        timestamps=merged["timestamp"].astype(str).to_numpy(),
        flow_count=merged["flow_count"].to_numpy())
    audit.update({
        "states": int(len(merged)), "empty_states": int(empty.sum()),
        "flows": int(merged["flow_count"].sum()),
        "attack_flows": int(merged["attack_flow_count"].sum()),
        "labels": dict(labels), "duplicates_dropped": dup_dropped,
        "hours_present": sorted(int(h) for h in hours),
        "timestamp_min": str(t_min), "timestamp_max": str(t_max),
        "attack_state_prevalence": float((intensity > 0).mean()),
        "feature_finite_frac": float(np.isfinite(X).mean())})
    audit_path.write_text(json.dumps(audit, indent=2))
    ckpt.unlink(missing_ok=True)
    print("built", day_id, {k: audit[k] for k in
          ("states", "flows", "attack_state_prevalence")}, flush=True)
    return audit


def load_external() -> dict[str, dict]:
    out = {}
    for day_id in ZIPS:
        z = np.load(EXT / f"states_{day_id}.npz")
        out[day_id] = {"X": z["X"], "intensity": z["intensity"],
                       "attack": z["attack"]}
    return out


def cse_arrays(days: list[str]) -> dict[str, dict]:
    """CSE-CIC train-day arrays, LOFO surface (full-coverage host,
    uncovered DDoS days train-mean imputed + mask 0). Test sealed."""
    covered = [d for d in TRAIN_DAYS if d in COVERED]
    host_means = []
    for d in covered:
        states = prog.states_for(d, 30)
        host_means.append(np.load(
            ROOT / f"data/host_graph_full/{d}_host_features.npy"))
    host_mean = np.concatenate(host_means).mean(0)
    out = {}
    for day in days:
        states = prog.states_for(day, 30)
        agg = states[list(AGG_FEATURES)].to_numpy(dtype=np.float32)
        if day in COVERED:
            host = np.load(
                ROOT / f"data/host_graph_full/{day}_host_features.npy")
            mask = np.ones((len(states), 1), np.float32)
        else:
            host = np.tile(host_mean, (len(states), 1)).astype(np.float32)
            mask = np.zeros((len(states), 1), np.float32)
        intensity = states["is_attack_mean"].to_numpy(dtype=np.float32)
        out[day] = {"X": np.concatenate([agg, host, mask], 1),
                    "intensity": intensity,
                    "attack": (intensity > 0).astype(np.float32)}
    return out


def windows(arrays: dict, days: list[str], dim: int = 49) -> dict:
    seqs, ys, rs, day_list = [], [], [], []
    for day in days:
        a = arrays[day]
        X = a["X"][:, :dim]
        n = len(X) - (HIST + FUT) + 1
        win = np.lib.stride_tricks.sliding_window_view(
            X, (HIST + FUT, dim))[:, 0]
        seqs.append(np.ascontiguousarray(win[:n, :HIST]))
        end = np.arange(n) + HIST - 1
        ys.append(np.column_stack(
            [a["attack"][end + h] for h in HORIZON_STEPS]).astype(np.float32))
        rs.append(np.column_stack(
            [a["intensity"][end + h] for h in HORIZON_STEPS]
        ).astype(np.float32))
        day_list += [day] * n
    return {"seq": np.concatenate(seqs), "y": np.concatenate(ys),
            "r": np.concatenate(rs), "days": np.array(day_list)}


# ------------------------------------------------------------ models ----
def norm_stats(seq):
    dim = seq.shape[2]
    mean = seq.reshape(-1, dim).mean(0)
    std = seq.reshape(-1, dim).std(0)
    std[std < 1e-6] = 1.0
    return mean, std


def to_tensor(seq, mean, std):
    return torch.tensor(np.nan_to_num((seq - mean) / std),
                        dtype=torch.float32)


def make_model(kind: str, dim: int):
    if kind == "sentinelnet":
        return SentinelNet(input_dim=dim)
    return prog.GRUForecaster(input_dim=dim, hidden_dim=64,
                              dropout=0.2, layers=2)


def train_model(kind, train_w, seed, epochs=20, lr=1e-3, model=None,
                mean=None, std=None):
    gen = seed_everything(seed)
    if mean is None:
        mean, std = norm_stats(train_w["seq"])
    xt = to_tensor(train_w["seq"], mean, std)
    if model is None:
        model = make_model(kind, train_w["seq"].shape[2])
    pw = torch.tensor(
        np.clip((1 - train_w["y"].mean(0))
                / np.maximum(train_w["y"].mean(0), 1e-4), 1, 100),
        dtype=torch.float32)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    dl = DataLoader(TensorDataset(xt, torch.tensor(train_w["y"]),
                                  torch.tensor(train_w["r"])),
                    batch_size=256, shuffle=True, generator=gen)
    for _ in range(epochs):
        model.train()
        for x, y, r in dl:
            opt.zero_grad()
            logits, inten = model(x)
            loss = F.binary_cross_entropy_with_logits(
                logits, y, pos_weight=pw) + 2 * F.l1_loss(inten, r)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
    model.eval()
    return model, mean, std


def predict(model, w, mean, std):
    x = to_tensor(w["seq"], mean, std)
    with torch.no_grad():
        return np.concatenate([
            torch.sigmoid(model(x[i:i + 1024])[0]).numpy()
            for i in range(0, len(x), 1024)])


# ------------------------------------------------------------ metrics ---
def day_metrics(y, p):
    out = {"n": int(len(y)), "prevalence": float(y.mean()),
           "alarm_rate_0.5": float((p >= 0.5).mean()),
           "f1_0.5": float(f1_score(y, p >= 0.5, zero_division=0))}
    if 0 < y.sum() < len(y):
        out["roc"] = float(roc_auc_score(y, p))
        out["pr"] = float(average_precision_score(y, p))
        neg = y == 0
        out["fpr_0.5"] = float((p[neg] >= 0.5).mean())
    else:
        out["roc"] = out["pr"] = out["fpr_0.5"] = None
    out["benign_windows"] = int((y == 0).sum())
    out["low_support"] = bool(out["benign_windows"] < 30)
    return out


def _metric(y, p, name):
    if name == "roc":
        return roc_auc_score(y, p) if 0 < y.sum() < len(y) else np.nan
    return f1_score(y, p >= 0.5, zero_division=0)


def day_bootstrap(per_day: dict, draws=10_000, seed=0):
    """per_day: day -> (y, p). Resample days, pooled metric."""
    days = list(per_day)
    rng = np.random.default_rng(seed)
    out = {}
    for name in ("roc", "f1"):
        vals = []
        for _ in range(draws):
            pick = rng.choice(days, size=len(days), replace=True)
            y = np.concatenate([per_day[d]["y"] for d in pick])
            p = np.concatenate([per_day[d]["p"] for d in pick])
            vals.append(_metric(y, p, name))
        vals = np.array(vals, dtype=float)
        vals = vals[np.isfinite(vals)]
        out[name] = {"mean": float(vals.mean()),
                     "ci95": [float(np.percentile(vals, 2.5)),
                              float(np.percentile(vals, 97.5))],
                     "draws_finite": int(len(vals))}
    return out


def paired_delta_bootstrap(a: dict, b: dict, draws=10_000, seed=0):
    """Delta b-a ROC/F1, same resampled days for both."""
    days = list(a)
    rng = np.random.default_rng(seed)
    out = {}
    for name in ("roc", "f1"):
        vals = []
        for _ in range(draws):
            pick = rng.choice(days, size=len(days), replace=True)
            ya = np.concatenate([a[d]["y"] for d in pick])
            pa = np.concatenate([a[d]["p"] for d in pick])
            pb = np.concatenate([b[d]["p"] for d in pick])
            vals.append(_metric(ya, pb, name) - _metric(ya, pa, name))
        vals = np.array(vals, dtype=float)
        vals = vals[np.isfinite(vals)]
        out[name] = {"mean": float(vals.mean()),
                     "ci95": [float(np.percentile(vals, 2.5)),
                              float(np.percentile(vals, 97.5))]}
    return out


def evaluate_arm(per_day: dict) -> dict:
    days = list(per_day)
    y = np.concatenate([per_day[d]["y"] for d in days])
    p = np.concatenate([per_day[d]["p"] for d in days])
    # ADR-0068 amendment sensitivity: high-intensity label + Spearman
    hi = {d: {"y": (per_day[d]["inten"] >= 0.5).astype(float),
              "p": per_day[d]["p"]} for d in days}
    sens = {"per_day": {}, "day_bootstrap": day_bootstrap(hi)}
    for d in days:
        sens["per_day"][d] = {
            **day_metrics(hi[d]["y"], hi[d]["p"]),
            "spearman_score_intensity": float(
                spearmanr(per_day[d]["p"], per_day[d]["inten"]).statistic)}
    return {"per_day": {d: day_metrics(per_day[d]["y"], per_day[d]["p"])
                        for d in days},
            "pooled": day_metrics(y, p),
            "day_bootstrap": day_bootstrap(per_day),
            "sensitivity_intensity_ge_0.5": sens}


def ensemble_predict(kind, train_w, eval_w_by_day, seeds=SEEDS,
                     epochs=20):
    """Train per seed, return (per_day mean prob, models+stats)."""
    probs = {d: [] for d in eval_w_by_day}
    trained = []
    for seed in seeds:
        model, mean, std = train_model(kind, train_w, seed, epochs=epochs)
        trained.append((model, mean, std))
        for d, w in eval_w_by_day.items():
            probs[d].append(predict(model, w, mean, std)[:, 0])
        print(f"  {kind} seed {seed} done", flush=True)
    per_day = {d: {"y": eval_w_by_day[d]["y"][:, 0],
                   "p": np.mean(probs[d], axis=0),
                   "inten": eval_w_by_day[d]["r"][:, 0]}
               for d in eval_w_by_day}
    return per_day, trained


# -------------------------------------------------------------- stages --
def stage_build():
    EXT.mkdir(parents=True, exist_ok=True)
    audits = {d: build_day(d) for d in ZIPS}
    report = load_report()
    report["dataset"] = {
        "name": "CIC-DDoS2019",
        "citation": "Sharafaldin et al., ICCST 2019, "
                    "DOI 10.1109/CCST.2019.8888419",
        "source": "huggingface.co/datasets/bencorn/CICDDoS2019 "
                  "(mirror; licence permits redistribution with citation; "
                  "official download form-gated)",
        "rename_mapping": RENAME,
        "audits": audits}
    # Exp B parity audit vs CSE-CIC train distribution
    ext = load_external()
    cse = cse_arrays(TRAIN_DAYS)
    cse_X = np.concatenate([cse[d]["X"] for d in TRAIN_DAYS])
    names = list(AGG_FEATURES) + [f"host_{n}" for n in HOST_FEATURES] \
        + ["host_coverage_mask"]
    dist = {}
    for j, name in enumerate(names):
        row = {"cse_train_median": float(np.nanmedian(cse_X[:, j])),
               "cse_train_q90": float(np.nanpercentile(cse_X[:, j], 90))}
        for d in ZIPS:
            row[f"ext_{d}_median"] = float(np.nanmedian(ext[d]["X"][:, j]))
            row[f"ext_{d}_q90"] = float(np.nanpercentile(ext[d]["X"][:, j], 90))
        dist[name] = row
    report["exp_b_parity"] = {
        "criteria": "ADR-0068: rename-complete, >=99% ts parse, both "
                    "classes/day, >=200 h1 windows/day, synthetic parity "
                    "unit test",
        "distribution_quantiles": dist,
        "host_semantics": "flow-derived; small_packet_frac/"
                          "burstiness_cv/syn_noack_frac approximated; "
                          "coverage_ratio=1 by construction; internal="
                          "192.168.50.0/24; mask=1"}
    save_report(report)
    print(json.dumps({d: {k: audits[d][k] for k in
          ("states", "flows", "labels", "attack_state_prevalence",
           "duplicates_dropped", "hours_present")} for d in audits},
          indent=2))


def stage_exp():
    ext = load_external()
    cse = cse_arrays(TRAIN_DAYS)
    ext_w = {d: windows(ext, [d]) for d in ZIPS}
    report = load_report()
    arms = {}
    trained_a1 = None
    specs = {
        "A1_sentinelnet49_fulltrain": ("sentinelnet", TRAIN_DAYS, 49),
        "A2_gru24_agg_fulltrain": ("gru", TRAIN_DAYS, 24),
        "A3_sentinelnet49_noddos": ("sentinelnet", NO_DDOS_DAYS, 49),
    }
    per_day_store = {}
    for arm, (kind, days, dim) in specs.items():
        print(arm, flush=True)
        train_w = windows(cse, days, dim=dim)
        eval_w = {d: windows(ext, [d], dim=dim) for d in ZIPS}
        per_day, trained = ensemble_predict(kind, train_w, eval_w)
        per_day_store[arm] = per_day
        arms[arm] = evaluate_arm(per_day)
        if arm.startswith("A1"):
            trained_a1 = trained
        print(arm, arms[arm]["pooled"], arms[arm]["day_bootstrap"],
              flush=True)
    report["exp_a"] = arms

    # Exp C: both directions
    days = list(ZIPS)
    c1_per_day, c2_per_day = {}, {}
    for i, ft_day in enumerate(days):
        eval_day = days[1 - i]
        print(f"C1 finetune {ft_day} -> eval {eval_day}", flush=True)
        probs = []
        for seed, (model, mean, std) in zip(SEEDS, trained_a1):
            import copy
            m = copy.deepcopy(model)
            m, _, _ = train_model("sentinelnet", ext_w[ft_day], seed,
                                  epochs=5, lr=3e-4, model=m,
                                  mean=mean, std=std)
            probs.append(predict(m, ext_w[eval_day], mean, std)[:, 0])
        c1_per_day[eval_day] = {"y": ext_w[eval_day]["y"][:, 0],
                                "p": np.mean(probs, axis=0),
                                "inten": ext_w[eval_day]["r"][:, 0]}
        print(f"C2 local-train {ft_day} -> eval {eval_day}", flush=True)
        per_day, _ = ensemble_predict(
            "sentinelnet", ext_w[ft_day], {eval_day: ext_w[eval_day]})
        c2_per_day[eval_day] = per_day[eval_day]
    report["exp_c"] = {
        "C1_finetune_1day": evaluate_arm(c1_per_day),
        "C2_localtrain_1day": evaluate_arm(c2_per_day),
        "C1_minus_A1_paired_day_bootstrap": paired_delta_bootstrap(
            per_day_store["A1_sentinelnet49_fulltrain"], c1_per_day),
        "C2_minus_A1_paired_day_bootstrap": paired_delta_bootstrap(
            per_day_store["A1_sentinelnet49_fulltrain"], c2_per_day)}
    save_report(report)
    print(json.dumps(report["exp_c"], indent=2))


def load_report():
    if REPORT.exists():
        return json.loads(REPORT.read_text())
    return {"adr": "0068 predeclared; 0069 results",
            "generated": time.strftime("%Y-%m-%d %H:%M:%S")}


def save_report(report):
    REPORT.write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["build", "exp", "dann"])
    args = ap.parse_args()
    if args.stage == "build":
        stage_build()
    elif args.stage == "exp":
        stage_exp()
    else:
        from scripts.ddos_external_dann import stage_dann
        stage_dann()
