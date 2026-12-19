"""Packet-level features (Phase W1, ADR-0038).

24 per-state features from the six packet-level groups named in the
originating problem statement: TTL values/variance, TCP window size,
IP fragment flags, payload size distribution, port-scan signatures,
retransmission counts, plus protocol mix. Definitions are predeclared
in ADR-0038; do not change formulas after seeing test results.

Extraction is per capture entry into mergeable sufficient statistics
(sums, sums of squares, counts, bin counts, small sets, within-entry
order counters), then exact merge across entries. Capture-observed
counting, no dedup, consistent with ADR-0017/0023/0030. Sequential-port
and retransmission detection are within-entry only (undercount across
captures, never invented).
"""
from __future__ import annotations

import socket
import struct
from collections import defaultdict
from pathlib import Path

import numpy as np

from src.pipeline.host_graph import state_index

FEATURES = [
    "ttl_mean", "ttl_std", "log_ttl_distinct", "ttl_low_frac",
    "win_log_mean", "win_log_std", "zero_window_frac", "log_window_max",
    "frag_frac", "frag_mf_frac", "log_frag_count",
    "payload_mean", "payload_std", "payload_zero_frac",
    "payload_large_frac", "payload_size_entropy",
    "log_max_dst_ports_per_src", "log_scan_srcs", "scan_src_frac",
    "seq_port_frac", "retrans_frac", "log_retrans_count",
    "tcp_frac", "udp_frac",
]
PAYLOAD_BINS = [0, 1, 65, 257, 513, 1025, 1461]  # bin starts; 7 bins
TH_SYN, TH_ACK = 0x02, 0x10
GRID_START = 8 * 3600  # state 0 = 08:00 AST (ADR-0019/0030)
MAX_STATE = 1440


def iter_packets_packetlevel(path: Path):
    """Yield (ts, src, dst, sport, dport, proto, flags, seq, ttl,
    frag_mf, frag_offset, window, payload_len) for IPv4 packets."""
    with open(path, "rb") as fh:
        magic = fh.read(4)
        if magic not in (b"\xd4\xc3\xb2\xa1", b"\xa1\xb2\xc3\xd4",
                         b"\x4d\x3c\xb2\xa1", b"\xa1\xb2\x3c\x4d"):
            fh.seek(0)
            yield from _iter_dpkt(fh)
            return
        endian = "<" if magic in (b"\xd4\xc3\xb2\xa1", b"\x4d\x3c\xb2\xa1") else ">"
        nano = magic in (b"\x4d\x3c\xb2\xa1", b"\xa1\xb2\x3c\x4d")
        fh.read(20)
        hdr = struct.Struct(endian + "IIII")
        while True:
            raw = fh.read(16)
            if len(raw) < 16:
                return
            sec, frac, incl, _orig = hdr.unpack(raw)
            buf = fh.read(incl)
            if len(buf) < incl:
                return
            if len(buf) < 34 or buf[12:14] != b"\x08\x00":
                continue
            ip = buf[14:]
            ihl = (ip[0] & 0x0F) * 4
            if len(ip) < ihl + 4 or ihl < 20:
                continue
            total_len = struct.unpack_from("!H", ip, 2)[0]
            frag_field = struct.unpack_from("!H", ip, 6)[0]
            ttl = ip[8]
            proto = ip[9]
            src = socket.inet_ntoa(ip[12:16])
            dst = socket.inet_ntoa(ip[16:20])
            seg = ip[ihl:]
            sport = dport = flags = seq = window = 0
            transport_hlen = 0
            if proto in (6, 17) and len(seg) >= 4:
                sport, dport = struct.unpack_from("!HH", seg)
            if proto == 6 and len(seg) >= 16:
                seq = struct.unpack_from("!I", seg, 4)[0]
                flags = seg[13]
                window = struct.unpack_from("!H", seg, 14)[0]
                transport_hlen = (seg[12] >> 4) * 4
            elif proto == 17:
                transport_hlen = 8
            ip_payload = (total_len - ihl) if total_len else (incl - 14 - ihl)
            payload = max(ip_payload - transport_hlen, 0)
            ts = sec + frac / (1e9 if nano else 1e6)
            yield (ts, src, dst, sport, dport, proto, flags, seq, ttl,
                   bool(frag_field & 0x2000), frag_field & 0x1FFF,
                   window, payload)


def _iter_dpkt(fh):
    import dpkt
    try:
        reader = dpkt.pcap.Reader(fh)
    except Exception:
        fh.seek(0)
        reader = dpkt.pcapng.Reader(fh)
    while True:
        try:
            ts, buf = next(reader)
        except Exception:
            return
        try:
            eth = dpkt.ethernet.Ethernet(buf)
            ip = eth.data
            if not isinstance(ip, dpkt.ip.IP):
                continue
        except Exception:
            continue
        sport = dport = flags = seq = window = 0
        payload = len(ip.data) if ip.data else 0
        if isinstance(ip.data, (dpkt.tcp.TCP, dpkt.udp.UDP)):
            sport, dport = ip.data.sport, ip.data.dport
            payload = len(ip.data.data)
        if isinstance(ip.data, dpkt.tcp.TCP):
            flags, seq, window = ip.data.flags, ip.data.seq, ip.data.win
        yield (ts, socket.inet_ntoa(ip.src), socket.inet_ntoa(ip.dst),
               sport, dport, ip.p, flags, seq, ip.ttl,
               bool(ip.mf), ip.offset, window, payload)


def _payload_bin(payload: int) -> int:
    for i in range(len(PAYLOAD_BINS) - 1, -1, -1):
        if payload >= PAYLOAD_BINS[i]:
            return i
    return 0


def aggregate_partial(path: Path) -> dict:
    """Sufficient statistics for one capture entry, keyed by state."""
    agg = {
        "packets": defaultdict(int), "tcp": defaultdict(int),
        "udp": defaultdict(int),
        "ttl_sum": defaultdict(float), "ttl_sumsq": defaultdict(float),
        "ttl_low": defaultdict(int), "ttl_values": defaultdict(set),
        "win_log_sum": defaultdict(float), "win_log_sumsq": defaultdict(float),
        "zero_window": defaultdict(int), "window_max": defaultdict(int),
        "frag": defaultdict(int), "frag_mf": defaultdict(int),
        "payload_sum": defaultdict(float),
        "payload_sumsq": defaultdict(float),
        "payload_zero": defaultdict(int), "payload_large": defaultdict(int),
        "payload_bins": defaultdict(lambda: [0] * 7),
        "attempt_ports": defaultdict(set),   # (state, src) -> dports
        "seq_pairs": defaultdict(int), "seq_hits": defaultdict(int),
        "tcp_payload_pkts": defaultdict(int), "retrans": defaultdict(int),
        "total_packets": 0,
    }
    seen_seq: set[int] = set()
    last_attempt_port: dict[tuple, int] = {}
    for (ts, src, dst, sport, dport, proto, flags, seq, ttl,
         mf, offset, window, payload) in iter_packets_packetlevel(path):
        s = state_index(ts, GRID_START)
        if s < 0 or s >= MAX_STATE:
            continue
        agg["total_packets"] += 1
        agg["packets"][s] += 1
        agg["ttl_sum"][s] += ttl
        agg["ttl_sumsq"][s] += ttl * ttl
        if ttl <= 32:
            agg["ttl_low"][s] += 1
        agg["ttl_values"][s].add(ttl)
        if mf or offset > 0:
            agg["frag"][s] += 1
        if mf:
            agg["frag_mf"][s] += 1
        agg["payload_sum"][s] += payload
        agg["payload_sumsq"][s] += payload * payload
        if payload == 0:
            agg["payload_zero"][s] += 1
        if payload > 1200:
            agg["payload_large"][s] += 1
        agg["payload_bins"][s][_payload_bin(payload)] += 1
        if proto == 6:
            agg["tcp"][s] += 1
            lw = np.log1p(window)
            agg["win_log_sum"][s] += float(lw)
            agg["win_log_sumsq"][s] += float(lw * lw)
            if window == 0:
                agg["zero_window"][s] += 1
            if window > agg["window_max"][s]:
                agg["window_max"][s] = window
            if flags & TH_SYN and not flags & TH_ACK and dport:
                agg["attempt_ports"][(s, src)].add(dport)
                key = (src, dst)
                prev = last_attempt_port.get(key)
                if prev is not None:
                    agg["seq_pairs"][s] += 1
                    if dport == prev + 1:
                        agg["seq_hits"][s] += 1
                last_attempt_port[key] = dport
            if payload > 0:
                agg["tcp_payload_pkts"][s] += 1
                h = hash((src, dst, sport, dport, seq))
                if h in seen_seq:
                    agg["retrans"][s] += 1
                else:
                    seen_seq.add(h)
        elif proto == 17:
            agg["udp"][s] += 1
    return {k: (dict(v) if isinstance(v, defaultdict) else v)
            for k, v in agg.items()}


def merge_partials(partials, n_states: int, grid_offset: int) -> np.ndarray:
    """Exact merge of partial dicts -> (n_states, 24) float32.

    grid_offset: state-grid index of states row 0 (as pcap_full_merge).
    """
    n = n_states
    tot = {k: np.zeros(MAX_STATE) for k in (
        "packets", "tcp", "udp", "ttl_sum", "ttl_sumsq", "ttl_low",
        "win_log_sum", "win_log_sumsq", "zero_window", "frag", "frag_mf",
        "payload_sum", "payload_sumsq", "payload_zero", "payload_large",
        "seq_pairs", "seq_hits", "tcp_payload_pkts", "retrans")}
    window_max = np.zeros(MAX_STATE)
    payload_bins = np.zeros((MAX_STATE, 7))
    # Distinct counts via int64-encoded streams + np.unique: dict-of-sets
    # merge OOM-killed at full coverage in ADR-0030 merge; same lesson.
    ttl_enc, port_enc = [], []
    src_ids: dict[str, int] = {}
    for agg in partials:
        for k, arr in tot.items():
            for s, c in agg[k].items():
                arr[s] += c
        for s, v in agg["window_max"].items():
            window_max[s] = max(window_max[s], v)
        for s, bins in agg["payload_bins"].items():
            payload_bins[s] += bins
        ttl_enc.extend(s * 256 + v for s, vals in agg["ttl_values"].items()
                       for v in vals)
        for (s, src), ports in agg["attempt_ports"].items():
            sid = src_ids.setdefault(src, len(src_ids))
            base = (s * (1 << 20) + sid) * 65536
            port_enc.extend(base + port for port in ports)
    sl = slice(grid_offset, grid_offset + n)
    t = {k: v[sl] for k, v in tot.items()}
    pkts = np.maximum(t["packets"], 1)
    tcp = np.maximum(t["tcp"], 1)

    def mean_std(total, sumsq, count):
        mean = total / np.maximum(count, 1)
        var = np.maximum(sumsq / np.maximum(count, 1) - mean ** 2, 0)
        return np.where(count > 0, mean, 0), np.where(count > 0, np.sqrt(var), 0)

    ttl_mean, ttl_std = mean_std(t["ttl_sum"], t["ttl_sumsq"], t["packets"])
    win_mean, win_std = mean_std(t["win_log_sum"], t["win_log_sumsq"], t["tcp"])
    pay_mean, pay_std = mean_std(t["payload_sum"], t["payload_sumsq"],
                                 t["packets"])
    if ttl_enc:
        uniq = np.unique(np.array(ttl_enc, np.int64))
        ttl_distinct = np.bincount(uniq // 256,
                                   minlength=MAX_STATE)[sl].astype(float)
    else:
        ttl_distinct = np.zeros(n)
    bins = payload_bins[sl]
    p = bins / np.maximum(bins.sum(1, keepdims=True), 1)
    entropy = np.where(bins.sum(1) > 0,
                       -(p * np.log(np.maximum(p, 1e-12))).sum(1), 0)
    max_ports = np.zeros(n)
    scan_srcs = np.zeros(n)
    attempt_srcs = np.zeros(n)
    if port_enc:
        uniq = np.unique(np.array(port_enc, np.int64))
        groups, counts = np.unique(uniq // 65536, return_counts=True)
        states_abs = groups // (1 << 20)
        rows = states_abs - grid_offset
        keep = (rows >= 0) & (rows < n)
        rows, counts = rows[keep], counts[keep]
        attempt_srcs = np.bincount(rows, minlength=n).astype(float)
        scan_srcs = np.bincount(rows[counts >= 10],
                                minlength=n).astype(float)
        np.maximum.at(max_ports, rows, counts)
    cols = {
        "ttl_mean": ttl_mean, "ttl_std": ttl_std,
        "log_ttl_distinct": np.log1p(ttl_distinct),
        "ttl_low_frac": t["ttl_low"] / pkts,
        "win_log_mean": win_mean, "win_log_std": win_std,
        "zero_window_frac": t["zero_window"] / tcp,
        "log_window_max": np.log1p(window_max[sl]),
        "frag_frac": t["frag"] / pkts, "frag_mf_frac": t["frag_mf"] / pkts,
        "log_frag_count": np.log1p(t["frag"]),
        "payload_mean": pay_mean, "payload_std": pay_std,
        "payload_zero_frac": t["payload_zero"] / pkts,
        "payload_large_frac": t["payload_large"] / pkts,
        "payload_size_entropy": entropy,
        "log_max_dst_ports_per_src": np.log1p(max_ports),
        "log_scan_srcs": np.log1p(scan_srcs),
        "scan_src_frac": scan_srcs / np.maximum(attempt_srcs, 1),
        "seq_port_frac": t["seq_hits"] / np.maximum(t["seq_pairs"], 1),
        "retrans_frac": t["retrans"] / np.maximum(t["tcp_payload_pkts"], 1),
        "log_retrans_count": np.log1p(t["retrans"]),
        "tcp_frac": t["tcp"] / pkts, "udp_frac": t["udp"] / pkts,
    }
    out = np.column_stack([cols[name] for name in FEATURES]).astype(np.float32)
    out[t["packets"] == 0] = 0
    return out
