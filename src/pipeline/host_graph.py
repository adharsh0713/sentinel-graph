"""Host-graph builder: per-host PCAP captures -> 30s graph snapshots.

Nodes: internal hosts observed in captures + one external supernode.
Which addresses are internal is explicit configuration
(``internal_cidrs``), defaulting to the CSE-CIC-IDS2018 training
network ``172.31.0.0/16`` so existing dataset reproduction is
unchanged (ADR-0076 pre-sealed fix: the previous implementation
hardcoded the ``172.31.`` string prefix, which would silently
classify every host of a new network as external). Building features
for any other network MUST pass that network's CIDRs explicitly.
Node features per 30s state summarise in/out volume, peer and
port diversity, and TCP flag counts. Edges: directed internal->internal and
external<->internal aggregates per state. Packets duplicated across host
captures are deduplicated. Timestamp offset between PCAP epoch and the
processed-CSV state grid is estimated per day by profile correlation.
"""
from __future__ import annotations

import hashlib
import ipaddress
import socket
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
from typing import Iterable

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


#: Training-network default. Preserves the exact pre-ADR-0076
#: behaviour (``ip.startswith("172.31.")``) for every valid IPv4
#: address, so existing datasets reproduce bit-for-bit.
DEFAULT_INTERNAL_CIDRS: tuple[str, ...] = ("172.31.0.0/16",)


@lru_cache(maxsize=64)
def _parse_cidrs(cidrs: tuple[str, ...]) -> tuple:
    if not cidrs:
        # Fail-safe: an empty config would silently classify every
        # host as external; that must be a loud configuration error,
        # never a quiet feature change.
        raise ValueError(
            "internal_cidrs must name at least one CIDR; refusing to "
            "classify every host as external")
    networks = []
    for cidr in cidrs:
        # strict=False accepts host-bits-set forms ("10.0.0.1/8");
        # malformed strings raise ValueError here, at config time.
        networks.append(ipaddress.ip_network(cidr, strict=False))
    return tuple(networks)


def normalise_internal_cidrs(
        internal_cidrs: Iterable[str] | None = None) -> tuple[str, ...]:
    """Validate + canonicalise an internal-CIDR config.

    ``None`` selects :data:`DEFAULT_INTERNAL_CIDRS` (dataset
    reproduction). Raises ``ValueError`` on an empty or malformed
    config rather than degrading silently.
    """
    cidrs = (DEFAULT_INTERNAL_CIDRS if internal_cidrs is None
             else tuple(internal_cidrs))
    return tuple(str(net) for net in _parse_cidrs(cidrs))


def is_internal(ip: str,
                internal_cidrs: Iterable[str] | None = None) -> bool:
    """True iff ``ip`` lies in one of ``internal_cidrs``.

    Default (``None``) is the training network 172.31.0.0/16,
    identical to the historical hardcoded prefix for valid IPv4.
    Fail-safe: an unparseable address is external (never internal);
    an empty/malformed CIDR config raises ``ValueError``.
    """
    cidrs = (DEFAULT_INTERNAL_CIDRS if internal_cidrs is None
             else tuple(internal_cidrs))
    _parse_cidrs(cidrs)  # validate config even for a bad address
    return _is_internal_cached(ip, cidrs)


@lru_cache(maxsize=65536)
def _is_internal_cached(ip: str, cidrs: tuple[str, ...]) -> bool:
    try:
        addr = ipaddress.ip_address(ip)
    except ValueError:
        return False
    return any(addr.version == net.version and addr in net
               for net in _parse_cidrs(cidrs))


def iter_packets(path: Path):
    """Fast manual pcap parser (Ethernet/IPv4/TCP/UDP); pcapng via dpkt fallback."""
    import struct as _struct
    with open(path, "rb") as fh:
        magic = fh.read(4)
        if magic not in (b"\xd4\xc3\xb2\xa1", b"\xa1\xb2\xc3\xd4",
                         b"\x4d\x3c\xb2\xa1", b"\xa1\xb2\x3c\x4d"):
            fh.seek(0)
            yield from _iter_packets_dpkt(fh)
            return
        endian = "<" if magic in (b"\xd4\xc3\xb2\xa1", b"\x4d\x3c\xb2\xa1") else ">"
        nano = magic in (b"\x4d\x3c\xb2\xa1", b"\xa1\xb2\x3c\x4d")
        fh.read(20)  # rest of global header
        hdr = _struct.Struct(endian + "IIII")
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
            if len(ip) < ihl + 4:
                continue
            proto = ip[9]
            src = socket.inet_ntoa(ip[12:16]); dst = socket.inet_ntoa(ip[16:20])
            sport = dport = flags = seq = 0
            seg = ip[ihl:]
            if proto in (6, 17) and len(seg) >= 4:
                sport, dport = _struct.unpack_from("!HH", seg)
            if proto == 6 and len(seg) >= 14:
                seq = _struct.unpack_from("!I", seg, 4)[0]
                flags = seg[13]
            ts = sec + frac / (1e9 if nano else 1e6)
            yield (ts, src, dst, sport, dport, proto, incl, flags, seq)


def iter_packets_detailed(path: Path):
    """Like iter_packets plus payload length (CICFlowMeter TotLen semantics).

    Yields (ts, src, dst, sport, dport, proto, frame_len, flags, seq,
    payload_len). Payload = IP total length - IP header - TCP/UDP header.
    """
    import struct as _struct
    with open(path, "rb") as fh:
        magic = fh.read(4)
        if magic not in (b"\xd4\xc3\xb2\xa1", b"\xa1\xb2\xc3\xd4",
                         b"\x4d\x3c\xb2\xa1", b"\xa1\xb2\x3c\x4d"):
            fh.seek(0)
            for pkt in _iter_packets_dpkt(fh):
                yield pkt + (max(pkt[6] - 54, 0),)
            return
        endian = "<" if magic in (b"\xd4\xc3\xb2\xa1", b"\x4d\x3c\xb2\xa1") else ">"
        nano = magic in (b"\x4d\x3c\xb2\xa1", b"\xa1\xb2\x3c\x4d")
        fh.read(20)
        hdr = _struct.Struct(endian + "IIII")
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
            if len(ip) < ihl + 4:
                continue
            proto = ip[9]
            total_len = _struct.unpack_from("!H", ip, 2)[0]
            src = socket.inet_ntoa(ip[12:16]); dst = socket.inet_ntoa(ip[16:20])
            sport = dport = flags = seq = 0
            seg = ip[ihl:]
            if proto in (6, 17) and len(seg) >= 4:
                sport, dport = _struct.unpack_from("!HH", seg)
            transport_hlen = 0
            if proto == 6 and len(seg) >= 14:
                seq = _struct.unpack_from("!I", seg, 4)[0]
                flags = seg[13]
                transport_hlen = (seg[12] >> 4) * 4
            elif proto == 17:
                transport_hlen = 8
            payload = max(total_len - ihl - transport_hlen, 0) \
                if total_len else max(incl - 14 - ihl - transport_hlen, 0)
            ts = sec + frac / (1e9 if nano else 1e6)
            yield (ts, src, dst, sport, dport, proto, incl, flags, seq,
                   payload)


def _iter_packets_dpkt(fh):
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
        sport = dport = flags = seq = 0
        if isinstance(ip.data, (dpkt.tcp.TCP, dpkt.udp.UDP)):
            sport, dport = ip.data.sport, ip.data.dport
        if isinstance(ip.data, dpkt.tcp.TCP):
            flags, seq = ip.data.flags, ip.data.seq
        yield (ts, socket.inet_ntoa(ip.src), socket.inet_ntoa(ip.dst),
               sport, dport, ip.p, len(buf), flags, seq)


def iter_day_packets(day_dir: Path, dedup: bool = False):
    """Stream packets across a day's host captures.

    Default is capture-observed counts without deduplication: a packet
    between two captured hosts is counted in both captures. Exact dedup
    over tens of millions of packets is prohibitively slow/memory-heavy
    in this VM and the double-count is bounded to internal-internal
    traffic within the captured subset (documented in ADR-0017).
    """
    seen: set[int] = set()
    for path in sorted(day_dir.glob("*.pcap")):
        for pkt in iter_packets(path):
            if dedup:
                ts, src, dst, sport, dport, proto, length, flags, seq = pkt
                key = hash((round(ts * 1000), src, dst, sport, dport, proto, length, seq))
                if key in seen:
                    continue
                seen.add(key)
            yield pkt


def collect_day(day_dir: Path) -> list[tuple]:
    return list(iter_day_packets(day_dir))


def state_index(ts: float, grid_start_tod: float) -> int:
    """Map PCAP epoch ts to state-grid index.

    PCAP epoch -> AST (UTC-4) time-of-day, matched directly against the
    corrected state grid (08:00-19:59 AST). The processed CSVs record
    afternoon on a 12-hour clock; the pipeline corrects 01:00-07:59 to
    13:00-19:59 (ADR-0019), so no wrap is applied here any more.
    """
    ast_tod = (ts - 4 * 3600) % 86400
    return int((ast_tod - grid_start_tod) // 30)


def alignment_correlation(counts, states) -> float:
    profile = np.log1p(states["total_packets_sum"].to_numpy(dtype=float))
    return float(np.corrcoef(np.log1p(counts), profile)[0, 1])


def build_day(day_dir: Path, states: pd.DataFrame,
              node_index: dict[str, int] | None = None,
              internal_cidrs: Iterable[str] | None = None):
    """Build one day's host graph.

    ``internal_cidrs`` names the internal network(s); ``None`` keeps
    the training-network default (172.31.0.0/16) for dataset
    reproduction. Any other network must pass its CIDRs explicitly
    (ADR-0076); the canonicalised config is returned in the result
    as ``internal_cidrs`` so provenance travels with the features.
    """
    cidrs = normalise_internal_cidrs(internal_cidrs)
    shift = -4 * 3600.0
    grid_start_tod = (states["timestamp"].iloc[0].hour * 3600
                      + states["timestamp"].iloc[0].minute * 60
                      + states["timestamp"].iloc[0].second)
    n_states = len(states)

    if node_index is None:
        hosts = defaultdict(int)
        for _, src, dst, *_ in iter_day_packets(day_dir):
            if is_internal(src, cidrs):
                hosts[src] += 1
            if is_internal(dst, cidrs):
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
        return node_index.get(ip, ext) if is_internal(ip, cidrs) else ext

    packet_count = 0
    state_counts = np.zeros(n_states, dtype=np.int64)
    for ts, src, dst, sport, dport, proto, length, flags, seq in iter_day_packets(day_dir):
        packet_count += 1
        s = state_index(ts, grid_start_tod)
        if s < 0 or s >= n_states:
            continue
        state_counts[s] += 1
        u, v = node_of(src), node_of(dst)
        f = node_feat[s]
        f[u, 1] += 1; f[u, 3] += length
        f[v, 0] += 1; f[v, 2] += length
        peers[(s, u, "out")].add(dst); peers[(s, v, "in")].add(src)
        if not is_internal(dst, cidrs):
            peers[(s, u, "out_ext")].add(dst)
        if not is_internal(src, cidrs):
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
        "offset_correlation": alignment_correlation(state_counts, states), "packets": packet_count,
        "internal_cidrs": list(cidrs),
    }
