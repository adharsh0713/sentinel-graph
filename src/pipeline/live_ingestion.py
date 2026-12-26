"""Live ingestion: streaming 30s state builder with feature parity (ADR-0032).

One builder, three adapters:
- packets (pcap replay / capture bridge): reconstructs bidirectional flows
  for the aggregate 24 and computes host 24 + coverage mask from the same
  packets. Primary path; no degraded mode.
- Zeek conn.log: flow records with endpoints; aggregate exact from record
  fields, host features approximated from flow endpoints (labelled).
- CICFlowMeter CSV: aggregate exact; no endpoints, host stream absent,
  forecasts labelled degraded by the champion contract.

Time is epoch seconds (UTC) everywhere; bins are epoch-aligned 30s.
No local-time / 12-hour arithmetic (ADR-0019 bug class excluded).
A flow belongs to the bin of its start timestamp, matching offline.
States emit when watermark (max_ts - allowed_lateness) passes
bin_end + emit_grace, or on flush(). Late data for emitted bins is
counted and dropped; emitted states never mutate. Memory is bounded:
open-flow table, seen-host/edge sets, and dedup cache are all capped
with eviction counters.
"""
from __future__ import annotations

import heapq
import ipaddress
import math
from collections import Counter, OrderedDict, defaultdict, deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Iterator, Optional

import numpy as np

from src.pipeline.host_packet_features import FEATURES as HOST_FEATURES, RARE_PORTS
from src.pipeline.m2_inference import FEATURES as AGGREGATE_FEATURES

TH_SYN, TH_ACK, TH_RST, TH_FIN = 0x02, 0x10, 0x04, 0x01
BIN_SECONDS = 30
SEQUENCE_LENGTH = 10

# Per-flow derived values aggregated into a state, in STATE_AGGREGATIONS order.
_FLOW_DERIVED = [
    ("total_packets", ("mean", "sum", "max")),
    ("total_bytes", ("mean", "sum", "max")),
    ("avg_packet_size", ("mean", "max")),
    ("fwd_ratio", ("mean", "max")),
    ("bwd_ratio", ("mean", "max")),
    ("byte_rate", ("mean", "max")),
    ("packet_rate", ("mean", "max")),
    ("syn_rate", ("mean", "max")),
    ("ack_rate", ("mean", "max")),
    ("rst_rate", ("mean", "max")),
    ("flow_duration", ("mean", "max")),
]


@dataclass
class FlowRecord:
    """Normalised flow record (Zeek / CICFlowMeter / API)."""
    start_ts: float                 # epoch seconds
    duration_us: float = 0.0
    fwd_packets: float = 0.0
    bwd_packets: float = 0.0
    fwd_bytes: float = 0.0          # payload bytes (CICFlowMeter TotLen)
    bwd_bytes: float = 0.0
    byte_rate: Optional[float] = None    # bytes/s; derived if None
    packet_rate: Optional[float] = None  # packets/s; derived if None
    syn_count: float = 0.0
    ack_count: float = 0.0
    rst_count: float = 0.0
    src: Optional[str] = None
    dst: Optional[str] = None
    sport: int = 0
    dport: int = 0
    proto: int = 0

    def derived(self) -> dict[str, float]:
        total_packets = self.fwd_packets + self.bwd_packets
        total_bytes = self.fwd_bytes + self.bwd_bytes
        dur_s = self.duration_us / 1e6
        def ratio(n: float) -> float:
            return n / total_packets if total_packets else 0.0
        byte_rate = self.byte_rate
        if byte_rate is None:
            byte_rate = total_bytes / dur_s if dur_s > 0 else 0.0
        packet_rate = self.packet_rate
        if packet_rate is None:
            packet_rate = total_packets / dur_s if dur_s > 0 else 0.0
        return {
            "total_packets": total_packets,
            "total_bytes": total_bytes,
            "avg_packet_size": ratio(total_bytes),
            "fwd_ratio": ratio(self.fwd_packets),
            "bwd_ratio": ratio(self.bwd_packets),
            "byte_rate": byte_rate,
            "packet_rate": packet_rate,
            "syn_rate": ratio(self.syn_count),
            "ack_rate": ratio(self.ack_count),
            "rst_rate": ratio(self.rst_count),
            "flow_duration": self.duration_us,
        }


@dataclass
class _OpenFlow:
    start_ts: float
    last_ts: float
    fwd_src: str
    proto: int
    sport: int
    dport: int
    src: str
    dst: str
    fwd_packets: int = 0
    bwd_packets: int = 0
    fwd_bytes: int = 0
    bwd_bytes: int = 0
    syn: int = 0
    ack: int = 0
    rst: int = 0
    fin_fwd: bool = False
    fin_bwd: bool = False

    def to_record(self) -> FlowRecord:
        return FlowRecord(
            start_ts=self.start_ts,
            duration_us=max(self.last_ts - self.start_ts, 0.0) * 1e6,
            fwd_packets=self.fwd_packets, bwd_packets=self.bwd_packets,
            fwd_bytes=self.fwd_bytes, bwd_bytes=self.bwd_bytes,
            syn_count=self.syn, ack_count=self.ack, rst_count=self.rst,
            src=self.src, dst=self.dst, sport=self.sport,
            dport=self.dport, proto=self.proto)


class _BoundedSet:
    """Insertion-ordered set with FIFO eviction; novelty may over-count
    after eviction (counted in `evictions`)."""
    def __init__(self, cap: int):
        self.cap = max(cap, 1)
        self._items: OrderedDict = OrderedDict()
        self.evictions = 0

    def add(self, item) -> bool:
        """Return True if newly seen."""
        if item in self._items:
            return False
        self._items[item] = None
        while len(self._items) > self.cap:
            self._items.popitem(last=False)
            self.evictions += 1
        return True

    def __contains__(self, item) -> bool:
        return item in self._items

    def __len__(self) -> int:
        return len(self._items)


@dataclass
class _HostBin:
    """Per-bin host/packet accumulator (packet-accurate path)."""
    packets: int = 0
    small: int = 0
    rare: int = 0
    syn_noack: int = 0
    sub_bins: np.ndarray = field(default_factory=lambda: np.zeros(30, np.int64))
    port_counts: Counter = field(default_factory=Counter)
    src_set: set = field(default_factory=set)
    dst_set: set = field(default_factory=set)
    rare_hosts: set = field(default_factory=set)
    edges: set = field(default_factory=set)
    # internal host -> [out_pkts, in_pkts, syn_out, rst_out]
    hosts: dict = field(default_factory=lambda: defaultdict(lambda: [0, 0, 0, 0]))
    out_peers: dict = field(default_factory=lambda: defaultdict(set))
    in_peers: dict = field(default_factory=lambda: defaultdict(set))
    out_ext: dict = field(default_factory=lambda: defaultdict(set))
    in_ext: dict = field(default_factory=lambda: defaultdict(set))


@dataclass
class _Bin:
    flow_values: list = field(default_factory=list)  # list[dict derived]
    host: Optional[_HostBin] = None
    host_from_flows: bool = False


@dataclass
class EmittedState:
    bin_start: float                # epoch seconds
    aggregate: np.ndarray           # (24,) float32
    host: Optional[np.ndarray]      # (24,) float32 or None if absent
    mask: float                     # 1 host observed, 0 absent
    flow_count: int
    packet_count: int
    # Stage 5 additions (defaults preserve the offline schema):
    # provisional states are partial-bin snapshots, never final;
    # aggregate_observed=False means missing (not zero traffic);
    # revision increments on provisional re-emission / correction.
    provisional: bool = False
    completeness: float = 1.0       # fraction of bin elapsed/observed
    revision: int = 0
    aggregate_observed: bool = True
    missing_reason: str = ""


@dataclass
class LateEvent:
    """Data arriving for an already-emitted bin.

    Issued states/predictions are never rewritten; the event is
    recorded and, when the bin accumulator is retained, a corrected
    state can be derived for a new prediction revision.
    """
    bin_start: float
    kind: str                       # "packet" | "flow"
    correction_available: bool
    correction_quality: str         # flow_record | approximate_packet
    detail: str = ""


def validate_cidrs(cidrs: Iterable[str], name: str = "internal_cidrs"
                   ) -> list:
    """Fail-safe CIDR config: empty/malformed raises, never degrades
    to classifying every host as external (audit Section 6)."""
    cidrs = tuple(cidrs) if cidrs is not None else ()
    if not cidrs:
        raise ValueError(
            f"{name} must name at least one CIDR explicitly; refusing "
            "to classify every host as external")
    networks = []
    for cidr in cidrs:
        try:
            networks.append(ipaddress.ip_network(cidr, strict=False))
        except (ValueError, TypeError) as exc:
            raise ValueError(f"invalid {name} entry {cidr!r}: {exc}") \
                from exc
    return networks


class LiveStateBuilder:
    def __init__(
        self,
        internal_cidrs: Iterable[str] = ("172.31.0.0/16",),
        allowed_lateness_s: float = 5.0,
        emit_grace_s: float = 180.0,
        flow_idle_timeout_s: float = 120.0,
        flow_active_timeout_s: float = 120.0,
        max_open_flows: int = 200_000,
        max_seen: int = 2_000_000,
        dedup_packets: bool = False,
        dedup_cache: int = 500_000,
        host_stream_expected: bool = False,
        aggregate_from_packets: bool = True,
        host_scope_cidrs: Iterable[str] | None = None,
        retain_emitted_bins: int = 0,
    ):
        # Default preserves offline/training-network reproduction;
        # the live path must pass CIDRs explicitly (live_pipeline
        # and the API enforce that). Empty/malformed always raises.
        self.networks = validate_cidrs(internal_cidrs)
        self.internal_cidrs = tuple(str(n) for n in self.networks)
        self.retain_emitted_bins = max(int(retain_emitted_bins), 0)
        self.allowed_lateness_s = allowed_lateness_s
        self.emit_grace_s = emit_grace_s
        self.flow_idle_timeout_s = flow_idle_timeout_s
        self.flow_active_timeout_s = flow_active_timeout_s
        self.max_open_flows = max_open_flows
        self.dedup_packets = dedup_packets
        self.aggregate_from_packets = aggregate_from_packets
        # Optional host-stream scope: restrict host features to packets
        # involving these hosts, matching the subset-capture training
        # distribution while aggregate uses full capture (ADR-0032).
        self.host_scope = (validate_cidrs(host_scope_cidrs,
                                          "host_scope_cidrs")
                           if host_scope_cidrs is not None else None)
        self._dedup = _BoundedSet(dedup_cache)
        self._bins: dict[int, _Bin] = {}
        self._flows: OrderedDict = OrderedDict()   # key -> _OpenFlow
        self._seen_src = _BoundedSet(max_seen)
        self._seen_edges = _BoundedSet(max_seen)
        self._emitted: deque[EmittedState] = deque()
        self._window: deque[EmittedState] = deque(maxlen=SEQUENCE_LENGTH)
        self._first_bin: Optional[int] = None
        self._next_emit: Optional[int] = None
        self._max_ts = -math.inf
        self.host_stream_seen = host_stream_expected
        self._last_expiry_check = -math.inf
        self.counters = Counter()
        # Stage 5: retained emitted-bin accumulators for late-event
        # corrections (bounded), late-event log, provisional revisions.
        self._retained: OrderedDict = OrderedDict()
        self._late_events: deque[LateEvent] = deque(maxlen=1000)
        self._provisional_revisions: dict[int, int] = {}
        self._correction_revisions: dict[int, int] = {}

    # -- helpers ---------------------------------------------------------
    def _in_scope(self, ip: str) -> bool:
        try:
            addr = ipaddress.ip_address(ip)
        except ValueError:
            return False
        return any(addr in net for net in self.host_scope or [])

    def _is_internal(self, ip: str) -> bool:
        try:
            addr = ipaddress.ip_address(ip)
        except ValueError:
            return False
        return any(addr in net for net in self.networks)

    @staticmethod
    def _bin_index(ts: float) -> int:
        return int(math.floor(ts / BIN_SECONDS))

    def _bin(self, idx: int) -> _Bin:
        b = self._bins.get(idx)
        if b is None:
            b = self._bins[idx] = _Bin()
            if self._first_bin is None:
                self._first_bin = idx
                self._next_emit = idx
            elif self.counters["states_emitted"] == 0 and idx < self._next_emit:
                self._first_bin = idx
                self._next_emit = idx
        return b

    def _touch(self, ts: float) -> None:
        if ts > self._max_ts:
            self._max_ts = ts

    @property
    def watermark(self) -> float:
        return self._max_ts - self.allowed_lateness_s

    def advance_clock(self, ts: float) -> None:
        """Advance event time without traffic (sensor heartbeat).

        Lets covered-but-empty bins emit as observed zero traffic
        instead of being indistinguishable from a dead sensor: the
        heartbeat proves liveness, the bins prove emptiness. Bins
        only start emitting once a first bin exists (first packet /
        flow / explicit start), so a heartbeat alone fabricates no
        history.
        """
        self._touch(ts)
        self._close_expired_flows()
        self._emit_ready()

    def start_at(self, ts: float) -> None:
        """Anchor the first bin at ``ts`` (live session start)."""
        idx = self._bin_index(ts)
        if self._first_bin is None:
            self._first_bin = idx
            self._next_emit = idx
            self._bin(idx)
        self._touch(ts)

    # -- packet path -----------------------------------------------------
    def _add_packet_to_host(self, b: _Bin, ts, src, dst, dport,
                            frame_len, flags) -> None:
            if b.host is None:
                b.host = _HostBin()
            h = b.host
            h.packets += 1
            h.sub_bins[int(ts % BIN_SECONDS)] += 1
            if frame_len < 128:
                h.small += 1
            if dport in RARE_PORTS:
                h.rare += 1
                h.rare_hosts.add(src)
            if flags & TH_SYN and not flags & TH_ACK:
                h.syn_noack += 1
            if dport:
                h.port_counts[dport] += 1
            h.src_set.add(src)
            h.dst_set.add(dst)
            src_in, dst_in = self._is_internal(src), self._is_internal(dst)
            h.edges.add((src if src_in else "EXTERNAL",
                         dst if dst_in else "EXTERNAL"))
            if src_in:
                rec = h.hosts[src]
                rec[0] += 1
                if flags & TH_SYN:
                    rec[2] += 1
                if flags & TH_RST:
                    rec[3] += 1
                h.out_peers[src].add(dst)
                if not dst_in:
                    h.out_ext[src].add(dst)
            if dst_in:
                h.hosts[dst][1] += 1
                h.in_peers[dst].add(src)
                if not src_in:
                    h.in_ext[dst].add(src)

    def ingest_packet(self, ts: float, src: str, dst: str, sport: int,
                      dport: int, proto: int, frame_len: int, flags: int,
                      seq: int = 0, payload_len: Optional[int] = None) -> None:
        self._touch(ts)
        self.host_stream_seen = True
        idx = self._bin_index(ts)
        if (self._next_emit is not None and idx < self._next_emit
                and self.counters["states_emitted"] > 0):
            self.counters["dropped_late_packets"] += 1
            retained = self._retained.get(idx)
            if retained is not None:
                # Correction path: update the retained accumulator;
                # the issued state is never rewritten. Aggregate
                # correction is approximate (single-packet flow
                # record) and labelled as such.
                b = retained["bin"]
                if self.host_scope is None or self._in_scope(src) \
                        or self._in_scope(dst):
                    self._add_packet_to_host(b, ts, src, dst, dport,
                                             frame_len, flags)
                payload = payload_len if payload_len is not None else \
                    max(frame_len - (54 if proto == 6 else 42), 0)
                b.flow_values.append(FlowRecord(
                    start_ts=ts, fwd_packets=1, fwd_bytes=payload,
                    syn_count=1.0 if flags & TH_SYN else 0.0,
                    ack_count=1.0 if flags & TH_ACK else 0.0,
                    rst_count=1.0 if flags & TH_RST else 0.0,
                    src=src, dst=dst, sport=sport, dport=dport,
                    proto=proto).derived())
                retained["corrected"] = True
            self._late_events.append(LateEvent(
                bin_start=float(idx * BIN_SECONDS), kind="packet",
                correction_available=retained is not None,
                correction_quality="approximate_packet",
                detail="late packet for emitted bin; issued state "
                       "unchanged"))
            self.counters["late_packets_recorded"] += 1
            return
        b = self._bin(idx)
        if self.host_scope is not None and not (
                self._in_scope(src) or self._in_scope(dst)):
            self.counters["packets_outside_host_scope"] += 1
            self._ingest_packet_flow(ts, src, dst, sport, dport, proto,
                                     flags, seq, payload_len, frame_len)
            self._close_expired_flows()
            self._emit_ready()
            return
        self._add_packet_to_host(b, ts, src, dst, dport, frame_len, flags)
        self.counters["packets"] += 1
        if not self.aggregate_from_packets:
            self._emit_ready()
            return
        self._ingest_packet_flow(ts, src, dst, sport, dport, proto,
                                 flags, seq, payload_len, frame_len)
        self._close_expired_flows()
        self._emit_ready()

    def _ingest_packet_flow(self, ts, src, dst, sport, dport, proto,
                            flags, seq, payload_len, frame_len) -> None:
        if self.dedup_packets:
            key = (round(ts * 1000), src, dst, sport, dport, proto,
                   frame_len, seq)
            if not self._dedup.add(key):
                self.counters["duplicate_packets_skipped"] += 1
                return
        # Payload bytes match CICFlowMeter TotLen; estimate when unknown.
        if payload_len is None:
            payload_len = max(frame_len - 54, 0) if proto == 6 else \
                max(frame_len - 42, 0)
        a, b = (src, sport), (dst, dport)
        key = (proto, a, b) if a <= b else (proto, b, a)
        flow = self._flows.get(key)
        if flow is not None and (
                ts - flow.last_ts > self.flow_idle_timeout_s
                or ts - flow.start_ts > self.flow_active_timeout_s):
            self._close_flow(key)
            flow = None
        if flow is None:
            flow = _OpenFlow(start_ts=ts, last_ts=ts, fwd_src=src,
                             proto=proto, sport=sport, dport=dport,
                             src=src, dst=dst)
            self._flows[key] = flow
            while len(self._flows) > self.max_open_flows:
                oldest = next(iter(self._flows))
                self._close_flow(oldest)
                self.counters["flows_force_closed"] += 1
        else:
            self._flows.move_to_end(key)
        flow.last_ts = max(flow.last_ts, ts)
        if src == flow.fwd_src and sport == flow.sport:
            flow.fwd_packets += 1
            flow.fwd_bytes += payload_len
            if flags & TH_FIN:
                flow.fin_fwd = True
        else:
            flow.bwd_packets += 1
            flow.bwd_bytes += payload_len
            if flags & TH_FIN:
                flow.fin_bwd = True
        # CICFlowMeter flag counts are presence indicators (<=1/flow).
        if flags & TH_SYN:
            flow.syn = 1
        if flags & TH_ACK:
            flow.ack = 1
        if flags & TH_RST:
            flow.rst = 1
        if flags & TH_RST or (flow.fin_fwd and flow.fin_bwd):
            self._close_flow(key)

    def _close_flow(self, key) -> None:
        flow = self._flows.pop(key, None)
        if flow is None:
            return
        self.counters["flows_closed"] += 1
        self._add_flow_record(flow.to_record(), from_packets=True)

    def _close_expired_flows(self) -> None:
        wm = self.watermark
        if wm - self._last_expiry_check < 10.0:
            return
        self._last_expiry_check = wm
        expired = [k for k, f in self._flows.items()
                   if wm - f.last_ts > self.flow_idle_timeout_s
                   or wm - f.start_ts > self.flow_active_timeout_s]
        for k in expired:
            self._close_flow(k)

    # -- flow-record path --------------------------------------------------
    def ingest_flow(self, rec: FlowRecord) -> None:
        self._touch(rec.start_ts + rec.duration_us / 1e6)
        self._add_flow_record(rec, from_packets=False)
        self._emit_ready()

    def _add_flow_record(self, rec: FlowRecord, from_packets: bool) -> None:
        idx = self._bin_index(rec.start_ts)
        if (self._next_emit is not None and idx < self._next_emit
                and self.counters["states_emitted"] > 0):
            self.counters["dropped_late_flows"] += 1
            retained = self._retained.get(idx)
            if retained is not None and not from_packets:
                b = retained["bin"]
                b.flow_values.append(rec.derived())
                if rec.src and rec.dst:
                    self.host_stream_seen = True
                    if b.host is None:
                        b.host = _HostBin()
                        b.host_from_flows = True
                    self._host_from_flow(b.host, rec)
                retained["corrected"] = True
            if not from_packets:
                # External late flow record. Internal packet-flow
                # closes landing after emission are counted above
                # (dropped_late_flows) but are not external events.
                self._late_events.append(LateEvent(
                    bin_start=float(idx * BIN_SECONDS), kind="flow",
                    correction_available=retained is not None,
                    correction_quality="flow_record",
                    detail="late flow for emitted bin; issued state "
                           "unchanged"))
                self.counters["late_flows_recorded"] += 1
            return
        b = self._bin(idx)
        b.flow_values.append(rec.derived())
        self.counters["flows"] += 1
        if not from_packets and rec.src and rec.dst:
            # Zeek-style: approximate host stream from flow endpoints.
            self.host_stream_seen = True
            if b.host is None:
                b.host = _HostBin()
                b.host_from_flows = True
            self._host_from_flow(b.host, rec)

    def _host_from_flow(self, h: _HostBin, rec: FlowRecord) -> None:
        pkts = int(rec.fwd_packets + rec.bwd_packets)
        h.packets += pkts
        h.sub_bins[int(rec.start_ts % BIN_SECONDS)] += pkts
        if rec.dport in RARE_PORTS:
            h.rare += int(rec.fwd_packets)
            h.rare_hosts.add(rec.src)
        h.syn_noack += int(rec.syn_count)
        if rec.dport:
            h.port_counts[rec.dport] += int(rec.fwd_packets)
        h.src_set.add(rec.src)
        h.dst_set.add(rec.dst)
        src_in, dst_in = self._is_internal(rec.src), self._is_internal(rec.dst)
        h.edges.add((rec.src if src_in else "EXTERNAL",
                     rec.dst if dst_in else "EXTERNAL"))
        if src_in:
            r = h.hosts[rec.src]
            r[0] += int(rec.fwd_packets); r[1] += int(rec.bwd_packets)
            r[2] += int(rec.syn_count); r[3] += int(rec.rst_count)
            h.out_peers[rec.src].add(rec.dst)
            if not dst_in:
                h.out_ext[rec.src].add(rec.dst)
        if dst_in:
            r = h.hosts[rec.dst]
            r[0] += int(rec.bwd_packets); r[1] += int(rec.fwd_packets)
            h.in_peers[rec.dst].add(rec.src)
            if not src_in:
                h.in_ext[rec.dst].add(rec.src)

    # -- emission ----------------------------------------------------------
    def _emit_ready(self) -> None:
        if self._next_emit is None:
            return
        while True:
            bin_end = (self._next_emit + 1) * BIN_SECONDS
            if self.watermark >= bin_end + self.emit_grace_s:
                self._emit_bin(self._next_emit)
                self._next_emit += 1
            else:
                break

    def flush(self) -> None:
        """Close all flows and emit every bin up to last activity."""
        for key in list(self._flows):
            self._close_flow(key)
        if self._next_emit is None:
            return
        last = max(self._bins) if self._bins else self._next_emit - 1
        while self._next_emit <= last:
            self._emit_bin(self._next_emit)
            self._next_emit += 1

    def _emit_bin(self, idx: int) -> None:
        b = self._bins.pop(idx, _Bin())
        aggregate = self._aggregate_features(b)
        host, mask, new_src, new_edges = self._host_features_counts(
            b, aggregate)
        state = EmittedState(
            bin_start=float(idx * BIN_SECONDS), aggregate=aggregate,
            host=host, mask=mask, flow_count=len(b.flow_values),
            packet_count=b.host.packets if b.host else 0)
        self._emitted.append(state)
        self._window.append(state)
        self.counters["states_emitted"] += 1
        if self.retain_emitted_bins > 0:
            self._retained[idx] = {"bin": b, "new_src": new_src,
                                   "new_edges": new_edges,
                                   "corrected": False}
            while len(self._retained) > self.retain_emitted_bins:
                self._retained.popitem(last=False)

    @staticmethod
    def _aggregate_features(b: _Bin) -> np.ndarray:
        out = np.zeros(len(AGGREGATE_FEATURES), np.float64)
        if not b.flow_values:
            return out
        pos = 0
        for name, ops in _FLOW_DERIVED:
            vals = np.array([fv[name] for fv in b.flow_values], float)
            vals = vals[np.isfinite(vals)]
            for op in ops:
                if len(vals):
                    out[pos] = {"mean": vals.mean, "sum": vals.sum,
                                "max": vals.max}[op]()
                pos += 1
        return out.astype(np.float32)

    def _host_features(self, b: _Bin, aggregate: np.ndarray,
                       commit_seen: bool = True,
                       seen_override: tuple[int, int] | None = None):
        host, mask, _, _ = self._host_features_counts(
            b, aggregate, commit_seen=commit_seen,
            seen_override=seen_override)
        return host, mask

    def _host_features_counts(self, b: _Bin, aggregate: np.ndarray,
                              commit_seen: bool = True,
                              seen_override=None):
        """(host, mask, new_src, new_edges).

        ``commit_seen=False`` (provisional snapshots) counts novelty
        without consuming it, so repeated provisional emission is
        idempotent and the final emission still counts each new
        host/edge exactly once. ``seen_override`` pins the novelty
        counts (late-event corrections, where the original counts
        were already committed at first emission).
        """
        if b.host is None:
            if self.host_stream_seen:
                # Covered-but-empty bin: zero host state, mask 1,
                # matching offline covered-day semantics.
                return (np.zeros(len(HOST_FEATURES), np.float32),
                        1.0, 0, 0)
            return None, 0.0, 0, 0
        h = b.host
        hosts = h.hosts
        active_src = sum(1 for r in hosts.values() if r[0] > 0)
        active_dst = sum(1 for r in hosts.values() if r[1] > 0)
        fan_out = max((len(h.out_peers.get(ip, ())) for ip in hosts), default=0)
        fan_in = max((len(h.in_peers.get(ip, ())) for ip in hosts), default=0)
        ext_peers = max((max(len(h.in_ext.get(ip, ())),
                             len(h.out_ext.get(ip, ()))) for ip in hosts),
                        default=0)
        totals = {ip: r[0] + r[1] for ip, r in hosts.items()}
        max_share = (max(totals.values()) / max(sum(totals.values()), 1)
                     if totals else 0.0)
        syn_ratio = max((r[2] / (r[0] + 20) for r in hosts.values()), default=0.0)
        rst_ratio = max((r[3] / (r[0] + 20) for r in hosts.values()), default=0.0)
        if seen_override is not None:
            new_src, new_edges = seen_override
        elif commit_seen:
            new_src = sum(1 for s in h.src_set if self._seen_src.add(s))
            new_edges = sum(1 for e in h.edges
                            if self._seen_edges.add(e))
        else:
            new_src = sum(1 for s in h.src_set
                          if s not in self._seen_src)
            new_edges = sum(1 for e in h.edges
                            if e not in self._seen_edges)
        counts = np.array(list(h.port_counts.values()), float)
        entropy = 0.0
        if counts.sum() > 0:
            p = counts / counts.sum()
            entropy = float(-(p * np.log(p)).sum())
        mean_bin = h.sub_bins.mean()
        burst = float(h.sub_bins.std() / mean_bin) if mean_bin > 0 else 0.0
        total_packets_sum = float(aggregate[AGGREGATE_FEATURES.index(
            "total_packets_sum")])
        safe = max(h.packets, 1)
        cols = {
            "log_active_src_hosts": np.log1p(active_src),
            "log_active_dst_hosts": np.log1p(active_dst),
            "log_distinct_src_all": np.log1p(len(h.src_set)),
            "log_distinct_dst_all": np.log1p(len(h.dst_set)),
            "log_new_src_hosts": np.log1p(new_src),
            "new_src_rate": new_src / max(len(h.src_set), 1),
            "log_edge_count": np.log1p(len(h.edges)),
            "log_new_edges": np.log1p(new_edges),
            "new_edge_rate": new_edges / max(len(h.edges), 1),
            "log_fan_out_max": np.log1p(fan_out),
            "log_fan_in_max": np.log1p(fan_in),
            "max_host_packet_share": max_share,
            "syn_ratio_host_max": min(max(syn_ratio, 0.0), 1.0),
            "rst_ratio_host_max": min(max(rst_ratio, 0.0), 1.0),
            "log_external_peers_max": np.log1p(ext_peers),
            "dst_port_entropy": entropy,
            "log_distinct_dst_ports": np.log1p(len(h.port_counts)),
            "rare_port_packet_frac": h.rare / safe,
            "log_rare_port_hosts": np.log1p(len(h.rare_hosts)),
            "small_packet_frac": h.small / safe,
            "burstiness_cv": burst,
            "syn_noack_frac": h.syn_noack / safe,
            "log_coverage_packets": np.log1p(h.packets),
            "coverage_ratio": min(max(
                h.packets / max(total_packets_sum, 1.0), 0.0), 2.0),
        }
        return (np.array([cols[n] for n in HOST_FEATURES], np.float32),
                1.0, new_src, new_edges)

    # -- provisional / corrected states (Stage 5) ---------------------------
    def _partial_aggregate(self, idx: int, b: _Bin) -> np.ndarray:
        """Aggregate incl. still-open flows starting in this bin.

        Partial-flow aggregation: an open flow contributes its
        so-far derived values to the provisional state without being
        closed; the final state recomputes from closed flows only,
        so nothing is double-counted.
        """
        partial = _Bin(flow_values=list(b.flow_values))
        for flow in self._flows.values():
            if self._bin_index(flow.start_ts) == idx:
                partial.flow_values.append(flow.to_record().derived())
        return self._aggregate_features(partial)

    def provisional_state(self, now: float | None = None,
                          idx: int | None = None
                          ) -> Optional[EmittedState]:
        """Incremental snapshot of an unemitted bin (default: latest
        bin with activity, or the bin containing ``now``).

        Provisional states are labelled, carry completeness =
        elapsed fraction of the bin, and a per-bin revision counter.
        They never consume novelty and never mutate the bin.
        """
        if idx is None:
            if now is not None:
                idx = self._bin_index(now)
            elif self._bins:
                idx = max(self._bins)
            else:
                return None
        if self._next_emit is not None and idx < self._next_emit \
                and self.counters["states_emitted"] > 0:
            return None     # already final; use corrected_state()
        b = self._bins.get(idx, _Bin())
        aggregate = self._partial_aggregate(idx, b)
        host, mask = self._host_features(b, aggregate,
                                         commit_seen=False)
        bin_start = float(idx * BIN_SECONDS)
        completeness = 1.0
        if now is not None:
            completeness = min(max((now - bin_start) / BIN_SECONDS,
                                   0.0), 1.0)
        revision = self._provisional_revisions.get(idx, 0) + 1
        self._provisional_revisions[idx] = revision
        open_flows = sum(1 for f in self._flows.values()
                         if self._bin_index(f.start_ts) == idx)
        return EmittedState(
            bin_start=bin_start, aggregate=aggregate, host=host,
            mask=mask,
            flow_count=len(b.flow_values) + open_flows,
            packet_count=b.host.packets if b.host else 0,
            provisional=True, completeness=float(completeness),
            revision=revision)

    def corrected_state(self, bin_start: float
                        ) -> Optional[EmittedState]:
        """Recomputed state for an emitted bin after late data.

        Returns None when the bin accumulator was not retained
        (correction unavailable, explicitly). The originally issued
        state object is never mutated; this is a new revision.
        """
        idx = self._bin_index(bin_start)
        retained = self._retained.get(idx)
        if retained is None:
            return None
        b = retained["bin"]
        aggregate = self._aggregate_features(b)
        extra_src = extra_edges = 0
        if b.host is not None:
            extra_src = sum(1 for s in b.host.src_set
                            if s not in self._seen_src)
            extra_edges = sum(1 for e in b.host.edges
                              if e not in self._seen_edges)
            for s in b.host.src_set:
                self._seen_src.add(s)
            for e in b.host.edges:
                self._seen_edges.add(e)
        host, mask = self._host_features(
            b, aggregate, commit_seen=False,
            seen_override=(retained["new_src"] + extra_src,
                           retained["new_edges"] + extra_edges))
        retained["new_src"] += extra_src
        retained["new_edges"] += extra_edges
        revision = self._correction_revisions.get(idx, 0) + 1
        self._correction_revisions[idx] = revision
        return EmittedState(
            bin_start=float(idx * BIN_SECONDS), aggregate=aggregate,
            host=host, mask=mask, flow_count=len(b.flow_values),
            packet_count=b.host.packets if b.host else 0,
            provisional=False, completeness=1.0, revision=revision)

    def pop_late_events(self) -> list[LateEvent]:
        out = list(self._late_events)
        self._late_events.clear()
        return out

    # -- outputs -------------------------------------------------------------
    def pop_states(self) -> list[EmittedState]:
        out = list(self._emitted)
        self._emitted.clear()
        return out

    def window(self):
        """(aggregate 10x24, host 10x24|None, masks) or None if <10 states."""
        if len(self._window) < SEQUENCE_LENGTH:
            return None
        states = list(self._window)
        agg = np.stack([s.aggregate for s in states])
        if all(s.host is not None for s in states):
            host = np.stack([s.host for s in states])
        else:
            host = None
        return agg, host, [s.mask for s in states]

    def window_states(self) -> list[EmittedState]:
        """Last <=10 final states with per-state masks preserved
        (mixed-mask windows are not collapsed to all-or-nothing)."""
        return list(self._window)

    def status(self) -> dict:
        return {
            "counters": dict(self.counters),
            "open_flows": len(self._flows),
            "pending_bins": len(self._bins),
            "window_states": len(self._window),
            "host_stream_seen": self.host_stream_seen,
            "watermark_epoch": (self.watermark
                                if self._max_ts > -math.inf else None),
            "emit_lag_s": self.allowed_lateness_s + self.emit_grace_s,
            "seen_src_evictions": self._seen_src.evictions,
            "seen_edge_evictions": self._seen_edges.evictions,
            "dedup_evictions": self._dedup.evictions,
            "internal_cidrs": list(self.internal_cidrs),
            "retained_emitted_bins": len(self._retained),
            "late_events_pending": len(self._late_events),
        }


# ---------------------------------------------------------------------------
# Adapters
# ---------------------------------------------------------------------------

def cic_csv_records(path: Path, chunksize: int = 200_000) -> Iterator[FlowRecord]:
    """CICFlowMeter processed CSV -> FlowRecords (AST, 12h-corrected)."""
    import pandas as pd
    from src.pipeline.data_pipeline import correct_cic_12h_timestamps
    cols = ["Timestamp", "Flow Duration", "Tot Fwd Pkts", "Tot Bwd Pkts",
            "TotLen Fwd Pkts", "TotLen Bwd Pkts", "Flow Byts/s",
            "Flow Pkts/s", "SYN Flag Cnt", "ACK Flag Cnt", "RST Flag Cnt",
            "Dst Port", "Protocol", "Label"]
    for chunk in pd.read_csv(path, usecols=lambda c: c.strip() in cols,
                             chunksize=chunksize, low_memory=False):
        chunk.columns = [c.strip() for c in chunk.columns]
        chunk = chunk[chunk["Label"].astype(str).str.strip()
                      .str.casefold() != "label"]
        ts = pd.to_datetime(chunk["Timestamp"].astype(str).str.strip(),
                            errors="coerce", dayfirst=True)
        ts = correct_cic_12h_timestamps(ts)
        # Naive AST (UTC-4) -> epoch: add 4h, read as UTC.
        epoch = (ts + pd.Timedelta(hours=4)).astype("int64") / 1e9
        def num(name):
            return pd.to_numeric(chunk[name], errors="coerce") \
                .replace([np.inf, -np.inf], np.nan).to_numpy(float)
        arrays = {n: num(n) for n in cols if n not in ("Timestamp", "Label")}
        epochs = epoch.to_numpy(float)
        for i in range(len(chunk)):
            if not np.isfinite(epochs[i]):
                continue
            def v(name, default=0.0):
                x = arrays[name][i]
                return default if not np.isfinite(x) else float(x)
            yield FlowRecord(
                start_ts=float(epochs[i]),
                duration_us=v("Flow Duration"),
                fwd_packets=v("Tot Fwd Pkts"), bwd_packets=v("Tot Bwd Pkts"),
                fwd_bytes=v("TotLen Fwd Pkts"), bwd_bytes=v("TotLen Bwd Pkts"),
                byte_rate=float(arrays["Flow Byts/s"][i]),
                packet_rate=float(arrays["Flow Pkts/s"][i]),
                syn_count=v("SYN Flag Cnt"), ack_count=v("ACK Flag Cnt"),
                rst_count=v("RST Flag Cnt"),
                dport=int(v("Dst Port")), proto=int(v("Protocol")))


def zeek_conn_records(path: Path) -> Iterator[FlowRecord]:
    """Zeek conn.log (TSV with #fields header) -> FlowRecords.

    Flag counts approximated from history letters (S/s SYN, A/a ACK,
    R/r RST, presence = 1); orig/resp bytes are payload bytes.
    """
    fields: list[str] = []
    with open(path, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            line = line.rstrip("\n")
            if line.startswith("#fields"):
                fields = line.split("\t")[1:]
                continue
            if line.startswith("#") or not line.strip():
                continue
            if not fields:
                raise ValueError("conn.log missing #fields header")
            row = dict(zip(fields, line.split("\t")))
            def f(name, default=0.0):
                try:
                    x = float(row.get(name, "-"))
                    return x if math.isfinite(x) else default
                except ValueError:
                    return default
            history = row.get("history", "")
            yield FlowRecord(
                start_ts=f("ts"),
                duration_us=f("duration") * 1e6,
                fwd_packets=f("orig_pkts"), bwd_packets=f("resp_pkts"),
                fwd_bytes=f("orig_bytes"), bwd_bytes=f("resp_bytes"),
                syn_count=float(any(c in history for c in "Ss")),
                ack_count=float(any(c in history for c in "Aa")),
                rst_count=float(any(c in history for c in "Rr")),
                src=row.get("id.orig_h") or None,
                dst=row.get("id.resp_h") or None,
                sport=int(f("id.orig_p")), dport=int(f("id.resp_p")),
                proto={"tcp": 6, "udp": 17, "icmp": 1}.get(
                    row.get("proto", "").lower(), 0))


def iter_pcap_packets(path: Path):
    """Yield packet tuples incl. payload length for one pcap file."""
    from src.pipeline.host_graph import iter_packets_detailed
    yield from iter_packets_detailed(path)


def merge_sorted_packets(paths: Iterable[Path]):
    """Heap-merge per-file packet iterators by timestamp (each pcap is
    internally time-ordered), so multi-capture replay is a single
    time-ordered stream like a real interface."""
    iters = [iter_pcap_packets(p) for p in paths]
    heap = []
    for i, it in enumerate(iters):
        pkt = next(it, None)
        if pkt is not None:
            heap.append((pkt[0], i, pkt))
    heapq.heapify(heap)
    while heap:
        _, i, pkt = heapq.heappop(heap)
        yield pkt
        nxt = next(iters[i], None)
        if nxt is not None:
            heapq.heappush(heap, (nxt[0], i, nxt))
