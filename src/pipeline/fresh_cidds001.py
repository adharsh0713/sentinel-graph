"""Fresh-confirmation feature builder for CIDDS-001 (ADR-0083).

Revision fresh-cidds001-v1, frozen before first data load. Builds 30 s
states (aggregate24 + host24 + mask) from unidirectional NetFlow CSVs
with the documented adaptations: fwd/bwd ratio from direction of
record, syn/ack/rst rate from OR-flag presence, host features from
flow records (packet quantities flow/packet-weighted), coverage_ratio
degenerate 1.0, mask 1. Champion untouched; no CSE data is read here.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

from src.pipeline.host_packet_features import FEATURES as HOST_FEATURES
from src.pipeline.host_packet_features import RARE_PORTS
from src.pipeline.probabilistic_gru import AGGREGATE_FEATURES

BUILDER_REVISION = "fresh-cidds001-v1"
INTERNAL_PREFIXES = ("192.168.100.", "192.168.200.", "192.168.210.",
                     "192.168.220.")
FAMILIES = ("portscan", "pingscan", "dos", "bruteforce")
BINS_PER_DAY = 2880

_COLUMN_ALIASES = {
    "datefirstseen": "timestamp", "duration": "duration",
    "proto": "proto", "srcipaddr": "src", "srcip": "src",
    "srcpt": "sport", "srcport": "sport",
    "dstipaddr": "dst", "destipaddr": "dst", "dstip": "dst",
    "destip": "dst", "dstpt": "dport", "destpt": "dport",
    "dstport": "dport", "destport": "dport",
    "packets": "packets", "bytes": "bytes", "flows": "flows",
    "flags": "flags", "tos": "tos", "class": "class",
    "attacktype": "attack_type", "attackid": "attack_id",
    "attackdescription": "attack_description",
}
_FLOW_FEATURES = ["total_packets", "total_bytes", "avg_packet_size",
                  "fwd_ratio", "bwd_ratio", "byte_rate", "packet_rate",
                  "syn_rate", "ack_rate", "rst_rate", "flow_duration"]
_AGG_OPS = {"total_packets": ("mean", "sum", "max"),
            "total_bytes": ("mean", "sum", "max")}


def _norm_col(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(name).strip().lower())


def parse_suffixed_number(series: pd.Series) -> pd.Series:
    """Plain numbers or K/M/G-suffixed (nfdump style), x1e3/1e6/1e9."""
    text = series.astype("string").str.strip()
    mult = pd.Series(1.0, index=series.index)
    for suffix, factor in (("K", 1e3), ("M", 1e6), ("G", 1e9)):
        hit = text.str.upper().str.endswith(suffix, na=False)
        mult = mult.mask(hit, factor)
        text = text.mask(hit, text.str[:-1].str.strip())
    return pd.to_numeric(text, errors="coerce") * mult


def parse_duration(series: pd.Series) -> tuple[pd.Series, bool]:
    """Numeric seconds; mm:ss.sss strings parsed as minutes:seconds."""
    numeric = pd.to_numeric(series, errors="coerce")
    if numeric.notna().mean() > 0.99:
        return numeric, False
    text = series.astype("string").str.strip()
    parts = text.str.split(":", expand=True)
    if parts.shape[1] >= 2:
        minutes = pd.to_numeric(parts.iloc[:, -2], errors="coerce")
        seconds = pd.to_numeric(parts.iloc[:, -1], errors="coerce")
        hours = (pd.to_numeric(parts.iloc[:, -3], errors="coerce")
                 if parts.shape[1] >= 3 else 0.0)
        return hours * 3600 + minutes * 60 + seconds, True
    return numeric, False


def _is_internal(tokens: pd.Series) -> np.ndarray:
    text = tokens.astype("string").str.strip()
    out = np.zeros(len(text), dtype=bool)
    for prefix in INTERNAL_PREFIXES:
        out |= text.str.startswith(prefix, na=False).to_numpy()
    return out


def read_flows(path: Path, chunksize: int = 500_000) -> tuple[pd.DataFrame, dict]:
    """Read one CIDDS-001 internal CSV into a compact flow frame."""
    frames, stats = [], {"rows_in": 0, "rows_dropped": 0,
                         "duration_colon_format": False}
    for chunk in pd.read_csv(path, chunksize=chunksize, dtype=str,
                             low_memory=False):
        stats["rows_in"] += len(chunk)
        chunk.columns = [_COLUMN_ALIASES.get(_norm_col(c), _norm_col(c))
                         for c in chunk.columns]
        required = {"timestamp", "duration", "src", "dst", "dport",
                    "packets", "bytes", "flags", "class"}
        missing = required - set(chunk.columns)
        if missing:
            raise ValueError(f"{path.name}: missing columns {sorted(missing)}; "
                             f"got {list(chunk.columns)}")
        ts = pd.to_datetime(chunk["timestamp"].str.strip(),
                            errors="coerce")
        duration, colon = parse_duration(chunk["duration"])
        stats["duration_colon_format"] |= bool(colon)
        packets = parse_suffixed_number(chunk["packets"])
        byte_count = parse_suffixed_number(chunk["bytes"])
        ok = ts.notna() & duration.notna() & packets.notna() \
            & byte_count.notna() & chunk["src"].notna() \
            & chunk["dst"].notna()
        stats["rows_dropped"] += int((~ok).sum())
        flags = chunk["flags"].fillna("").astype(str).str.upper()
        cls = chunk["class"].fillna("").astype(str).str.strip().str.lower()
        fam = (chunk["attack_type"].fillna("").astype(str).str.strip()
               .str.lower().str.replace(r"[^a-z]", "", regex=True)
               if "attack_type" in chunk else pd.Series("", index=chunk.index))
        frame = pd.DataFrame({
            "ts": ts[ok],
            "duration": duration[ok].astype(np.float64),
            "packets": packets[ok].astype(np.float64),
            "bytes": byte_count[ok].astype(np.float64),
            "src": chunk["src"][ok].astype(str).str.strip(),
            "dst": chunk["dst"][ok].astype(str).str.strip(),
            "dport": pd.to_numeric(chunk["dport"][ok],
                                   errors="coerce").fillna(0).astype(np.int64),
            "syn": flags[ok].str.contains("S").astype(np.int8),
            "ack": flags[ok].str.contains("A").astype(np.int8),
            "rst": flags[ok].str.contains("R").astype(np.int8),
            "attack": cls[ok].isin(["attacker", "victim"]).astype(np.int8),
            "family": fam[ok],
        })
        frames.append(frame)
    flows = pd.concat(frames, ignore_index=True)
    flows["src_int"] = _is_internal(flows["src"])
    flows["dst_int"] = _is_internal(flows["dst"])
    stats["rows_used"] = int(len(flows))
    return flows, stats


def _derived(flows: pd.DataFrame) -> pd.DataFrame:
    df = flows.copy()
    pkts = df["packets"].clip(lower=0)
    dur = df["duration"].clip(lower=0)
    safe_pkts = pkts.where(pkts > 0, 1.0)
    df["total_packets"] = pkts
    df["total_bytes"] = df["bytes"].clip(lower=0)
    df["avg_packet_size"] = df["total_bytes"] / safe_pkts
    fwd = np.where(df["src_int"], pkts, 0.0)
    bwd = np.where(~df["src_int"] & df["dst_int"], pkts, 0.0)
    df["fwd_ratio"] = fwd / safe_pkts
    df["bwd_ratio"] = bwd / safe_pkts
    df["byte_rate"] = df["total_bytes"] / np.maximum(dur, 1e-3)
    df["packet_rate"] = pkts / np.maximum(dur, 1e-3)
    df["syn_rate"] = df["syn"] / safe_pkts
    df["ack_rate"] = df["ack"] / safe_pkts
    df["rst_rate"] = df["rst"] / safe_pkts
    df["flow_duration"] = dur
    df["date"] = df["ts"].dt.date.astype(str)
    df["bin"] = ((df["ts"].dt.hour * 3600 + df["ts"].dt.minute * 60
                  + df["ts"].dt.second) // 30).astype(np.int64)
    df["sub"] = (df["ts"].dt.second % 30).astype(np.int64)
    return df


def _grid(series: pd.Series, dates: list[str]) -> np.ndarray:
    """(date,bin)-indexed series -> (len(dates),2880) float array, 0 fill."""
    idx = pd.MultiIndex.from_product([dates, range(BINS_PER_DAY)],
                                     names=["date", "bin"])
    return series.reindex(idx).fillna(0.0).to_numpy(
        dtype=np.float64).reshape(len(dates), BINS_PER_DAY)


def build_states(flows: pd.DataFrame) -> tuple[dict, dict]:
    """Per-day state arrays for included dates + build statistics."""
    df = _derived(flows)
    span = df.groupby("date")["ts"].agg(["min", "max"])
    span_hours = (span["max"] - span["min"]).dt.total_seconds() / 3600
    included = sorted(span_hours[span_hours >= 20].index)
    excluded = sorted(set(span_hours.index) - set(included))
    if not included:
        raise ValueError("no date passes the >=20h span rule")
    df = df[df["date"].isin(included)].copy()
    stats = {"dates_included": included, "dates_excluded_span_rule": excluded,
             "span_hours": {d: float(span_hours[d]) for d in span_hours.index},
             "flows_included": int(len(df))}
    keys = ["date", "bin"]
    grouped = df.groupby(keys, observed=True)
    flow_count = _grid(grouped.size().astype(float), included)
    attack_count = _grid(grouped["attack"].sum().astype(float), included)

    agg = np.zeros((len(included), BINS_PER_DAY, 24))
    col = 0
    for feat in _FLOW_FEATURES:
        ops = _AGG_OPS.get(feat, ("mean", "max"))
        sums = _grid(grouped[feat].sum(), included)
        maxs = _grid(grouped[feat].max(), included)
        mean = np.divide(sums, flow_count, out=np.zeros_like(sums),
                         where=flow_count > 0)
        for op in ops:
            agg[:, :, col] = {"mean": mean, "sum": sums, "max": maxs}[op]
            col += 1
    assert col == 24
    assert [f"{f}_{o}" for f in _FLOW_FEATURES
            for o in _AGG_OPS.get(f, ("mean", "max"))] == AGGREGATE_FEATURES

    host = _host_block(df, included, flow_count)
    family_counts = {}
    for fam in FAMILIES:
        sub = df[(df["attack"] == 1) & (df["family"] == fam)]
        family_counts[fam] = _grid(
            sub.groupby(keys, observed=True).size().astype(float), included)
    days = {}
    for i, date in enumerate(included):
        intensity = np.divide(attack_count[i], flow_count[i],
                              out=np.zeros(BINS_PER_DAY),
                              where=flow_count[i] > 0)
        days[date] = {
            "X": np.concatenate([agg[i], host[i]], 1).astype(np.float32),
            "mask": np.ones(BINS_PER_DAY, np.float32),
            "attack": (attack_count[i] > 0).astype(np.float32),
            "intensity": intensity.astype(np.float32),
            "flow_count": flow_count[i],
            "attack_flow_count": attack_count[i],
            "family_counts": {f: family_counts[f][i] for f in FAMILIES},
            "minutes": (np.arange(BINS_PER_DAY) * 0.5).astype(float),
        }
    return days, stats


def _host_block(df: pd.DataFrame, dates: list[str],
                flow_count: np.ndarray) -> np.ndarray:
    keys = ["date", "bin"]

    def distinct(cols, subset=None):
        sub = df if subset is None else df[subset]
        return _grid(sub.drop_duplicates(keys + cols)
                     .groupby(keys, observed=True).size().astype(float), dates)

    def first_seen_count(cols):
        first = df.groupby(["date"] + cols, observed=True)["bin"].min()
        first = first.reset_index().rename(columns={"bin": "bin"})
        return _grid(first.groupby(keys, observed=True).size()
                     .astype(float), dates)

    src_int, dst_int = df["src_int"], df["dst_int"]
    active_src = distinct(["src"], src_int)
    active_dst = distinct(["dst"], dst_int)
    distinct_src = distinct(["src"])
    distinct_dst = distinct(["dst"])
    new_src = first_seen_count(["src"])
    edge_count = distinct(["src", "dst"])
    new_edges = first_seen_count(["src", "dst"])

    pairs = df.drop_duplicates(keys + ["src", "dst"])
    fan_out = _grid(pairs.groupby(keys + ["src"], observed=True).size()
                    .groupby(keys, observed=True).max().astype(float), dates)
    fan_in = _grid(pairs.groupby(keys + ["dst"], observed=True).size()
                   .groupby(keys, observed=True).max().astype(float), dates)
    src_agg = df.groupby(keys + ["src"], observed=True).agg(
        pkts=("packets", "sum"), syn=("syn", "sum"), rst=("rst", "sum"))
    max_share_num = _grid(src_agg["pkts"].groupby(keys, observed=True)
                          .max().astype(float), dates)
    syn_ratio = _grid((src_agg["syn"] / (src_agg["pkts"] + 20))
                      .groupby(keys, observed=True).max().astype(float), dates)
    rst_ratio = _grid((src_agg["rst"] / (src_agg["pkts"] + 20))
                      .groupby(keys, observed=True).max().astype(float), dates)
    ext_out = df[src_int & ~dst_int].drop_duplicates(keys + ["src", "dst"])
    ext_in = df[~src_int & dst_int].drop_duplicates(keys + ["dst", "src"])
    peers_out = _grid(ext_out.groupby(keys + ["src"], observed=True).size()
                      .groupby(keys, observed=True).max().astype(float), dates) \
        if len(ext_out) else np.zeros_like(flow_count)
    peers_in = _grid(ext_in.groupby(keys + ["dst"], observed=True).size()
                     .groupby(keys, observed=True).max().astype(float), dates) \
        if len(ext_in) else np.zeros_like(flow_count)
    ext_peers = np.maximum(peers_out, peers_in)

    port_df = df[df["dport"] > 0]
    port_counts = port_df.groupby(keys + ["dport"], observed=True).size()
    totals = port_counts.groupby(keys, observed=True).transform("sum")
    p = port_counts / totals
    entropy = _grid((-(p * np.log(p))).groupby(keys, observed=True).sum()
                    .astype(float), dates)
    distinct_ports = distinct(["dport"], df["dport"] > 0)

    grouped = df.groupby(keys, observed=True)
    state_packets = _grid(grouped["packets"].sum(), dates)
    rare = df["dport"].isin(RARE_PORTS)
    rare_packets = _grid(df[rare].groupby(keys, observed=True)["packets"]
                         .sum(), dates) if rare.any() else np.zeros_like(flow_count)
    rare_hosts = distinct(["src"], rare)
    small = (df["bytes"] / df["packets"].where(df["packets"] > 0, 1.0)) < 128
    small_packets = _grid(df[small].groupby(keys, observed=True)["packets"]
                          .sum(), dates) if small.any() else np.zeros_like(flow_count)
    syn_noack = (df["syn"] == 1) & (df["ack"] == 0)
    syn_noack_packets = _grid(
        df[syn_noack].groupby(keys, observed=True)["packets"].sum(), dates) \
        if syn_noack.any() else np.zeros_like(flow_count)
    sub = df.groupby(keys + ["sub"], observed=True).size().unstack(
        fill_value=0).reindex(columns=range(30), fill_value=0)
    idx = pd.MultiIndex.from_product([dates, range(BINS_PER_DAY)],
                                     names=["date", "bin"])
    sub_arr = sub.reindex(idx).fillna(0).to_numpy(
        dtype=np.float64).reshape(len(dates), BINS_PER_DAY, 30)
    mean_bin = sub_arr.mean(2)
    burst_cv = np.where(mean_bin > 0,
                        sub_arr.std(2) / np.maximum(mean_bin, 1e-9), 0.0)
    safe_pkts = np.maximum(state_packets, 1.0)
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
        "max_host_packet_share": max_share_num / safe_pkts,
        "syn_ratio_host_max": np.clip(syn_ratio, 0, 1),
        "rst_ratio_host_max": np.clip(rst_ratio, 0, 1),
        "log_external_peers_max": np.log1p(ext_peers),
        "dst_port_entropy": entropy,
        "log_distinct_dst_ports": np.log1p(distinct_ports),
        "rare_port_packet_frac": rare_packets / safe_pkts,
        "log_rare_port_hosts": np.log1p(rare_hosts),
        "small_packet_frac": small_packets / safe_pkts,
        "burstiness_cv": burst_cv,
        "syn_noack_frac": syn_noack_packets / safe_pkts,
        "log_coverage_packets": np.log1p(state_packets),
        "coverage_ratio": np.ones_like(state_packets),
    }
    return np.stack([cols[name] for name in HOST_FEATURES], axis=2)
