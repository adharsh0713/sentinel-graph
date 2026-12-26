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


def read_flows(path: Path, chunksize: int = 250_000) -> tuple[pd.DataFrame, dict]:
    """Read one CIDDS-001 internal CSV into a compact coded flow frame.

    Host tokens and families are integer-coded chunk by chunk and
    timestamps reduced to date/bin/sub-bin so a ~1.2 GB week CSV stays
    well inside a 6 GiB budget (diagnose-fix after OOM, 2026-12-26;
    protocol and feature definitions unchanged).
    """
    frames, stats = [], {"rows_in": 0, "rows_dropped": 0,
                         "duration_colon_format": False}
    token_codes: dict[str, int] = {}
    date_codes: dict[str, int] = {}

    def code(series: pd.Series, table: dict) -> np.ndarray:
        codes, uniques = pd.factorize(series.fillna(""))
        mapped = np.empty(len(uniques), dtype=np.int32)
        for i, value in enumerate(uniques):
            hit = table.get(value)
            if hit is None:
                hit = len(table)
                table[value] = hit
            mapped[i] = hit
        return mapped[codes]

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
        ts = pd.to_datetime(chunk["timestamp"].str.strip(), errors="coerce")
        duration, colon = parse_duration(chunk["duration"])
        stats["duration_colon_format"] |= bool(colon)
        packets = parse_suffixed_number(chunk["packets"])
        byte_count = parse_suffixed_number(chunk["bytes"])
        ok = (ts.notna() & duration.notna() & packets.notna()
              & byte_count.notna() & chunk["src"].notna()
              & chunk["dst"].notna()).to_numpy()
        stats["rows_dropped"] += int((~ok).sum())
        flags = chunk["flags"].fillna("").astype(str).str.upper()
        cls = chunk["class"].fillna("").astype(str).str.strip().str.lower()
        fam = (chunk["attack_type"].fillna("").astype(str).str.strip()
               .str.lower().str.replace(r"[^a-z]", "", regex=True)
               if "attack_type" in chunk
               else pd.Series("", index=chunk.index))
        fam_code = np.full(len(chunk), -1, dtype=np.int8)
        for i, name in enumerate(FAMILIES):
            fam_code[(fam == name).to_numpy()] = i
        src_text = chunk["src"].astype(str).str.strip()
        dst_text = chunk["dst"].astype(str).str.strip()
        seconds = (ts.dt.hour * 3600 + ts.dt.minute * 60
                   + ts.dt.second).to_numpy()
        frame = pd.DataFrame({
            "date_code": code(ts.dt.date.astype(str), date_codes),
            "bin": (seconds // 30).astype(np.int16),
            "sub": (ts.dt.second % 30).to_numpy().astype(np.int8),
            "ts_seconds": (ts.astype("int64") // 10**9).to_numpy(),
            "duration": duration.to_numpy(dtype=np.float64),
            "packets": packets.to_numpy(dtype=np.float64),
            "bytes": byte_count.to_numpy(dtype=np.float64),
            "src": code(src_text, token_codes),
            "dst": code(dst_text, token_codes),
            "src_int": _is_internal(src_text),
            "dst_int": _is_internal(dst_text),
            "dport": pd.to_numeric(chunk["dport"], errors="coerce")
                     .fillna(0).to_numpy().astype(np.int32),
            "syn": flags.str.contains("S").to_numpy().astype(np.int8),
            "ack": flags.str.contains("A").to_numpy().astype(np.int8),
            "rst": flags.str.contains("R").to_numpy().astype(np.int8),
            "attack": cls.isin(["attacker", "victim"]).to_numpy()
                      .astype(np.int8),
            "family_code": fam_code,
        })[ok]
        frames.append(frame)
    flows = pd.concat(frames, ignore_index=True)
    del frames
    flows.attrs["date_labels"] = {v: k for k, v in date_codes.items()}
    stats["rows_used"] = int(len(flows))
    stats["distinct_host_tokens"] = len(token_codes)
    return flows, stats


def _derived(flows: pd.DataFrame) -> pd.DataFrame:
    df = flows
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
    return df


def _grid(series: pd.Series, dates: list[str]) -> np.ndarray:
    """(date,bin)-indexed series -> (len(dates),2880) float array, 0 fill."""
    idx = pd.MultiIndex.from_product([dates, range(BINS_PER_DAY)],
                                     names=["date_code", "bin"])
    return series.reindex(idx).fillna(0.0).to_numpy(
        dtype=np.float64).reshape(len(dates), BINS_PER_DAY)


def build_states(flows: pd.DataFrame) -> tuple[dict, dict]:
    """Per-day state arrays for included dates + build statistics."""
    labels = flows.attrs["date_labels"]
    df = _derived(flows)
    span = df.groupby("date_code")["ts_seconds"].agg(["min", "max"])
    span_hours = (span["max"] - span["min"]) / 3600
    included_codes = sorted(
        (c for c in span_hours.index if span_hours[c] >= 20),
        key=lambda c: labels[c])
    included = [labels[c] for c in included_codes]
    excluded = sorted(labels[c] for c in span_hours.index
                      if c not in included_codes)
    if not included:
        raise ValueError("no date passes the >=20h span rule")
    df = df[df["date_code"].isin(included_codes)]
    stats = {"dates_included": included,
             "dates_excluded_span_rule": excluded,
             "span_hours": {labels[c]: float(span_hours[c])
                            for c in span_hours.index},
             "flows_included": int(len(df))}
    keys = ["date_code", "bin"]
    grouped = df.groupby(keys, observed=True)
    flow_count = _grid(grouped.size().astype(float), included_codes)
    attack_count = _grid(grouped["attack"].sum().astype(float),
                         included_codes)

    agg = np.zeros((len(included), BINS_PER_DAY, 24))
    col = 0
    for feat in _FLOW_FEATURES:
        ops = _AGG_OPS.get(feat, ("mean", "max"))
        sums = _grid(grouped[feat].sum(), included_codes)
        maxs = _grid(grouped[feat].max(), included_codes)
        mean = np.divide(sums, flow_count, out=np.zeros_like(sums),
                         where=flow_count > 0)
        for op in ops:
            agg[:, :, col] = {"mean": mean, "sum": sums, "max": maxs}[op]
            col += 1
    assert col == 24
    assert [f"{f}_{o}" for f in _FLOW_FEATURES
            for o in _AGG_OPS.get(f, ("mean", "max"))] == AGGREGATE_FEATURES

    host = _host_block(df, included_codes, flow_count)
    family_counts = {}
    for i, fam in enumerate(FAMILIES):
        sub = df[(df["attack"] == 1) & (df["family_code"] == i)]
        family_counts[fam] = _grid(
            sub.groupby(keys, observed=True).size().astype(float),
            included_codes)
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
    keys = ["date_code", "bin"]

    def distinct(cols, subset=None):
        sub = df if subset is None else df[subset]
        return _grid(sub.drop_duplicates(keys + cols)
                     .groupby(keys, observed=True).size().astype(float), dates)

    def first_seen_count(cols):
        first = df.groupby(["date_code"] + cols, observed=True)["bin"].min()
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
                                     names=["date_code", "bin"])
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


# ------------------------------------------------------- streaming build --
def _unique_rows(*cols: np.ndarray) -> np.ndarray:
    """Unique rows of int64 columns as a structured array."""
    arr = np.empty(len(cols[0]), dtype=[(f"c{i}", "i8")
                                        for i in range(len(cols))])
    for i, col in enumerate(cols):
        arr[f"c{i}"] = col
    return np.unique(arr)


def build_states_streaming(path: Path, chunksize: int = 250_000,
                           progress: bool = True) -> tuple[dict, dict]:
    """Streaming equivalent of read_flows+build_states (ADR-0083).

    Diagnose-fix after two OOM kills at the 6 GiB cap holding a full
    week of flows: per-chunk sufficient statistics + distinct-tuple
    collectors only. Feature definitions identical to build_states;
    equivalence is unit-tested on synthetic data.
    """
    max_dates = 16
    shape = (max_dates, BINS_PER_DAY)
    flow_count = np.zeros(shape)
    attack_count = np.zeros(shape)
    family_count = np.zeros((len(FAMILIES),) + shape)
    feat_sum = {f: np.zeros(shape) for f in _FLOW_FEATURES}
    feat_max = {f: np.full(shape, -np.inf) for f in _FLOW_FEATURES}
    state_packets = np.zeros(shape)
    rare_packets = np.zeros(shape)
    small_packets = np.zeros(shape)
    syn_noack_packets = np.zeros(shape)
    sub_bins = np.zeros(shape + (30,))
    span_min = np.full(max_dates, np.iinfo(np.int64).max, dtype=np.int64)
    span_max = np.zeros(max_dates, dtype=np.int64)
    collectors = {k: [] for k in (
        "src_all", "dst_all", "src_int", "dst_int", "edges", "rare_hosts",
        "ext_out", "ext_in", "new_src", "new_edges")}
    port_parts, src_agg_parts = [], []
    token_codes: dict[str, int] = {}
    date_codes: dict[str, int] = {}
    stats = {"rows_in": 0, "rows_dropped": 0,
             "duration_colon_format": False, "rows_used": 0}

    def code(series, table):
        codes, uniques = pd.factorize(series.fillna(""))
        mapped = np.empty(len(uniques), dtype=np.int64)
        for i, value in enumerate(uniques):
            hit = table.get(value)
            if hit is None:
                hit = len(table)
                table[value] = hit
            mapped[i] = hit
        return mapped[codes]

    for chunk in pd.read_csv(path, chunksize=chunksize, dtype=str,
                             low_memory=False, skipinitialspace=True):
        stats["rows_in"] += len(chunk)
        chunk.columns = [_COLUMN_ALIASES.get(_norm_col(c), _norm_col(c))
                         for c in chunk.columns]
        required = {"timestamp", "duration", "src", "dst", "dport",
                    "packets", "bytes", "flags", "class"}
        missing = required - set(chunk.columns)
        if missing:
            raise ValueError(f"{path.name}: missing columns "
                             f"{sorted(missing)}; got {list(chunk.columns)}")
        ts = pd.to_datetime(chunk["timestamp"].str.strip(),
                            format="%Y-%m-%d %H:%M:%S.%f", errors="coerce")
        if ts.isna().mean() > 0.01:
            ts = pd.to_datetime(chunk["timestamp"].str.strip(),
                                errors="coerce")
        duration, colon = parse_duration(chunk["duration"])
        stats["duration_colon_format"] |= bool(colon)
        packets = parse_suffixed_number(chunk["packets"])
        byte_count = parse_suffixed_number(chunk["bytes"])
        ok = (ts.notna() & duration.notna() & packets.notna()
              & byte_count.notna() & chunk["src"].notna()
              & chunk["dst"].notna()).to_numpy()
        stats["rows_dropped"] += int((~ok).sum())
        stats["rows_used"] += int(ok.sum())
        flags = chunk["flags"].fillna("").astype(str).str.upper()
        cls = chunk["class"].fillna("").astype(str).str.strip().str.lower()
        fam = (chunk["attack_type"].fillna("").astype(str).str.strip()
               .str.lower().str.replace(r"[^a-z]", "", regex=True)
               if "attack_type" in chunk
               else pd.Series("", index=chunk.index))
        fam_code = np.full(len(chunk), -1, dtype=np.int64)
        for i, name in enumerate(FAMILIES):
            fam_code[(fam == name).to_numpy()] = i
        src_text = chunk["src"].astype(str).str.strip()
        dst_text = chunk["dst"].astype(str).str.strip()
        date_code = code(ts.dt.date.astype(str), date_codes)
        seconds = (ts.dt.hour * 3600 + ts.dt.minute * 60
                   + ts.dt.second).to_numpy()
        bin_idx = seconds // 30
        sub_idx = (ts.dt.second % 30).to_numpy()
        ts_seconds = (ts.astype("int64") // 10**9).to_numpy()
        src = code(src_text, token_codes)
        dst = code(dst_text, token_codes)
        src_int, dst_int = _is_internal(src_text), _is_internal(dst_text)
        dport = pd.to_numeric(chunk["dport"], errors="coerce") \
            .fillna(0).to_numpy().astype(np.int64)
        syn = flags.str.contains("S").to_numpy()
        ack = flags.str.contains("A").to_numpy()
        rst = flags.str.contains("R").to_numpy()
        attack = cls.isin(["attacker", "victim"]).to_numpy()
        pkts = np.clip(packets.to_numpy(dtype=np.float64), 0, None)
        byts = np.clip(byte_count.to_numpy(dtype=np.float64), 0, None)
        dur = np.clip(duration.to_numpy(dtype=np.float64), 0, None)
        del chunk, flags, cls, fam, src_text, dst_text, ts
        m = ok
        (date_code, bin_idx, sub_idx, ts_seconds, src, dst, src_int,
         dst_int, dport, syn, ack, rst, attack, pkts, byts, dur,
         fam_code) = [a[m] for a in (
             date_code, bin_idx, sub_idx, ts_seconds, src, dst, src_int,
             dst_int, dport, syn, ack, rst, attack, pkts, byts, dur,
             fam_code)]
        state = date_code * BINS_PER_DAY + bin_idx
        flat = (date_code, bin_idx)
        np.add.at(flow_count, flat, 1.0)
        np.add.at(attack_count, flat, attack.astype(float))
        for i in range(len(FAMILIES)):
            sel = attack & (fam_code == i)
            np.add.at(family_count[i], (date_code[sel], bin_idx[sel]), 1.0)
        safe_pkts = np.where(pkts > 0, pkts, 1.0)
        derived = {
            "total_packets": pkts, "total_bytes": byts,
            "avg_packet_size": byts / safe_pkts,
            "fwd_ratio": np.where(src_int, pkts, 0.0) / safe_pkts,
            "bwd_ratio": np.where(~src_int & dst_int, pkts, 0.0)
            / safe_pkts,
            "byte_rate": byts / np.maximum(dur, 1e-3),
            "packet_rate": pkts / np.maximum(dur, 1e-3),
            "syn_rate": syn / safe_pkts, "ack_rate": ack / safe_pkts,
            "rst_rate": rst / safe_pkts, "flow_duration": dur}
        for feat, values in derived.items():
            np.add.at(feat_sum[feat], flat, values)
            np.maximum.at(feat_max[feat], flat, values)
        np.add.at(state_packets, flat, pkts)
        rare = np.isin(dport, list(RARE_PORTS))
        np.add.at(rare_packets, (date_code[rare], bin_idx[rare]),
                  pkts[rare])
        small = (byts / safe_pkts) < 128
        np.add.at(small_packets, (date_code[small], bin_idx[small]),
                  pkts[small])
        syn_noack = syn & ~ack
        np.add.at(syn_noack_packets,
                  (date_code[syn_noack], bin_idx[syn_noack]),
                  pkts[syn_noack])
        np.add.at(sub_bins, (date_code, bin_idx, sub_idx), 1.0)
        for d in np.unique(date_code):
            sel = date_code == d
            span_min[d] = min(span_min[d], ts_seconds[sel].min())
            span_max[d] = max(span_max[d], ts_seconds[sel].max())
        collectors["src_all"].append(_unique_rows(state, src))
        collectors["dst_all"].append(_unique_rows(state, dst))
        collectors["src_int"].append(
            _unique_rows(state[src_int], src[src_int]))
        collectors["dst_int"].append(
            _unique_rows(state[dst_int], dst[dst_int]))
        collectors["edges"].append(_unique_rows(state, src, dst))
        collectors["rare_hosts"].append(
            _unique_rows(state[rare], src[rare]))
        sel = src_int & ~dst_int
        collectors["ext_out"].append(
            _unique_rows(state[sel], src[sel], dst[sel]))
        sel = ~src_int & dst_int
        collectors["ext_in"].append(
            _unique_rows(state[sel], dst[sel], src[sel]))
        collectors["new_src"].append(
            _unique_rows(date_code, src, bin_idx))
        collectors["new_edges"].append(
            _unique_rows(date_code, src, dst, bin_idx))
        port_sel = dport > 0
        port_parts.append(pd.DataFrame(
            {"state": state[port_sel], "dport": dport[port_sel]})
            .groupby(["state", "dport"], observed=True).size()
            .rename("n").reset_index())
        src_agg_parts.append(pd.DataFrame(
            {"state": state, "src": src, "pkts": pkts,
             "syn": syn.astype(float), "rst": rst.astype(float)})
            .groupby(["state", "src"], observed=True).sum().reset_index())
        if progress:
            print(f"  chunk rows_in={stats['rows_in']} "
                  f"tokens={len(token_codes)}", flush=True)

    labels = {v: k for k, v in date_codes.items()}
    span_hours = {labels[d]: float((span_max[d] - span_min[d]) / 3600)
                  for d in labels}
    included_codes = sorted(
        (d for d in labels if span_hours[labels[d]] >= 20),
        key=lambda d: labels[d])
    included = [labels[d] for d in included_codes]
    excluded = sorted(set(labels.values()) - set(included))
    if not included:
        raise ValueError("no date passes the >=20h span rule")
    stats.update({"dates_included": included,
                  "dates_excluded_span_rule": excluded,
                  "span_hours": span_hours,
                  "distinct_host_tokens": len(token_codes),
                  "flows_included": int(flow_count[included_codes].sum())})

    def sel(arr):
        return arr[included_codes]

    fc = sel(flow_count)
    agg = np.zeros((len(included), BINS_PER_DAY, 24))
    col = 0
    for feat in _FLOW_FEATURES:
        ops = _AGG_OPS.get(feat, ("mean", "max"))
        sums, maxs = sel(feat_sum[feat]), sel(feat_max[feat])
        maxs = np.where(fc > 0, maxs, 0.0)
        mean = np.divide(sums, fc, out=np.zeros_like(sums), where=fc > 0)
        for op in ops:
            agg[:, :, col] = {"mean": mean, "sum": sums, "max": maxs}[op]
            col += 1

    def uniq(name):
        parts = [p for p in collectors[name] if len(p)]
        return np.unique(np.concatenate(parts)) if parts else \
            np.empty(0, dtype=[("c0", "i8")])

    def count_grid(rows):
        counts = np.bincount(rows["c0"], minlength=max_dates * BINS_PER_DAY)
        return counts.reshape(shape)[included_codes].astype(float)

    def max_grid(states, values):
        out = np.zeros(max_dates * BINS_PER_DAY)
        if len(states):
            np.maximum.at(out, states, values)
        return out.reshape(shape)[included_codes]

    edges = uniq("edges")
    fan_out_pairs = _unique_rows(edges["c0"], edges["c1"])
    # fan-out = distinct dst per (state,src): count edges per pair key
    pair_key = edges["c0"] * (len(token_codes) + 1) + edges["c1"]
    _, pair_counts = np.unique(pair_key, return_counts=True)
    fan_out = max_grid(fan_out_pairs["c0"], pair_counts.astype(float))
    fan_in_pairs = _unique_rows(edges["c0"], edges["c2"])
    pair_key = edges["c0"] * (len(token_codes) + 1) + edges["c2"]
    _, pair_counts = np.unique(pair_key, return_counts=True)
    fan_in = max_grid(fan_in_pairs["c0"], pair_counts.astype(float))

    def peers(name):
        rows = uniq(name)
        if not len(rows):
            return np.zeros_like(fc)
        pairs = _unique_rows(rows["c0"], rows["c1"])
        key = rows["c0"] * (len(token_codes) + 1) + rows["c1"]
        _, counts = np.unique(key, return_counts=True)
        return max_grid(pairs["c0"], counts.astype(float))

    def first_seen(name, ncols):
        rows = uniq(name)
        frame = pd.DataFrame({f"c{i}": rows[f"c{i}"]
                              for i in range(ncols + 1)})
        first = frame.groupby([f"c{i}" for i in range(ncols)],
                              observed=True)[f"c{ncols}"].min()
        counts = np.zeros(shape)
        for (date_c, *_), bin_v in first.items():
            counts[date_c, bin_v] += 1
        return counts[included_codes]

    port_counts = pd.concat(port_parts).groupby(
        ["state", "dport"], observed=True)["n"].sum().reset_index()
    totals = port_counts.groupby("state", observed=True)["n"] \
        .transform("sum")
    p = port_counts["n"] / totals
    entropy_by_state = (-(p * np.log(p))).groupby(
        port_counts["state"], observed=True).sum()
    entropy = np.zeros(max_dates * BINS_PER_DAY)
    entropy[entropy_by_state.index.to_numpy()] = entropy_by_state.to_numpy()
    entropy = entropy.reshape(shape)[included_codes]
    distinct_ports = np.zeros(max_dates * BINS_PER_DAY)
    dp = port_counts.groupby("state", observed=True).size()
    distinct_ports[dp.index.to_numpy()] = dp.to_numpy()
    distinct_ports = distinct_ports.reshape(shape)[included_codes]

    src_agg = pd.concat(src_agg_parts).groupby(
        ["state", "src"], observed=True).sum().reset_index()
    max_share_num = max_grid(src_agg["state"].to_numpy(),
                             src_agg["pkts"].to_numpy())
    syn_ratio = max_grid(src_agg["state"].to_numpy(),
                         (src_agg["syn"] / (src_agg["pkts"] + 20)).to_numpy())
    rst_ratio = max_grid(src_agg["state"].to_numpy(),
                         (src_agg["rst"] / (src_agg["pkts"] + 20)).to_numpy())
    sub = sel(sub_bins)
    mean_bin = sub.mean(2)
    burst_cv = np.where(mean_bin > 0,
                        sub.std(2) / np.maximum(mean_bin, 1e-9), 0.0)
    sp = sel(state_packets)
    safe = np.maximum(sp, 1.0)
    distinct_src = count_grid(uniq("src_all"))
    edge_count = count_grid(edges)
    cols = {
        "log_active_src_hosts": np.log1p(count_grid(uniq("src_int"))),
        "log_active_dst_hosts": np.log1p(count_grid(uniq("dst_int"))),
        "log_distinct_src_all": np.log1p(distinct_src),
        "log_distinct_dst_all": np.log1p(count_grid(uniq("dst_all"))),
        "log_new_src_hosts": np.log1p(first_seen("new_src", 2)),
        "new_src_rate": first_seen("new_src", 2)
        / np.maximum(distinct_src, 1),
        "log_edge_count": np.log1p(edge_count),
        "log_new_edges": np.log1p(first_seen("new_edges", 3)),
        "new_edge_rate": first_seen("new_edges", 3)
        / np.maximum(edge_count, 1),
        "log_fan_out_max": np.log1p(fan_out),
        "log_fan_in_max": np.log1p(fan_in),
        "max_host_packet_share": max_share_num / safe,
        "syn_ratio_host_max": np.clip(syn_ratio, 0, 1),
        "rst_ratio_host_max": np.clip(rst_ratio, 0, 1),
        "log_external_peers_max": np.log1p(
            np.maximum(peers("ext_out"), peers("ext_in"))),
        "dst_port_entropy": entropy,
        "log_distinct_dst_ports": np.log1p(distinct_ports),
        "rare_port_packet_frac": sel(rare_packets) / safe,
        "log_rare_port_hosts": np.log1p(count_grid(uniq("rare_hosts"))),
        "small_packet_frac": sel(small_packets) / safe,
        "burstiness_cv": burst_cv,
        "syn_noack_frac": sel(syn_noack_packets) / safe,
        "log_coverage_packets": np.log1p(sp),
        "coverage_ratio": np.ones_like(sp),
    }
    host = np.stack([cols[name] for name in HOST_FEATURES], axis=2)
    ac = sel(attack_count)
    days = {}
    for i, date in enumerate(included):
        intensity = np.divide(ac[i], fc[i], out=np.zeros(BINS_PER_DAY),
                              where=fc[i] > 0)
        days[date] = {
            "X": np.concatenate([agg[i], host[i]], 1).astype(np.float32),
            "mask": np.ones(BINS_PER_DAY, np.float32),
            "attack": (ac[i] > 0).astype(np.float32),
            "intensity": intensity.astype(np.float32),
            "flow_count": fc[i], "attack_flow_count": ac[i],
            "family_counts": {f: family_count[j][included_codes][i]
                              for j, f in enumerate(FAMILIES)},
            "minutes": (np.arange(BINS_PER_DAY) * 0.5).astype(float),
        }
    return days, stats
