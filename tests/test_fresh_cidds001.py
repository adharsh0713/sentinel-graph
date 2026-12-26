"""Synthetic tests for CIDDS-001 fresh builder (ADR-0083). No real data."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.pipeline.fresh_cidds001 import (  # noqa: E402
    build_states, parse_duration, parse_suffixed_number, read_flows)
from src.pipeline.probabilistic_gru import AGGREGATE_FEATURES, FEATURES  # noqa: E402

HEADER = ("Date first seen,Duration,Proto,Src IP Addr,Src Pt,"
          "Dst IP Addr,Dst Pt,Packets,Bytes,Flows,Flags,Tos,class,"
          "attackType,attackID,attackDescription")


def _csv(tmp_path, rows):
    path = tmp_path / "synthetic.csv"
    path.write_text(HEADER + "\n" + "\n".join(rows) + "\n")
    return path


def _row(ts, src="192.168.220.10", dst="192.168.100.5", dport=80,
         packets=10, byte_count=5000, duration="1.0", flags=".AP.SF",
         cls="normal", fam="---"):
    return (f"{ts},{duration},TCP,{src},12345,{dst},{dport},{packets},"
            f"{byte_count},1,{flags},0,{cls},{fam},---,---")


def test_suffix_and_duration_parsing():
    assert parse_suffixed_number(
        pd.Series(["10", "1.5 K", "2M", "1 G"])).tolist() == \
        [10.0, 1500.0, 2e6, 1e9]
    vals, colon = parse_duration(pd.Series(["0.5", "1.25"]))
    assert not colon and vals.tolist() == [0.5, 1.25]
    vals, colon = parse_duration(pd.Series(["01:30.000", "00:02.500"]))
    assert colon and vals.tolist() == [90.0, 2.5]


def test_states_labels_and_adaptations(tmp_path):
    rows = [
        _row("2017-03-13 00:00:05"),                       # bin 0 benign
        _row("2017-03-13 00:00:20", src="4711_8",          # bin 0 inbound
             dst="192.168.220.10", packets=4, byte_count=240,
             flags=".A...."),
        _row("2017-03-13 00:01:10", dport=22, packets=2,   # bin 2 attack
             byte_count=120, flags="....S.", cls="attacker",
             fam="bruteForce"),
        _row("2017-03-13 23:59:40"),                       # span anchor
        _row("2017-03-14 01:00:00"),                       # excluded date
    ]
    flows, stats = read_flows(_csv(tmp_path, rows))
    assert stats["rows_used"] == 5 and stats["rows_dropped"] == 0
    days, build = build_states(flows)
    assert build["dates_included"] == ["2017-03-13"]
    assert build["dates_excluded_span_rule"] == ["2017-03-14"]
    day = days["2017-03-13"]
    assert day["X"].shape == (2880, 48) and len(FEATURES) == 48
    assert day["mask"].sum() == 2880
    agg = dict(zip(AGGREGATE_FEATURES, day["X"][0, :24]))
    assert agg["total_packets_sum"] == 14
    assert agg["total_bytes_sum"] == 5240
    # direction-of-record: outbound flow fwd_ratio 1, inbound bwd_ratio 1
    assert agg["fwd_ratio_mean"] == pytest.approx(0.5)
    assert agg["bwd_ratio_mean"] == pytest.approx(0.5)
    # flag presence: one of two flows has SYN, over its 10 packets
    assert agg["syn_rate_max"] == pytest.approx(0.1)
    assert day["attack"][0] == 0 and day["attack"][2] == 1
    assert day["intensity"][2] == 1.0
    assert day["family_counts"]["bruteforce"][2] == 1
    # empty bin: zero aggregate, coverage_ratio degenerate 1
    assert np.all(day["X"][100, :24] == 0)
    assert day["X"][100, 47] == 1.0
    # host block: two distinct src in bin 0, one internal
    assert day["X"][0, 24 + 2] == pytest.approx(np.log1p(2))  # distinct src
    assert day["X"][0, 24 + 0] == pytest.approx(np.log1p(1))  # active src


def test_missing_columns_rejected(tmp_path):
    path = tmp_path / "bad.csv"
    path.write_text("a,b\n1,2\n")
    with pytest.raises(ValueError, match="missing columns"):
        read_flows(path)


def test_streaming_equivalent(tmp_path):
    from src.pipeline.fresh_cidds001 import build_states_streaming
    rows = [
        _row("2017-03-13 00:00:05"),
        _row("2017-03-13 00:00:20", src="4711_8",
             dst="192.168.220.10", packets=4, byte_count=240,
             flags=".A...."),
        _row("2017-03-13 00:01:10", dport=22, packets=2,
             byte_count=120, flags="....S.", cls="attacker",
             fam="bruteForce"),
        _row("2017-03-13 00:01:40", dst="192.168.100.9", dport=443),
        _row("2017-03-13 23:59:40"),
    ]
    path = _csv(tmp_path, rows)
    flows, _ = read_flows(path)
    days_a, _ = build_states(flows)
    days_b, stats_b = build_states_streaming(path, chunksize=2,
                                             progress=False)
    assert stats_b["dates_included"] == ["2017-03-13"]
    np.testing.assert_allclose(days_a["2017-03-13"]["X"],
                               days_b["2017-03-13"]["X"], rtol=1e-5,
                               atol=1e-5)
    np.testing.assert_array_equal(days_a["2017-03-13"]["attack"],
                                  days_b["2017-03-13"]["attack"])
