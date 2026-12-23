"""W3 external DDoS (ADR-0068): parity + accumulator + bootstrap tests."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.ddos_external import (  # noqa: E402
    AGG_FEATURES, HOST_FEATURES, RENAME, HostAccumulator,
    day_bootstrap, day_metrics, paired_delta_bootstrap, windows)
from src.pipeline.data_pipeline import (  # noqa: E402
    aggregate_network_states, clean_flows, engineer_flow_features)


def _flows(names_2019: bool) -> pd.DataFrame:
    base = {
        "Dst Port": [80, 53, 80, 443],
        "Protocol": [6, 17, 6, 6],
        "Timestamp": ["2018-11-03 09:00:05", "2018-11-03 09:00:10",
                      "2018-11-03 09:00:40", "2018-11-03 09:01:05"],
        "Flow Duration": [1000, 2000, 3000, 4000],
        "Flow IAT Mean": [10.0, 20.0, 30.0, 40.0],
        "Flow IAT Std": [1.0, 2.0, 3.0, 4.0],
        "Label": ["BENIGN", "DrDoS_DNS", "BENIGN", "Syn"],
    }
    cols18 = {
        "Tot Fwd Pkts": [5, 2, 5, 1], "Tot Bwd Pkts": [5, 0, 4, 0],
        "TotLen Fwd Pkts": [500, 200, 500, 60],
        "TotLen Bwd Pkts": [600, 0, 400, 0],
        "Flow Byts/s": [100.0, 200.0, 90.0, 60.0],
        "Flow Pkts/s": [10.0, 20.0, 9.0, 1.0],
        "SYN Flag Cnt": [1, 0, 1, 1], "ACK Flag Cnt": [1, 0, 1, 0],
        "RST Flag Cnt": [0, 0, 0, 0], "FIN Flag Cnt": [1, 0, 1, 0],
        "Pkt Len Mean": [110.0, 100.0, 100.0, 60.0],
        "Pkt Len Std": [10.0, 0.0, 5.0, 0.0],
    }
    if names_2019:
        inv = {v: k for k, v in RENAME.items()}
        cols = {inv[k]: v for k, v in cols18.items()}
        base["Destination Port"] = base.pop("Dst Port")
    else:
        cols = cols18
    return pd.DataFrame({**base, **cols})


def test_synthetic_parity_2018_vs_2019_names():
    """ADR-0068 Exp B criterion 4: identical aggregate states."""
    f18, _ = clean_flows(_flows(False), "synthetic18", day_first=False,
                         year_min=2018, year_max=2019, correct_12h=False)
    raw19 = _flows(True).rename(columns=RENAME)
    raw19 = raw19.rename(columns={"Destination Port": "Dst Port"})
    f19, _ = clean_flows(raw19, "synthetic19", day_first=False,
                         year_min=2018, year_max=2019, correct_12h=False)
    s18 = aggregate_network_states(engineer_flow_features(f18))
    s19 = aggregate_network_states(engineer_flow_features(f19))
    np.testing.assert_allclose(
        s18[list(AGG_FEATURES)].to_numpy(dtype=float),
        s19[list(AGG_FEATURES)].to_numpy(dtype=float), equal_nan=True)
    assert (s18["is_attack_mean"] == s19["is_attack_mean"]).all()


def test_rename_covers_aggregate_inputs():
    assert len(AGG_FEATURES) == 24 and len(HOST_FEATURES) == 24


def test_host_accumulator_basic():
    flows = pd.DataFrame({
        "timestamp": pd.to_datetime(
            ["2018-11-03 09:00:01", "2018-11-03 09:00:02",
             "2018-11-03 09:00:31"]),
        "Source IP": ["172.16.0.5", "192.168.50.1", "172.16.0.6"],
        "Destination IP": ["192.168.50.1", "172.16.0.5", "192.168.50.1"],
        "Destination Port": [80, 12345, 22],
        "fwd_packets": [10.0, 5.0, 3.0], "bwd_packets": [0.0, 5.0, 0.0],
        "syn_count": [1.0, 1.0, 1.0], "ack_count": [0.0, 1.0, 0.0],
        "rst_count": [0.0, 0.0, 0.0],
        "avg_packet_size": [60.0, 500.0, 60.0]})
    acc = HostAccumulator()
    acc.add(flows, np.array([0, 0, 1]))
    out = acc.finalise(2)
    assert out.shape == (2, 24)
    idx = {n: i for i, n in enumerate(HOST_FEATURES)}
    assert out[0, idx["log_distinct_src_all"]] == np.float32(np.log1p(2))
    assert out[1, idx["log_new_src_hosts"]] == np.float32(np.log1p(1))
    assert out[0, idx["coverage_ratio"]] == 1.0
    assert out[1, idx["rare_port_packet_frac"]] == 1.0  # port 22
    assert np.isfinite(out).all()


def test_windows_horizons():
    arrays = {"d": {"X": np.zeros((30, 49), np.float32),
                    "intensity": np.arange(30, dtype=np.float32) / 30,
                    "attack": (np.arange(30) >= 15).astype(np.float32)}}
    w = windows(arrays, ["d"])
    assert w["seq"].shape == (11, 10, 49)
    assert w["y"].shape == (11, 4)


def test_day_bootstrap_and_delta():
    rng = np.random.default_rng(0)
    per_day = {}
    for d in ("a", "b"):
        y = (rng.random(200) > 0.5).astype(float)
        per_day[d] = {"y": y, "p": np.clip(y * 0.8 + rng.random(200) * 0.2, 0, 1)}
    boot = day_bootstrap(per_day, draws=200)
    assert boot["roc"]["ci95"][0] > 0.5
    delta = paired_delta_bootstrap(per_day, per_day, draws=50)
    assert abs(delta["roc"]["mean"]) < 1e-9
    m = day_metrics(per_day["a"]["y"], per_day["a"]["p"])
    assert m["roc"] is not None and not m["low_support"]
