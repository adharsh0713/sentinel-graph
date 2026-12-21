"""W1 retrain on packet-feature stream completion (ADR-0038).

Locked protocol identical to ADR-0037 full-coverage arms; only change is
appending the 24-feature packet block (full coverage, 8 days) after
aggregate 24 + host 24 + coverage mask. Tue-20/Wed-21 packet block is
train-mean imputed (covered train days), same handling as host block.
Arms: GRU+host+packet, SentinelNet+packet (onset_weight=0). 5 seeds,
20 epochs, val FPR<=5% thresholds. No test tuning, no promotion.
Writes reports/packet_feature_retrain.json with ADR-0037 comparators.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import scripts.programme_gru_host_own as prog  # noqa: E402
from scripts.programme_gru_host_own import (  # noqa: E402
    COVERED, DAYS, decision_row, run_seeds, states_for, strip_private)
from src.pipeline.packet_features import FEATURES as PACKET_FEATURES  # noqa: E402

FULL_HOST = ROOT / "data/host_graph_full"
PACKET = ROOT / "data/packet_features_full"


def full_host_features(day, states):
    arr = np.load(FULL_HOST / f"{day}_host_features.npy")
    assert arr.shape[0] == len(states), (day, arr.shape)
    return arr


def packet_block(day, states):
    if day in COVERED:
        arr = np.load(PACKET / f"{day}_packet_features.npy")
        assert arr.shape == (len(states), len(PACKET_FEATURES)), (day, arr.shape)
        return arr
    means = [np.load(PACKET / f"{d}_packet_features.npy")
             for d in DAYS["train"] if d in COVERED]
    mean = np.concatenate(means).mean(0)
    return np.tile(mean, (len(states), 1)).astype(np.float32)


def load_data_with_packet():
    prog.day_host_features = full_host_features
    data = prog.load_data(10, 30, augmented=True)
    out = []
    for split, days in DAYS.items():
        parts = []
        for day in days:
            states = states_for(day, 30)
            frame = states.copy()
            pkt = packet_block(day, states)
            names = [f"packet_{n}" for n in PACKET_FEATURES]
            for j, name in enumerate(names):
                frame[name] = pkt[:, j]
            parts.append(prog.sequences(frame, names, 10, 30)["X"])
        packet_x = np.concatenate(parts)
        split_data = dict(data[len(out)])
        assert packet_x.shape[:2] == split_data["X"].shape[:2], (
            split, packet_x.shape, split_data["X"].shape)
        split_data["X"] = np.concatenate([split_data["X"], packet_x], axis=2)
        out.append(split_data)
    return tuple(out)


def main():
    coverage = json.loads(
        (ROOT / "reports/pcap_packet_coverage.json").read_text())
    incomplete = {d: v["coverage_fraction"]
                  for d, v in coverage["days"].items()
                  if v["coverage_fraction"] < 1.0}
    assert not incomplete, f"packet stream incomplete: {incomplete}"
    data = load_data_with_packet()
    print("input dim", data[0]["X"].shape, flush=True)
    arms = {
        "gru_host_packet_full_coverage": run_seeds(
            {"kind": "gru", "hidden": 64, "dropout": 0.2}, data,
            label="W1 gru-host-packet"),
        "sentinelnet_packet_full_coverage": run_seeds(
            {"kind": "sentinelnet", "kwargs": {}}, data,
            label="W1 sentinelnet-packet", onset_weight=0.0),
    }
    report = {
        "protocol": ("ADR-0038 locked protocol: 5/2/3, 10x30s, 5 seeds, "
                     "20 epochs, val FPR<=5% thresholds, aggregate24 + "
                     "host24 full-coverage + mask + packet24 full-coverage; "
                     "Tue-20/Wed-21 host+packet train-mean imputed. "
                     "No test tuning, no promotion."),
        "packet_features": PACKET_FEATURES,
        "comparators_adr0037": {
            "gru_host_full_coverage": {"f1": 0.757, "quiet": 0.674,
                                       "onsets": "1/5", "episodes": 39},
            "sentinelnet_full_coverage": {"f1": 0.739, "quiet": 0.623,
                                          "onsets": "1/5", "episodes": 42},
            "champion_sentinelnet_subset": {"f1": 0.707, "quiet": 0.213,
                                            "onsets": "0/5", "episodes": 16},
        },
        "decision_matrix": [decision_row(k, v) for k, v in arms.items()],
        "decision_rows": [
            decision_row("GRU+host+packet full-coverage ensemble",
                         arms["gru_host_packet_full_coverage"]),
            decision_row("SentinelNet+packet full-coverage ensemble",
                         arms["sentinelnet_packet_full_coverage"]),
        ],
        "arms": arms,
    }
    (ROOT / "reports/packet_feature_retrain.json").write_text(
        json.dumps(strip_private(report), indent=2))
    print(json.dumps(report["decision_matrix"], indent=2))


if __name__ == "__main__":
    main()
