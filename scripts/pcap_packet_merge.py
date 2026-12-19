"""Merge W1 packet-feature partials -> per-day (n_states, 24) arrays.

Reads data/packet_features_full/partials/<day>/*.pkl
(scripts/pcap_packet_stream.py), writes
data/packet_features_full/<day>_packet_features.npy aligned to
data/states_unified rows by grid offset, plus
reports/pcap_packet_coverage.json. Safe on partial progress; coverage
reported, never faked (ADR-0038).
"""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.pcap_packet_stream import DAYS, OUT  # noqa: E402
from src.pipeline.packet_features import FEATURES, merge_partials  # noqa: E402


def main():
    manifest = json.loads((OUT / "manifest.json").read_text()) \
        if (OUT / "manifest.json").exists() else {}
    days = sys.argv[1:] or DAYS
    assert all(d in DAYS for d in days), days
    report = {"features": FEATURES, "days": {}}
    for day in days:
        states = pd.read_parquet(
            ROOT / f"data/states_unified/{day}_TrafficForML_CICFlowMeter.parquet")
        n = len(states)
        start = states["timestamp"].iloc[0]
        offset = int(((start.hour * 3600 + start.minute * 60 + start.second)
                      - 8 * 3600) // 30)
        files = sorted((OUT / "partials" / day).glob("*.pkl"))
        total = manifest.get(day, {}).get("entries_total", 0)
        info = {"partials": len(files), "entries_total": total,
                "coverage_fraction": len(files) / total if total else 0,
                "states": n, "grid_offset_states": offset}
        if files:
            packets = [0]

            def gen():
                for f in files:
                    agg = pickle.loads(f.read_bytes())
                    packets[0] += agg["total_packets"]
                    yield agg

            arr = merge_partials(gen(), n, offset)
            assert arr.shape == (n, len(FEATURES))
            assert np.isfinite(arr).all()
            np.save(OUT / f"{day}_packet_features.npy", arr)
            info["packets"] = packets[0]
            info["nonzero_states"] = int((np.abs(arr).sum(1) > 0).sum())
        report["days"][day] = info
        print(day, info, flush=True)
    (ROOT / "reports/pcap_packet_coverage.json").write_text(
        json.dumps(report, indent=2))
    print(json.dumps(report["days"], indent=2))


if __name__ == "__main__":
    main()
