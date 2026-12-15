"""Build host-graph dataset (ADR-0017 subset) into data/host_graph/."""
from __future__ import annotations
import json, sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.pipeline.host_graph import build_day, iter_day_packets, is_internal  # noqa: E402
from collections import defaultdict  # noqa: E402

DAYS = ["Wednesday-14-02-2018", "Thursday-15-02-2018", "Friday-16-02-2018",
        "Thursday-22-02-2018", "Friday-23-02-2018",
        "Wednesday-28-02-2018", "Thursday-01-03-2018", "Friday-02-03-2018"]


def main() -> None:
    # Global node index from train days' internal hosts (top 255 by packets)
    hosts: dict[str, int] = defaultdict(int)
    for day in DAYS[:2]:  # node discovery; Fri-16 re-parse avoided
        for pkt in iter_day_packets(ROOT / "data/pcap_hosts" / day):
            for ip in (pkt[1], pkt[2]):
                if is_internal(ip):
                    hosts[ip] += 1
    top = [h for h, _ in sorted(hosts.items(), key=lambda kv: -kv[1])[:255]]
    node_index = {h: i for i, h in enumerate(sorted(top))}
    node_index["EXTERNAL"] = len(node_index)
    print("nodes", len(node_index))

    out_dir = ROOT / "data/host_graph"
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = {"node_index": node_index, "days": {}}
    for day in DAYS:
        states = pd.read_parquet(
            ROOT / f"data/states_unified/{day}_TrafficForML_CICFlowMeter.parquet")
        result = build_day(ROOT / "data/pcap_hosts" / day, states, node_index)
        np.savez_compressed(
            out_dir / f"{day}.npz",
            node_features=result["node_features"], edge_state=result["edge_state"],
            edge_index=result["edge_index"], edge_features=result["edge_features"],
            labels=result["labels"], intensity=result["intensity"])
        meta["days"][day] = {
            "packets_observed": result["packets"],
            "states": int(len(states)), "edges": int(len(result["edge_state"])),
            "attack_states": int(result["labels"].sum()),
            "offset_seconds": result["offset_seconds"],
            "offset_correlation": result["offset_correlation"],
            "active_node_states": int((result["node_features"][:, :, 0] +
                                       result["node_features"][:, :, 1] > 0).sum()),
        }
        print(day, meta["days"][day])
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    (ROOT / "reports/host_graph_dataset.json").write_text(json.dumps(
        {k: v for k, v in meta.items() if k != "node_index"} |
        {"nodes": len(node_index)}, indent=2))
    print("done")


if __name__ == "__main__":
    main()
