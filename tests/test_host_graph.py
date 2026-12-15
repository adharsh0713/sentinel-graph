import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.pipeline.host_graph import NODE_FEATURES, build_day  # noqa: E402


class TestHostGraph(unittest.TestCase):
    def test_build_day_on_sample(self):
        root = Path(__file__).resolve().parents[1]
        sample = root / "data/pcap_sample"
        if not sample.exists() or not list(sample.glob("*.pcap")):
            return  # sample is gitignored; builder covered when data present
        states = pd.read_parquet(
            root / "data/states_unified/Friday-16-02-2018_TrafficForML_CICFlowMeter.parquet")
        result = build_day(sample, states)
        assert result["node_features"].shape[0] == len(states)
        assert result["node_features"].shape[2] == len(NODE_FEATURES)
        assert result["packets"] > 0
        assert len(result["labels"]) == len(states)
        assert result["edge_index"].shape[1] == 2
        assert np.isfinite(result["node_features"]).all()


if __name__ == "__main__":
    unittest.main()
