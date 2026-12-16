import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.pipeline.host_graph import NODE_FEATURES, build_day, state_index  # noqa: E402


class TestHostGraph(unittest.TestCase):
    def test_state_index_corrected_grid(self):
        # Grid starts 08:00 AST. Epoch for 2018-02-14 13:00 AST = 17:00 UTC.
        import calendar
        epoch_13ast = calendar.timegm((2018, 2, 14, 17, 0, 0, 0, 0, 0))
        epoch_08ast = calendar.timegm((2018, 2, 14, 12, 0, 0, 0, 0, 0))
        self.assertEqual(state_index(epoch_08ast, 8 * 3600), 0)
        self.assertEqual(state_index(epoch_13ast, 8 * 3600), 600)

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
