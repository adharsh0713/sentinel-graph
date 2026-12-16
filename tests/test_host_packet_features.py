import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.pipeline.host_packet_features import FEATURES, build_day_features  # noqa: E402


class TestHostPacketFeatures(unittest.TestCase):
    def test_feature_list_unique(self):
        self.assertEqual(len(FEATURES), 24)
        self.assertEqual(len(set(FEATURES)), 24)
        self.assertIn("coverage_ratio", FEATURES)

    def test_build_day_on_subset(self):
        root = Path(__file__).resolve().parents[1]
        day = "Thursday-15-02-2018"
        day_dir = root / "data/pcap_hosts" / day
        hg = root / "data/host_graph" / f"{day}.npz"
        if not day_dir.exists() or not hg.exists():
            return  # subset data is gitignored; covered when present
        states = pd.read_parquet(
            root / "data/states_unified" / f"{day}_TrafficForML_CICFlowMeter.parquet")
        arr = build_day_features(day_dir, states, hg)
        self.assertEqual(arr.shape, (len(states), len(FEATURES)))
        self.assertTrue(np.isfinite(arr).all())
        cov = arr[:, FEATURES.index("coverage_ratio")]
        self.assertTrue((cov >= 0).all() and (cov <= 2).all())


if __name__ == "__main__":
    unittest.main()
