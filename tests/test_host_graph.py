import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.pipeline.host_graph import (  # noqa: E402
    DEFAULT_INTERNAL_CIDRS, NODE_FEATURES, build_day, is_internal,
    normalise_internal_cidrs, state_index)


class TestHostGraph(unittest.TestCase):
    def test_state_index_corrected_grid(self):
        # Grid starts 08:00 AST. Epoch for 2018-02-14 13:00 AST = 17:00 UTC.
        import calendar
        epoch_13ast = calendar.timegm((2018, 2, 14, 17, 0, 0, 0, 0, 0))
        epoch_08ast = calendar.timegm((2018, 2, 14, 12, 0, 0, 0, 0, 0))
        self.assertEqual(state_index(epoch_08ast, 8 * 3600), 0)
        self.assertEqual(state_index(epoch_13ast, 8 * 3600), 600)

    def test_is_internal_default_preserves_training_network(self):
        # ADR-0076: default must reproduce the historical
        # ip.startswith("172.31.") behaviour exactly for valid IPv4.
        self.assertEqual(DEFAULT_INTERNAL_CIDRS, ("172.31.0.0/16",))
        for ip in ("172.31.0.1", "172.31.69.25", "172.31.255.255"):
            self.assertTrue(is_internal(ip), ip)
            self.assertTrue(ip.startswith("172.31."))
        for ip in ("172.30.0.1", "172.32.0.1", "10.0.0.1",
                   "192.168.1.1", "8.8.8.8"):
            self.assertFalse(is_internal(ip), ip)
            self.assertFalse(ip.startswith("172.31."))

    def test_is_internal_explicit_cidrs(self):
        cidrs = ("10.0.0.0/8", "192.168.50.0/24")
        self.assertTrue(is_internal("10.20.30.40", cidrs))
        self.assertTrue(is_internal("192.168.50.7", cidrs))
        self.assertFalse(is_internal("192.168.51.7", cidrs))
        # Training network is external once another network is named.
        self.assertFalse(is_internal("172.31.69.25", cidrs))
        # Host-bits-set and bare-address forms canonicalise.
        self.assertEqual(normalise_internal_cidrs(["10.0.0.1/8"]),
                         ("10.0.0.0/8",))
        self.assertEqual(normalise_internal_cidrs(None),
                         ("172.31.0.0/16",))

    def test_is_internal_fail_safe(self):
        # Unparseable address: external, never internal.
        self.assertFalse(is_internal("not-an-ip"))
        self.assertFalse(is_internal(""))
        self.assertFalse(is_internal("172.31.999.1"))
        # Empty/malformed config: loud error, not silent all-external.
        with self.assertRaises(ValueError):
            is_internal("10.0.0.1", ())
        with self.assertRaises(ValueError):
            normalise_internal_cidrs([])
        with self.assertRaises(ValueError):
            is_internal("10.0.0.1", ("banana/8",))
        with self.assertRaises(ValueError):
            build_day(Path("."), None, internal_cidrs=())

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
