import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.pipeline.benchmark import classification_metrics
from src.pipeline.data_pipeline import (
    aggregate_network_states,
    build_temporal_sequences,
    clean_flows,
    correct_cic_12h_timestamps,
    engineer_flow_features,
    load_config,
    validate_config,
)


class TestCanonicalPipeline(unittest.TestCase):
    def test_benchmark_metrics_include_false_positive_rate(self):
        metrics = classification_metrics(
            np.array([0, 0, 1, 1], dtype=np.int8),
            np.array([0.1, 0.8, 0.7, 0.2], dtype=np.float32),
            threshold=0.5,
        )
        self.assertEqual(metrics["tn"], 1)
        self.assertEqual(metrics["fp"], 1)
        self.assertEqual(metrics["fn"], 1)
        self.assertEqual(metrics["tp"], 1)
        self.assertAlmostEqual(metrics["fpr"], 0.5)
        self.assertAlmostEqual(metrics["f1"], 0.5)

    def test_config_contract(self):
        config = load_config()
        self.assertEqual(config["dataset"]["window_seconds"], 30)
        self.assertEqual(config["dataset"]["sequence_length"], 10)
        self.assertEqual(len(config["features"]["names"]), 24)
        validate_config(config)

    def test_split_overlap_rejected(self):
        config = load_config()
        config["splits"]["val"].append(config["splits"]["train"][0])
        with self.assertRaisesRegex(ValueError, "Day leakage"):
            validate_config(config)

    def test_missing_source_day_assignment_rejected(self):
        config = load_config()
        config["splits"]["test"].pop()
        with self.assertRaisesRegex(ValueError, "cover every expected source day"):
            validate_config(config)

    def test_cleaning_normalizes_headers_and_labels(self):
        raw = pd.DataFrame({
            " Timestamp ": ["14/02/2018 08:00:00", "bad", "14/02/2018 08:00:30"],
            " Label ": ["BENIGN", "Bot", "Bot"],
            " Tot Fwd Pkts ": [2, 1, 3],
            " Tot Bwd Pkts ": [2, 1, 1],
            " TotLen Fwd Pkts ": [100, 40, 150],
            " TotLen Bwd Pkts ": [100, 40, 50],
            " Dst Port ": [80, 443, 22],
            " Flow Duration ": [10, 20, 30],
            " Flow Byts/s ": [20, 4, 10],
            " Flow Pkts/s ": [1, 2, 3],
            " SYN Flag Cnt ": [0, 1, 1],
            " ACK Flag Cnt ": [1, 0, 1],
            " RST Flag Cnt ": [0, 0, 0],
            " FIN Flag Cnt ": [0, 0, 0],
            " Pkt Len Mean ": [50, 40, 50],
            " Pkt Len Std ": [1, 2, 3],
            " Flow IAT Mean ": [1, 2, 3],
            " Flow IAT Std ": [1, 2, 3],
            " Protocol ": [6, 6, 6],
        })
        cleaned, stats = clean_flows(raw)
        self.assertEqual(len(cleaned), 2)
        self.assertEqual(stats.invalid_timestamp_rows, 1)
        self.assertEqual(cleaned["is_attack"].tolist(), [0, 1])

    def test_12h_timestamp_correction(self):
        # ADR-0019: recorded 01:00-07:59 is really 13:00-19:59 AST;
        # 08:00-12:59 unchanged; NaT preserved; afternoon sorts after morning.
        parsed = pd.Series(pd.to_datetime([
            "2018-02-14 01:00:00", "2018-02-14 05:30:00",
            "2018-02-14 07:59:30", "2018-02-14 08:00:00",
            "2018-02-14 12:59:30", None]))
        fixed = correct_cic_12h_timestamps(parsed)
        self.assertEqual([str(v) for v in fixed[:5]], [
            "2018-02-14 13:00:00", "2018-02-14 17:30:00",
            "2018-02-14 19:59:30", "2018-02-14 08:00:00",
            "2018-02-14 12:59:30"])
        self.assertTrue(pd.isna(fixed.iloc[5]))
        ordered = fixed.dropna().sort_values()
        self.assertEqual(ordered.iloc[0].hour, 8)
        self.assertEqual(ordered.iloc[-1].hour, 19)

    def test_state_aggregation_and_empty_bins(self):
        raw = pd.DataFrame({
            "timestamp": pd.to_datetime(["2018-02-14 08:00:00", "2018-02-14 08:01:00"]),
            "label": ["BENIGN", "Bot"], "is_attack": [0, 1],
            "fwd_packets": [2, 3], "bwd_packets": [2, 1],
            "fwd_bytes": [100, 150], "bwd_bytes": [100, 50],
            "flow_duration": [10, 30], "byte_rate": [20, 10], "packet_rate": [1, 3],
            "syn_count": [0, 1], "ack_count": [1, 1], "rst_count": [0, 0],
        })
        states = aggregate_network_states(raw, window_seconds=30)
        self.assertEqual(len(states), 3)
        self.assertTrue(bool(states.loc[1, "is_empty_window"]))
        self.assertEqual(states.loc[1, "total_packets_sum"], 0)
        self.assertEqual(states.loc[2, "attack_flow_count"], 1)

    def test_sequence_targets_are_strictly_future(self):
        states = pd.DataFrame({
            "timestamp": pd.date_range("2018-02-14", periods=15, freq="30s"),
            "feature": np.arange(15, dtype=np.float32),
            "is_attack_mean": np.array([0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0], dtype=np.float32),
        })
        arrays = build_temporal_sequences(states, feature_names=["feature"], sequence_length=3, horizons_steps=[1, 2, 4])
        np.testing.assert_array_equal(arrays["X"][0, :, 0], [0, 1, 2])
        self.assertEqual(arrays["y_attack_h1"][0], 0)
        self.assertEqual(arrays["y_attack_h4"][0], 1)
        self.assertEqual(arrays["timestamps"][0], np.datetime64("2018-02-14T00:01:00"))
        self.assertEqual(len(arrays["X"]), 9)


if __name__ == "__main__":
    unittest.main()
