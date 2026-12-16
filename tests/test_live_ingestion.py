import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.pipeline.live_ingestion import (  # noqa: E402
    FlowRecord, LiveStateBuilder, zeek_conn_records)

BASE = 1700000100.0  # epoch, 30s-aligned


def packet(builder, ts, src="172.31.69.7", dst="8.8.8.8", sport=1234,
           dport=53, proto=17, frame=100, flags=0, seq=0, payload=58):
    builder.ingest_packet(ts, src, dst, sport, dport, proto, frame,
                          flags, seq, payload)


class TestLiveBuilder(unittest.TestCase):
    def test_packet_state_both_streams(self):
        b = LiveStateBuilder()
        for i in range(3):
            packet(b, BASE + i)
            packet(b, BASE + i + 0.1, src="8.8.8.8", dst="172.31.69.7",
                   sport=53, dport=1234, frame=120, payload=78)
        b.flush()
        states = b.pop_states()
        self.assertEqual(len(states), 1)
        s = states[0]
        self.assertEqual(s.flow_count, 1)
        self.assertEqual(s.packet_count, 6)
        self.assertEqual(s.mask, 1.0)
        self.assertEqual(s.aggregate[1], 6)       # total_packets_sum
        self.assertEqual(s.aggregate[4], 408)     # total_bytes_sum payload
        self.assertIsNotNone(s.host)

    def test_empty_bins_zero_and_mask(self):
        b = LiveStateBuilder(host_stream_expected=True)
        packet(b, BASE)
        packet(b, BASE + 95)
        b.flush()
        states = b.pop_states()
        self.assertEqual(len(states), 4)
        self.assertTrue(np.all(states[1].aggregate == 0))
        self.assertEqual(states[1].mask, 1.0)     # covered-but-empty
        self.assertTrue(np.all(states[1].host == 0))

    def test_flow_only_degraded_mask(self):
        b = LiveStateBuilder()
        b.ingest_flow(FlowRecord(start_ts=BASE, duration_us=1e6,
                                 fwd_packets=10, bwd_packets=5,
                                 fwd_bytes=1000, bwd_bytes=500))
        b.flush()
        s = b.pop_states()[0]
        self.assertEqual(s.mask, 0.0)
        self.assertIsNone(s.host)
        self.assertEqual(s.aggregate[1], 15)

    def test_late_data_dropped_not_mutating(self):
        b = LiveStateBuilder(emit_grace_s=0, allowed_lateness_s=0)
        packet(b, BASE)
        packet(b, BASE + 200)   # watermark emits early bins
        emitted = b.pop_states()
        self.assertGreaterEqual(len(emitted), 1)
        packet(b, BASE + 1)     # late for emitted bin
        self.assertEqual(b.counters["dropped_late_packets"], 1)

    def test_out_of_order_before_first_emission(self):
        b = LiveStateBuilder(emit_grace_s=1e9, allowed_lateness_s=1e9)
        b.ingest_flow(FlowRecord(start_ts=BASE + 60, fwd_packets=1))
        b.ingest_flow(FlowRecord(start_ts=BASE, fwd_packets=2))
        b.flush()
        states = b.pop_states()
        self.assertEqual([s.bin_start for s in states], [BASE, BASE + 30, BASE + 60])
        self.assertEqual(b.counters["dropped_late_flows"], 0)

    def test_cic_flag_presence_semantics(self):
        b = LiveStateBuilder()
        for i in range(5):
            packet(b, BASE + i, proto=6, dport=443, flags=0x12, seq=i)
        b.flush()
        s = b.pop_states()[0]
        # syn_rate_mean = 1 presence / 5 packets
        from src.pipeline.m2_inference import FEATURES
        self.assertAlmostEqual(
            float(s.aggregate[FEATURES.index("syn_rate_mean")]), 0.2)

    def test_window_and_status(self):
        b = LiveStateBuilder(host_stream_expected=True)
        for k in range(10):
            packet(b, BASE + k * 30)
        b.flush()
        window = b.window()
        self.assertIsNotNone(window)
        agg, host, masks = window
        self.assertEqual(agg.shape, (10, 24))
        self.assertEqual(host.shape, (10, 24))
        self.assertEqual(masks, [1.0] * 10)
        self.assertEqual(b.status()["window_states"], 10)

    def test_zeek_adapter(self):
        import tempfile
        content = (
            "#separator \\x09\n"
            "#fields\tts\tuid\tid.orig_h\tid.orig_p\tid.resp_h\t"
            "id.resp_p\tproto\tduration\torig_bytes\tresp_bytes\t"
            "conn_state\thistory\torig_pkts\tresp_pkts\n"
            f"{BASE}\tC1\t172.31.69.7\t1234\t8.8.8.8\t443\ttcp\t1.5\t"
            "1000\t2000\tSF\tShADadFf\t10\t8\n")
        with tempfile.NamedTemporaryFile(
                "w", suffix=".log", delete=False) as fh:
            fh.write(content)
            path = Path(fh.name)
        records = list(zeek_conn_records(path))
        self.assertEqual(len(records), 1)
        rec = records[0]
        self.assertEqual(rec.src, "172.31.69.7")
        self.assertEqual(rec.syn_count, 1.0)
        b = LiveStateBuilder()
        b.ingest_flow(rec)
        b.flush()
        s = b.pop_states()[0]
        self.assertEqual(s.mask, 1.0)  # host approx from endpoints
        self.assertIsNotNone(s.host)

    def test_bounded_seen_sets(self):
        b = LiveStateBuilder(max_seen=5)
        for i in range(20):
            packet(b, BASE + i, src=f"172.31.69.{i}")
        b.flush()
        self.assertGreater(b.status()["seen_src_evictions"], 0)


if __name__ == "__main__":
    unittest.main()
