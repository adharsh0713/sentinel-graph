import socket
import struct
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.pipeline.packet_features import (  # noqa: E402
    FEATURES, aggregate_partial, iter_packets_packetlevel, merge_partials)

# 2018-02-15 12:00:00 UTC = 08:00 AST -> state 0
BASE_TS = 1518696000


def tcp_packet(src, dst, sport, dport, seq=0, flags=0x02, ttl=64,
               window=8192, payload=b"", frag_field=0):
    seg = struct.pack("!HHIIHHHH", sport, dport, seq, 0,
                      (5 << 12) | flags, window, 0, 0) + payload
    total = 20 + len(seg)
    ip = struct.pack("!BBHHHBBH", 0x45, 0, total, 1, frag_field,
                     ttl, 6, 0) + socket.inet_aton(src) + socket.inet_aton(dst)
    return b"\x00" * 12 + b"\x08\x00" + ip + seg


def udp_packet(src, dst, sport, dport, ttl=32, payload=b"x" * 10):
    seg = struct.pack("!HHHH", sport, dport, 8 + len(payload), 0) + payload
    ip = struct.pack("!BBHHHBBH", 0x45, 0, 20 + len(seg), 1, 0x2000,
                     ttl, 17, 0) + socket.inet_aton(src) + socket.inet_aton(dst)
    return b"\x00" * 12 + b"\x08\x00" + ip + seg


def write_pcap(path, packets):
    with open(path, "wb") as fh:
        fh.write(struct.pack("<IHHiIII", 0xA1B2C3D4, 2, 4, 0, 0, 65535, 1))
        for ts, buf in packets:
            fh.write(struct.pack("<IIII", int(ts), 0, len(buf), len(buf)))
            fh.write(buf)


class TestPacketFeatures(unittest.TestCase):
    def test_feature_list(self):
        self.assertEqual(len(FEATURES), 24)
        self.assertEqual(len(set(FEATURES)), 24)

    def test_parser_fields(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "x.pcap"
            write_pcap(p, [(BASE_TS, tcp_packet(
                "172.31.0.1", "172.31.0.2", 1234, 80, seq=7, ttl=111,
                window=0, payload=b"hello"))])
            rows = list(iter_packets_packetlevel(p))
            self.assertEqual(len(rows), 1)
            ts, src, dst, sport, dport, proto, flags, seq, ttl, mf, off, win, pay = rows[0]
            self.assertEqual((sport, dport, proto, seq, ttl, win, pay),
                             (1234, 80, 6, 7, 111, 0, 5))
            self.assertFalse(mf)

    def test_scan_retrans_frag_and_merge(self):
        pkts = []
        # sequential port scan: 12 SYN attempts, ports 100..111
        for i in range(12):
            pkts.append((BASE_TS + i, tcp_packet(
                "172.31.0.9", "172.31.0.2", 40000 + i, 100 + i, ttl=64)))
        # data packet + exact retransmission (same seq)
        data = tcp_packet("172.31.0.1", "172.31.0.2", 1234, 80, seq=50,
                          flags=0x18, ttl=128, window=0, payload=b"y" * 100)
        pkts += [(BASE_TS + 13, data), (BASE_TS + 14, data)]
        # fragmented UDP, low TTL
        pkts.append((BASE_TS + 15, udp_packet(
            "172.31.0.3", "172.31.0.2", 53, 53, ttl=16)))
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "x.pcap"
            write_pcap(p, pkts)
            agg = aggregate_partial(p)
            agg2 = aggregate_partial(p)
            self.assertEqual(agg["total_packets"], 15)
            arr = merge_partials([agg], n_states=2, grid_offset=0)
            arr2 = merge_partials([agg2], n_states=2, grid_offset=0)
            self.assertTrue(np.array_equal(arr, arr2))  # determinism
            row = dict(zip(FEATURES, arr[0]))
            self.assertAlmostEqual(row["log_max_dst_ports_per_src"],
                                   np.log1p(12), places=5)
            self.assertAlmostEqual(row["log_scan_srcs"], np.log1p(1), places=5)
            self.assertAlmostEqual(row["seq_port_frac"], 1.0, places=5)
            self.assertAlmostEqual(row["retrans_frac"], 0.5, places=5)
            self.assertAlmostEqual(row["frag_frac"], 1 / 15, places=5)
            self.assertAlmostEqual(row["frag_mf_frac"], 1 / 15, places=5)
            self.assertAlmostEqual(row["zero_window_frac"], 2 / 14, places=5)
            self.assertAlmostEqual(row["ttl_low_frac"], 1 / 15, places=5)
            self.assertAlmostEqual(row["tcp_frac"], 14 / 15, places=5)
            self.assertAlmostEqual(row["udp_frac"], 1 / 15, places=5)
            self.assertTrue(np.isfinite(arr).all())
            # empty state is all-zero, never NaN
            self.assertTrue((arr[1] == 0).all())

    def test_merge_two_partials_unions_ports(self):
        a = [(BASE_TS, tcp_packet("172.31.0.9", "172.31.0.2", 1, 100 + i))
             for i in range(6)]
        b = [(BASE_TS, tcp_packet("172.31.0.9", "172.31.0.2", 2, 106 + i))
             for i in range(6)]
        with tempfile.TemporaryDirectory() as td:
            pa, pb = Path(td) / "a.pcap", Path(td) / "b.pcap"
            write_pcap(pa, a)
            write_pcap(pb, b)
            arr = merge_partials([aggregate_partial(pa),
                                  aggregate_partial(pb)], 1, 0)
            row = dict(zip(FEATURES, arr[0]))
            self.assertAlmostEqual(row["log_max_dst_ports_per_src"],
                                   np.log1p(12), places=5)


if __name__ == "__main__":
    unittest.main()
