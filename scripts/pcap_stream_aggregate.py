"""Extract-process-discard streaming for full-coverage PCAP (ADR-0019).

Workaround for the ~340 GiB compressed full-coverage archive set on a
~139 GiB-free disk: never retain raw PCAP. For each per-host zip entry:
HTTP-Range fetch -> stream-decompress to a temp file -> build per-30s-state
host-graph aggregates (node/edge counts) -> delete the raw file -> keep only
aggregates. Peak disk = largest single entry (uncompressed) + aggregates.

Usage: python scripts/pcap_stream_aggregate.py --day Wednesday-21-02-2018 \
           --entries 6 --cap-gib 5
Writes reports/pcap_streaming_proof.json (merged by day/entry).
Aggregates: data/host_graph_stream/<day>.json (gitignored).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import struct
import sys
import time
import urllib.parse
import urllib.request
import zlib
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.pipeline.host_graph import is_internal, iter_packets  # noqa: E402

BUCKET = "https://cse-cic-ids2018.s3.amazonaws.com/"


def fetch_range(url: str, start: int, end: int) -> bytes:
    req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}"})
    with urllib.request.urlopen(req, timeout=300) as r:
        return r.read()


def stream_entry(url: str, entry: dict, tmp: Path, attempts: int = 5) -> dict:
    """Range-fetch + decompress one entry to tmp; verify size + CRC32.

    A truncated download (connection drop mid-entry) is retried from
    scratch: at full-coverage scale a single drop must not abort the
    whole run. Raises IOError after ``attempts`` failed tries; the
    caller leaves the entry without a partial so a later resumable
    run retries it. Verification is never relaxed on retry.
    """
    off = entry["local_header_offset"]
    header = fetch_range(url, off, off + 29)
    assert header[:4] == b"PK\x03\x04", entry["name"]
    nlen, elen = struct.unpack_from("<HH", header, 26)
    data_start = off + 30 + nlen + elen
    total = entry["compressed"]
    last_err: Exception | None = None
    for attempt in range(1, attempts + 1):
        req = urllib.request.Request(
            url, headers={"Range": f"bytes={data_start}-{data_start + total - 1}"})
        decomp = zlib.decompressobj(-15) if entry["method"] == 8 else None
        crc, written, downloaded = 0, 0, 0
        sha = hashlib.sha256()
        try:
            with urllib.request.urlopen(req, timeout=300) as resp, open(tmp, "wb") as fh:
                while True:
                    chunk = resp.read(1 << 20)
                    if not chunk:
                        break
                    downloaded += len(chunk)
                    raw = decomp.decompress(chunk) if decomp else chunk
                    if raw:
                        fh.write(raw)
                        crc = zlib.crc32(raw, crc)
                        sha.update(raw)
                        written += len(raw)
                if decomp:
                    tail = decomp.flush()
                    if tail:
                        fh.write(tail)
                        crc = zlib.crc32(tail, crc)
                        sha.update(tail)
                        written += len(tail)
            if downloaded != total:
                raise IOError(
                    f"{entry['name']}: truncated download "
                    f"{downloaded}/{total} compressed bytes")
            if written != entry["uncompressed"]:
                raise IOError(
                    f"{entry['name']}: written {written} != "
                    f"uncompressed {entry['uncompressed']}")
            if crc & 0xFFFFFFFF != entry["crc32"]:
                raise IOError(f"{entry['name']}: crc32 mismatch")
            return {"downloaded": downloaded, "written": written,
                    "sha256": sha.hexdigest(), "attempts": attempt}
        except (IOError, OSError, zlib.error) as err:
            last_err = err
            if attempt < attempts:
                print(f"retry {attempt}/{attempts - 1} {entry['name']}: {err}",
                      flush=True)
                time.sleep(5 * attempt)
    raise IOError(f"{entry['name']}: failed after {attempts} attempts: {last_err}")


def aggregate_entry(path: Path) -> dict:
    """Per-30s-state aggregates on the corrected AST grid (ADR-0019).

    State index = seconds since 08:00 AST // 30. Keeps node packet/byte
    counts and directed edge packet counts; raw packets are discarded.
    """
    node_counts: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0, 0])
    edge_counts: dict[str, int] = defaultdict(int)
    packets = 0
    for ts, src, dst, sport, dport, proto, length, flags, seq in iter_packets(path):
        packets += 1
        ast_tod = (ts - 4 * 3600) % 86400
        state = int((ast_tod - 8 * 3600) // 30)
        if state < 0 or state >= 1440:
            continue
        u = src if is_internal(src) else "EXTERNAL"
        v = dst if is_internal(dst) else "EXTERNAL"
        nu = node_counts[f"{state}|{u}"]
        nu[1] += 1; nu[3] += length
        nv = node_counts[f"{state}|{v}"]
        nv[0] += 1; nv[2] += length
        edge_counts[f"{state}|{u}|{v}"] += 1
    return {"packets": packets,
            "node_state_rows": len(node_counts),
            "edge_state_rows": len(edge_counts),
            "nodes": dict(node_counts), "edges": dict(edge_counts)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--day", default="Wednesday-21-02-2018")
    ap.add_argument("--entries", type=int, default=6)
    ap.add_argument("--cap-gib", type=float, default=5.0)
    ap.add_argument("--min-mib", type=float, default=0.0)
    args = ap.parse_args()

    inv = json.loads((ROOT / "data/pcap_inventory_full.json").read_text())
    files = [f for f in inv[args.day]["files"]
             if f["name"].split("/")[-1] and f["compressed"] > 0
             and not f["name"].endswith(".lnk") and f["compressed"] >= args.min_mib * 1024**2]
    files.sort(key=lambda f: f["compressed"])
    selected, total = [], 0
    for f in files:
        if len(selected) >= args.entries:
            break
        if total + f["compressed"] > args.cap_gib * 1024**3:
            continue
        selected.append(f)
        total += f["compressed"]

    url = BUCKET + urllib.parse.quote(
        f"Original Network Traffic and Log data/{args.day}/pcap.zip")
    agg_dir = ROOT / "data/host_graph_stream"
    agg_dir.mkdir(parents=True, exist_ok=True)
    tmp = agg_dir / "_stream_tmp.pcap"
    results = []
    merged_nodes: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0, 0])
    merged_edges: dict[str, int] = defaultdict(int)
    t0 = time.time()
    for entry in selected:
        t_entry = time.time()
        info = stream_entry(url, entry, tmp)
        peak_raw = tmp.stat().st_size
        agg = aggregate_entry(tmp)
        tmp.unlink()  # discard raw; only aggregates retained
        assert not tmp.exists()
        for k, v in agg["nodes"].items():
            m = merged_nodes[k]
            for i in range(4):
                m[i] += v[i]
        for k, v in agg["edges"].items():
            merged_edges[k] += v
        elapsed = time.time() - t_entry
        results.append({
            "entry": entry["name"], "compressed": entry["compressed"],
            "uncompressed": entry["uncompressed"], "downloaded": info["downloaded"],
            "sha256": info["sha256"], "packets": agg["packets"],
            "node_state_rows": agg["node_state_rows"],
            "edge_state_rows": agg["edge_state_rows"],
            "peak_raw_bytes_on_disk": peak_raw,
            "raw_deleted": True, "seconds": round(elapsed, 3),
        })
        print(entry["name"].split("/")[-1], agg["packets"], "pkts",
              round(elapsed, 2), "s, raw deleted", flush=True)
    total_seconds = time.time() - t0
    agg_path = agg_dir / f"{args.day}.json"
    agg_path.write_text(json.dumps(
        {"nodes": dict(merged_nodes), "edges": dict(merged_edges)}))
    agg_bytes = agg_path.stat().st_size
    downloaded = sum(r["downloaded"] for r in results)
    packets = sum(r["packets"] for r in results)
    gib = 1024**3
    proof = {
        "method": "range-extract -> decompress temp -> aggregate -> delete raw; aggregates only retained",
        "day": args.day, "entries": results,
        "downloaded_bytes": downloaded, "packets": packets,
        "total_seconds": round(total_seconds, 3),
        "end_to_end_mib_per_s": round(downloaded / 1024**2 / total_seconds, 3),
        "packets_per_s": round(packets / total_seconds),
        "peak_raw_bytes": max(r["peak_raw_bytes_on_disk"] for r in results),
        "aggregate_bytes_retained": agg_bytes,
        "raw_files_retained": 0,
        "full_coverage_estimate": {
            "compressed_gib_8_days": 340,
            "hours_at_measured_rate": round(340 * gib / (downloaded / total_seconds) / 3600, 2),
            "note": "Linear extrapolation at measured end-to-end rate for the selected entries; "
                    "request overhead, packet processing dominates. Peak disk stays at "
                    "largest single entry + aggregates regardless of total.",
        },
    }
    out = ROOT / "reports/pcap_streaming_proof.json"
    existing = json.loads(out.read_text()) if out.exists() else {}
    existing[args.day] = proof
    out.write_text(json.dumps(existing, indent=2))
    print(json.dumps({k: proof[k] for k in proof if k != "entries"}, indent=2))


if __name__ == "__main__":
    main()
