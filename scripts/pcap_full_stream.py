"""Full-coverage PCAP extract-process-discard streaming (Phase 4).

Resumable, parallel (default 4 streams). For each per-host zip entry in
the 8 selected days: HTTP-Range fetch -> decompress temp -> aggregate
sufficient statistics for host-packet features + host graph -> delete
raw -> keep partial aggregate pickle. Progress manifest in
data/host_graph_full/manifest.json; rerunning skips completed entries.
Peak disk = one temp entry per worker + partial aggregates.

Partial aggregates per entry contain, keyed by 30s state index on the
corrected AST grid: packet/small/rare/syn-noack counts, 1s sub-bins,
dst-port counts, src/dst/rare-host sets, per-node in/out packets/bytes,
peer/port sets, flag counts, and per-edge packets/bytes/ports/flags.
Merging partials (scripts/pcap_full_merge.py) reconstructs the exact
ADR-0023 host features and host-graph dataset at full coverage.
Capture-observed counting (no dedup), consistent with ADR-0017/0023.

Usage: python scripts/pcap_full_stream.py [--workers 4] [--days ...]
       [--max-gib N] [--time-budget-min N]
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
import urllib.parse
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.pcap_stream_aggregate import BUCKET, stream_entry  # noqa: E402
from src.pipeline.host_graph import is_internal, iter_packets, state_index  # noqa: E402
from src.pipeline.host_packet_features import RARE_PORTS, TH_ACK, TH_RST, TH_SYN  # noqa: E402

DAYS = ["Wednesday-14-02-2018", "Thursday-15-02-2018", "Friday-16-02-2018",
        "Thursday-22-02-2018", "Friday-23-02-2018",
        "Wednesday-28-02-2018", "Thursday-01-03-2018", "Friday-02-03-2018"]
OUT = ROOT / "data/host_graph_full"
GRID_START = 8 * 3600  # states grid starts 08:00 AST (checked per day in merge)


def aggregate_partial(path: Path) -> dict:
    agg = {
        "packets": Counter(), "small": Counter(), "rare": Counter(),
        "syn_noack": Counter(), "sub_bins": defaultdict(Counter),
        "port_counts": defaultdict(Counter),
        "src_sets": defaultdict(set), "dst_sets": defaultdict(set),
        "rare_hosts": defaultdict(set),
        "node": defaultdict(lambda: [0] * 10),  # in/out pkts/bytes, syn/rst/ack in/out
        "in_peers": defaultdict(set), "out_peers": defaultdict(set),
        "in_ext": defaultdict(set), "out_ext": defaultdict(set),
        "dst_ports": defaultdict(set), "src_ports": defaultdict(set),
        "edge": defaultdict(lambda: [0, 0, 0, 0]),  # pkts, bytes, syn, rst
        "edge_ports": defaultdict(set),
        "total_packets": 0,
    }
    for ts, src, dst, sport, dport, proto, length, flags, seq in iter_packets(path):
        s = state_index(ts, GRID_START)
        if s < 0 or s >= 1440:
            continue
        agg["total_packets"] += 1
        agg["packets"][s] += 1
        ast_tod = (ts - 4 * 3600) % 86400
        agg["sub_bins"][s][int(ast_tod % 30)] += 1
        if length < 128:
            agg["small"][s] += 1
        if dport in RARE_PORTS:
            agg["rare"][s] += 1
            agg["rare_hosts"][s].add(src)
        if flags & TH_SYN and not flags & TH_ACK:
            agg["syn_noack"][s] += 1
        if dport:
            agg["port_counts"][s][dport] += 1
        agg["src_sets"][s].add(src)
        agg["dst_sets"][s].add(dst)
        u = src if is_internal(src) else "EXTERNAL"
        v = dst if is_internal(dst) else "EXTERNAL"
        nu = agg["node"][(s, u)]; nv = agg["node"][(s, v)]
        nu[1] += 1; nu[3] += length
        nv[0] += 1; nv[2] += length
        if flags & TH_SYN:
            nv[4] += 1; nu[5] += 1
        if flags & TH_RST:
            nv[6] += 1; nu[7] += 1
        if flags & TH_ACK:
            nv[8] += 1; nu[9] += 1
        agg["out_peers"][(s, u)].add(v); agg["in_peers"][(s, v)].add(u)
        if v == "EXTERNAL":
            agg["out_ext"][(s, u)].add(dst)
        if u == "EXTERNAL":
            agg["in_ext"][(s, v)].add(src)
        if dport:
            agg["dst_ports"][(s, u)].add(dport)
        if sport:
            agg["src_ports"][(s, v)].add(sport)
        e = agg["edge"][(s, u, v)]
        e[0] += 1; e[1] += length
        if flags & TH_SYN:
            e[2] += 1
        if flags & TH_RST:
            e[3] += 1
        if dport:
            agg["edge_ports"][(s, u, v)].add(dport)
    return {k: (dict(v) if isinstance(v, defaultdict) else v)
            for k, v in agg.items()}


def process_one(args):
    day, entry, worker_tmp = args
    name = entry["name"].split("/")[-1]
    partial = OUT / "partials" / day / f"{name}.pkl"
    if partial.exists():
        return day, name, "skip", 0, 0
    url = BUCKET + urllib.parse.quote(
        f"Original Network Traffic and Log data/{day}/pcap.zip")
    t0 = time.time()
    try:
        info = stream_entry(url, entry, Path(worker_tmp))
    except Exception as err:  # one bad entry must not kill the pool;
        # no partial is written, so the next resumable run retries it
        Path(worker_tmp).unlink(missing_ok=True)
        return day, name, "failed", 0, 0, f"{type(err).__name__}: {err}"
    agg = aggregate_partial(Path(worker_tmp))
    Path(worker_tmp).unlink()
    partial.parent.mkdir(parents=True, exist_ok=True)
    tmp_pkl = partial.with_suffix(".tmp")
    with open(tmp_pkl, "wb") as fh:
        pickle.dump(agg, fh, protocol=4)
    tmp_pkl.rename(partial)
    return day, name, "done", info["downloaded"], agg["total_packets"], time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--days", nargs="*", default=DAYS)
    ap.add_argument("--max-gib", type=float, default=0.0)
    ap.add_argument("--time-budget-min", type=float, default=0.0)
    ap.add_argument("--smallest-first", action="store_true")
    args = ap.parse_args()
    inv = json.loads((ROOT / "data/pcap_inventory_full.json").read_text())
    OUT.mkdir(parents=True, exist_ok=True)
    manifest_path = OUT / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    jobs = []
    for day in args.days:
        files = [f for f in inv[day]["files"]
                 if f["name"].split("/")[-1] and f["compressed"] > 0
                 and not f["name"].endswith(".lnk")]
        files.sort(key=lambda f: -f["compressed"])  # largest first: bound tail
        manifest.setdefault(day, {"entries_total": len(files),
                                  "compressed_total": sum(f["compressed"] for f in files),
                                  "entries_done": 0, "downloaded_done": 0,
                                  "packets_done": 0})
        for i, f in enumerate(files):
            jobs.append((day, f, str(OUT / f"_tmp_{day}_{f['name'].split('/')[-1]}.pcap")))
    # interleave days so partial progress covers all days evenly
    jobs.sort(key=lambda j: j[1]["compressed"] if args.smallest_first else -j[1]["compressed"])
    total_comp = sum(m["compressed_total"] for m in manifest.values())
    print(f"jobs {len(jobs)} total {total_comp/1024**3:.1f} GiB compressed", flush=True)

    import multiprocessing as mp
    t0 = time.time()
    downloaded_run = 0
    failures = []
    with mp.get_context("fork").Pool(args.workers) as pool:
        for result in pool.imap_unordered(process_one, jobs, chunksize=1):
            day, name, status, downloaded, packets = result[:5]
            if status == "failed":
                failures.append((day, name, result[5] if len(result) > 5 else ""))
                print(f"FAILED {day} {name}: {failures[-1][2]} "
                      f"({len(failures)} failures; entry left for next run)",
                      flush=True)
            if status == "done":
                downloaded_run += downloaded
                m = manifest[day]
                m["entries_done"] += 1
                m["downloaded_done"] += downloaded
                m["packets_done"] += packets
                elapsed = time.time() - t0
                rate = downloaded_run / max(elapsed, 1) / 1024**2
                done_comp = sum(x["downloaded_done"] for x in manifest.values())
                eta_h = (total_comp - done_comp) / max(downloaded_run / max(elapsed, 1), 1) / 3600
                print(f"{day} {name} {downloaded/1024**2:.0f}MiB {packets}pkts "
                      f"| run {downloaded_run/1024**3:.2f}GiB {rate:.1f}MiB/s "
                      f"overall {done_comp/total_comp:.1%} ETA {eta_h:.1f}h", flush=True)
                manifest_path.write_text(json.dumps(manifest, indent=2))
                if args.max_gib and downloaded_run >= args.max_gib * 1024**3:
                    print("max-gib reached, stopping cleanly", flush=True)
                    pool.terminate()
                    break
                if args.time_budget_min and elapsed >= args.time_budget_min * 60:
                    print("time budget reached, stopping cleanly", flush=True)
                    pool.terminate()
                    break
    manifest_path.write_text(json.dumps(manifest, indent=2))
    if failures:
        print(f"{len(failures)} entries failed and remain for the next "
              f"resumable run: {failures}", flush=True)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
