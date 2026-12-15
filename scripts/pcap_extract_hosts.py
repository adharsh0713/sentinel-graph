"""Range-extract selected per-host PCAP entries from official pcap.zip archives.

Selection (ADR-0017): all UCAP172.31.69.* server-subnet host captures plus the
15 cheapest host captures common to all selected days, for train
14/15/16 Feb, validation 22/23 Feb, test 28 Feb/1/2 Mar. Tuesday-20 (RAR)
and Wednesday-21 (2.2 GiB UCAP subset) excluded. Never downloads a full
archive; each entry fetched by HTTP Range and CRC/size verified.
Output: data/pcap_hosts/<day>/ (gitignored) + reports/pcap_extraction_manifest.json
"""
from __future__ import annotations
import hashlib, json, struct, urllib.parse, urllib.request, zlib
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BUCKET = "https://cse-cic-ids2018.s3.amazonaws.com/"
DAYS = ["Wednesday-14-02-2018", "Thursday-15-02-2018", "Friday-16-02-2018",
        "Thursday-22-02-2018", "Friday-23-02-2018",
        "Wednesday-28-02-2018", "Thursday-01-03-2018", "Friday-02-03-2018"]
CAP_BYTES = 10 * 1024**3


def fetch_range(url: str, start: int, end: int) -> bytes:
    req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}"})
    with urllib.request.urlopen(req, timeout=300) as r:
        return r.read()


def main() -> None:
    inv = json.loads((ROOT / "data/pcap_inventory_full.json").read_text())
    # cheapest common non-UCAP hosts
    totals: dict[str, dict[str, int]] = defaultdict(dict)
    for day in DAYS:
        for f in inv[day]["files"]:
            name = f["name"].split("/")[-1]
            if name and "UCAP" not in name and not name.endswith(".lnk"):
                totals[name][day] = f["compressed"]
    common = sorted((sum(v.values()), k) for k, v in totals.items() if len(v) == len(DAYS))
    extra_hosts = {k for _, k in common[:15]}

    manifest, downloaded = [], 0
    for day in DAYS:
        key = f"Original Network Traffic and Log data/{day}/pcap.zip"
        url = BUCKET + urllib.parse.quote(key)
        out_dir = ROOT / "data/pcap_hosts" / day
        out_dir.mkdir(parents=True, exist_ok=True)
        for f in inv[day]["files"]:
            name = f["name"].split("/")[-1]
            if not name or not ("UCAP172.31.69." in name or name in extra_hosts):
                continue
            if f["compressed"] == 0:
                continue
            out = out_dir / (name if name.endswith(".pcap") else name + ".pcap")
            entry = {"day": day, "entry": f["name"], "file": str(out.relative_to(ROOT)),
                     "compressed": f["compressed"], "uncompressed": f["uncompressed"],
                     "crc32": f["crc32"]}
            if out.exists() and out.stat().st_size == f["uncompressed"]:
                entry["status"] = "already_present"
                manifest.append(entry)
                continue
            if downloaded + f["compressed"] > CAP_BYTES:
                entry["status"] = "skipped_cap"
                manifest.append(entry)
                continue
            off = f["local_header_offset"]
            header = fetch_range(url, off, off + 29)
            assert header[:4] == b"PK\x03\x04", (day, name)
            nlen, elen = struct.unpack_from("<HH", header, 26)
            data_start = off + 30 + nlen + elen
            total = f["compressed"]
            # stream: range response -> zlib -> file (bounded memory; the
            # largest entry decompresses to 4.1 GiB and OOMs if buffered)
            req = urllib.request.Request(
                url, headers={"Range": f"bytes={data_start}-{data_start + total - 1}"})
            decomp = zlib.decompressobj(-15) if f["method"] == 8 else None
            crc, written, sha = 0, 0, hashlib.sha256()
            with urllib.request.urlopen(req, timeout=300) as resp, open(out, "wb") as fh:
                while True:
                    chunk = resp.read(1 << 20)
                    if not chunk:
                        break
                    downloaded += len(chunk)
                    raw_chunk = decomp.decompress(chunk) if decomp else chunk
                    if raw_chunk:
                        fh.write(raw_chunk)
                        crc = zlib.crc32(raw_chunk, crc)
                        sha.update(raw_chunk)
                        written += len(raw_chunk)
                if decomp:
                    tail = decomp.flush()
                    if tail:
                        fh.write(tail); crc = zlib.crc32(tail, crc)
                        sha.update(tail); written += len(tail)
            assert written == f["uncompressed"], (day, name, written)
            assert crc & 0xFFFFFFFF == f["crc32"], (day, name, "crc")
            entry["status"] = "extracted"
            entry["sha256"] = sha.hexdigest()
            manifest.append(entry)
            print(day, name, round(f["compressed"] / 1024**2, 2), "MiB ok")
    report = {"selection": "UCAP172.31.69.* + 15 cheapest common hosts",
              "extra_hosts": sorted(extra_hosts), "days": DAYS,
              "downloaded_bytes_this_run": downloaded,
              "total_compressed_selected": sum(m["compressed"] for m in manifest),
              "entries": manifest}
    (ROOT / "reports/pcap_extraction_manifest.json").write_text(json.dumps(report, indent=2))
    print("downloaded GiB", round(downloaded / 1024**3, 3),
          "selected total GiB", round(report["total_compressed_selected"] / 1024**3, 3),
          "entries", len(manifest))


if __name__ == "__main__":
    main()
