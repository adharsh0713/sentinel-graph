"""Inventory pcap.zip entries per day via HTTP Range (central directory only).

Never downloads the full archive. Writes reports/pcap_inventory.json.
"""
from __future__ import annotations
import json, struct, sys, urllib.parse, urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BUCKET = "https://cse-cic-ids2018.s3.amazonaws.com/"
DAYS = ["Friday-16-02-2018", "Friday-23-02-2018", "Friday-02-03-2018",
        "Wednesday-28-02-2018", "Thursday-01-03-2018"]


def fetch_range(url: str, start: int, end: int) -> bytes:
    req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return r.read()


def head_size(url: str) -> int:
    req = urllib.request.Request(url, method="HEAD")
    with urllib.request.urlopen(req, timeout=60) as r:
        return int(r.headers["Content-Length"])


def inventory(day: str) -> dict:
    key = f"Original Network Traffic and Log data/{day}/pcap.zip"
    url = BUCKET + urllib.parse.quote(key)
    size = head_size(url)
    tail_len = min(size, 1 << 20)
    tail = fetch_range(url, size - tail_len, size - 1)
    # End of central directory (zip64 locator may precede)
    eocd = tail.rfind(b"PK\x05\x06")
    if eocd < 0:
        return {"day": day, "zip_bytes": size, "error": "no EOCD in tail (RAR?)"}
    entries = struct.unpack_from("<H", tail, eocd + 10)[0]
    cd_size, cd_offset = struct.unpack_from("<II", tail, eocd + 12)
    if entries == 0xFFFF or cd_offset == 0xFFFFFFFF:  # zip64
        loc = tail.rfind(b"PK\x06\x07")
        z64_off = struct.unpack_from("<Q", tail, loc + 8)[0]
        z64 = fetch_range(url, z64_off, z64_off + 55)
        entries = struct.unpack_from("<Q", z64, 32)[0]
        cd_size, cd_offset = struct.unpack_from("<QQ", z64, 40)
    cd = fetch_range(url, cd_offset, cd_offset + cd_size - 1)
    files, pos = [], 0
    while pos < len(cd):
        if cd[pos:pos + 4] != b"PK\x01\x02":
            break
        method = struct.unpack_from("<H", cd, pos + 10)[0]
        crc, comp, uncomp = struct.unpack_from("<III", cd, pos + 16)
        nlen, elen, clen = struct.unpack_from("<HHH", cd, pos + 28)
        local_off = struct.unpack_from("<I", cd, pos + 42)[0]
        name = cd[pos + 46:pos + 46 + nlen].decode("utf-8", "replace")
        extra = cd[pos + 46 + nlen:pos + 46 + nlen + elen]
        # zip64 extra field 0x0001: uncomp, comp, local_off in order if 0xFFFFFFFF
        epos = 0
        while epos + 4 <= len(extra):
            tag, sz = struct.unpack_from("<HH", extra, epos)
            if tag == 0x0001:
                vals = struct.unpack_from(f"<{sz // 8}Q", extra, epos + 4)
                idx = 0
                if uncomp == 0xFFFFFFFF: uncomp = vals[idx]; idx += 1
                if comp == 0xFFFFFFFF: comp = vals[idx]; idx += 1
                if local_off == 0xFFFFFFFF: local_off = vals[idx]; idx += 1
            epos += 4 + sz
        files.append({"name": name, "method": method, "crc32": crc,
                      "compressed": comp, "uncompressed": uncomp,
                      "local_header_offset": local_off})
        pos += 46 + nlen + elen + clen
    files.sort(key=lambda f: f["compressed"])
    return {"day": day, "zip_bytes": size, "entries": len(files),
            "total_compressed": sum(f["compressed"] for f in files),
            "total_uncompressed": sum(f["uncompressed"] for f in files),
            "smallest": files[:5], "largest": files[-5:],
            "under_10mb": sum(1 for f in files if f["compressed"] < 10_000_000),
            "under_50mb_bytes": sum(f["compressed"] for f in files if f["compressed"] < 50_000_000),
            "files": files}


def main() -> None:
    days = sys.argv[1:] or DAYS
    full_path = ROOT / "data/pcap_inventory_full.json"
    out = json.loads(full_path.read_text()) if full_path.exists() else {}
    for day in days:
        inv = inventory(day)
        out[day] = inv
        print(day, "zip GiB", round(inv["zip_bytes"] / 1024**3, 2),
              "entries", inv.get("entries"), "under10MB", inv.get("under_10mb"),
              "under50MB total MiB", round(inv.get("under_50mb_bytes", 0) / 1024**2))
    full_path.parent.mkdir(exist_ok=True)
    full_path.write_text(json.dumps(out, indent=2))
    summary = {d: {k: v for k, v in inv.items() if k != "files"} for d, inv in out.items()}
    (ROOT / "reports/pcap_inventory.json").write_text(json.dumps(summary, indent=2))
    print("wrote reports/pcap_inventory.json (summary) + data/pcap_inventory_full.json")


if __name__ == "__main__":
    main()
