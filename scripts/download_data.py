"""Download the 10 processed CSE-CIC-IDS2018 day files (stdlib only).

Source: official UNB/CIC public AWS bucket `cse-cic-ids2018`
(https://www.unb.ca/cic/datasets/ids-2018.html), prefix
"Processed Traffic Data for ML Algorithms/".

Resumable: re-running continues partial files via HTTP Range and skips
files already at their verified size. Total download is 6.41 GiB,
of which 20 Feb alone is 3.8 GiB. Note the official 20 Feb filename is
misspelled "Thuesday-..."; it is saved locally under the correct
"Tuesday-..." name used by config/pipeline.yaml.

Usage:  python scripts/download_data.py [--dest data/raw/CIC-IDS2018]
"""
from __future__ import annotations

import argparse
import sys
import urllib.parse
import urllib.request
from pathlib import Path

BASE = ("https://cse-cic-ids2018.s3.amazonaws.com/"
        "Processed%20Traffic%20Data%20for%20ML%20Algorithms/")

# official filename -> (local filename, exact size in bytes from bucket listing)
FILES = {
    "Wednesday-14-02-2018_TrafficForML_CICFlowMeter.csv": ("Wednesday-14-02-2018_TrafficForML_CICFlowMeter.csv", 358223333),
    "Thursday-15-02-2018_TrafficForML_CICFlowMeter.csv": ("Thursday-15-02-2018_TrafficForML_CICFlowMeter.csv", 375945899),
    "Friday-16-02-2018_TrafficForML_CICFlowMeter.csv": ("Friday-16-02-2018_TrafficForML_CICFlowMeter.csv", 333723605),
    "Thuesday-20-02-2018_TrafficForML_CICFlowMeter.csv": ("Tuesday-20-02-2018_TrafficForML_CICFlowMeter.csv", 4054925350),
    "Wednesday-21-02-2018_TrafficForML_CICFlowMeter.csv": ("Wednesday-21-02-2018_TrafficForML_CICFlowMeter.csv", 328893673),
    "Thursday-22-02-2018_TrafficForML_CICFlowMeter.csv": ("Thursday-22-02-2018_TrafficForML_CICFlowMeter.csv", 382636202),
    "Friday-23-02-2018_TrafficForML_CICFlowMeter.csv": ("Friday-23-02-2018_TrafficForML_CICFlowMeter.csv", 382840456),
    "Wednesday-28-02-2018_TrafficForML_CICFlowMeter.csv": ("Wednesday-28-02-2018_TrafficForML_CICFlowMeter.csv", 209249758),
    "Thursday-01-03-2018_TrafficForML_CICFlowMeter.csv": ("Thursday-01-03-2018_TrafficForML_CICFlowMeter.csv", 107842858),
    "Friday-02-03-2018_TrafficForML_CICFlowMeter.csv": ("Friday-02-03-2018_TrafficForML_CICFlowMeter.csv", 352368373),
}


def download(official: str, local: Path, size: int) -> bool:
    have = local.stat().st_size if local.exists() else 0
    if have == size:
        print(f"OK      {local.name} ({size/1024**2:.1f} MiB, already complete)")
        return True
    if have > size:
        print(f"ERROR   {local.name} is larger than expected ({have} > {size}); delete and re-run")
        return False
    url = BASE + urllib.parse.quote(official)
    req = urllib.request.Request(url, headers={"Range": f"bytes={have}-"} if have else {})
    mode = "ab" if have else "wb"
    print(f"GET     {local.name} ({size/1024**2:.1f} MiB, resuming at {have/1024**2:.1f} MiB)")
    with urllib.request.urlopen(req) as resp, open(local, mode) as fh:
        if have and resp.status != 206:
            print("ERROR   server did not honour Range resume; delete partial file and re-run")
            return False
        while True:
            block = resp.read(1024 * 1024)
            if not block:
                break
            fh.write(block)
    got = local.stat().st_size
    ok = got == size
    print(f"{'OK     ' if ok else 'ERROR  '} {local.name} ({got}/{size} bytes)")
    return ok


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dest", default="data/raw/CIC-IDS2018")
    args = ap.parse_args()
    dest = Path(args.dest)
    dest.mkdir(parents=True, exist_ok=True)
    results = [download(off, dest / local, size) for off, (local, size) in FILES.items()]
    print(f"\n{sum(results)}/{len(results)} files verified in {dest}")
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
