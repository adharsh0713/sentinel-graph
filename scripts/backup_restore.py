"""Backup/restore SentinelGraph state: tenants, registry, logs, models.

Usage:
  python scripts/backup_restore.py backup [--out backups/sg-YYYYMMDD.tar.gz]
  python scripts/backup_restore.py verify <archive>
  python scripts/backup_restore.py restore <archive> [--target DIR] [--force]

Archives carry a manifest.json with per-file SHA-256. Restore refuses
path traversal and (without --force) refuses to overwrite existing files.
Retention: keep 7 daily + 4 weekly; prune manually per runbook.
Never includes raw PCAP/data downloads or TLS private keys.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import tarfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INCLUDE = ("data/tenants.json", "models/registry.json", "models/champion",
           "logs", "reports")
EXCLUDE_SUFFIXES = (".pcap", ".key", ".pem")


def _files(root: Path):
    for rel in INCLUDE:
        path = root / rel
        if path.is_file():
            yield path
        elif path.is_dir():
            for child in sorted(path.rglob("*")):
                if child.is_file() and child.suffix not in EXCLUDE_SUFFIXES:
                    yield child


def backup(root: Path = ROOT, out: Path | None = None) -> Path:
    out = out or root / "backups" / time.strftime(
        "sentinelgraph-%Y%m%dT%H%M%SZ.tar.gz", time.gmtime())
    out.parent.mkdir(parents=True, exist_ok=True)
    manifest = {"created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ",
                                             time.gmtime()),
                "files": {}}
    members = list(_files(root))
    for path in members:
        manifest["files"][str(path.relative_to(root))] = hashlib.sha256(
            path.read_bytes()).hexdigest()
    with tarfile.open(out, "w:gz") as tar:
        for path in members:
            tar.add(path, arcname=str(path.relative_to(root)))
        blob = json.dumps(manifest, indent=2).encode()
        info = tarfile.TarInfo("manifest.json")
        info.size = len(blob)
        tar.addfile(info, io.BytesIO(blob))
    return out


def _read_manifest(tar: tarfile.TarFile) -> dict:
    member = tar.extractfile("manifest.json")
    if member is None:
        raise ValueError("archive has no manifest.json")
    return json.loads(member.read())


def verify(archive: Path) -> dict:
    problems = []
    with tarfile.open(archive, "r:gz") as tar:
        manifest = _read_manifest(tar)
        for rel, digest in manifest["files"].items():
            member = tar.extractfile(rel)
            if member is None:
                problems.append(f"missing {rel}")
            elif hashlib.sha256(member.read()).hexdigest() != digest:
                problems.append(f"hash mismatch {rel}")
    return {"ok": not problems, "problems": problems,
            "files": len(manifest["files"]),
            "created_utc": manifest.get("created_utc")}


def restore(archive: Path, target: Path = ROOT, force: bool = False) -> dict:
    check = verify(archive)
    if not check["ok"]:
        raise ValueError(f"refusing restore, verify failed: {check}")
    target = target.resolve()
    restored = []
    with tarfile.open(archive, "r:gz") as tar:
        manifest = _read_manifest(tar)
        for rel in manifest["files"]:
            dest = (target / rel).resolve()
            if target not in dest.parents and dest != target:
                raise ValueError(f"path traversal in archive: {rel}")
            if dest.exists() and not force:
                raise FileExistsError(
                    f"{dest} exists; pass --force to overwrite")
            dest.parent.mkdir(parents=True, exist_ok=True)
            member = tar.extractfile(rel)
            dest.write_bytes(member.read())
            restored.append(rel)
    return {"restored": restored, "target": str(target)}


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("backup"); b.add_argument("--out")
    v = sub.add_parser("verify"); v.add_argument("archive")
    r = sub.add_parser("restore"); r.add_argument("archive")
    r.add_argument("--target", default=str(ROOT))
    r.add_argument("--force", action="store_true")
    args = ap.parse_args()
    if args.cmd == "backup":
        print(backup(out=Path(args.out) if args.out else None))
    elif args.cmd == "verify":
        print(json.dumps(verify(Path(args.archive)), indent=2))
    else:
        print(json.dumps(restore(Path(args.archive), Path(args.target),
                                 args.force), indent=2))


if __name__ == "__main__":
    main()
