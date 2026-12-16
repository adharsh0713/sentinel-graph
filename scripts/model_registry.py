"""Model registry CLI (ADR-0033).

Usage:
  python scripts/model_registry.py list
  python scripts/model_registry.py inspect <id>
  python scripts/model_registry.py verify [<id>]
  python scripts/model_registry.py gate <id>
  python scripts/model_registry.py promote <id> [--reason ...]
  python scripts/model_registry.py rollback [--reason ...]
  python scripts/model_registry.py register <entry.json>
No auto-promotion: promote runs the predeclared gate and fails closed.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.pipeline.registry import ModelRegistry, RegistryError  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["list", "inspect", "verify", "gate",
                                        "promote", "rollback", "register"])
    ap.add_argument("target", nargs="?")
    ap.add_argument("--reason", default="")
    ap.add_argument("--actor", default="cli")
    args = ap.parse_args()
    reg = ModelRegistry()
    try:
        if args.command == "list":
            print(json.dumps(
                {"champion_id": reg.data["champion_id"],
                 "previous_champion_id": reg.data.get("previous_champion_id"),
                 "entries": [{k: e.get(k) for k in
                              ("id", "version", "kind", "status", "role")}
                             for e in reg.list_entries()]}, indent=2))
        elif args.command == "inspect":
            print(json.dumps(reg.get(args.target), indent=2))
        elif args.command == "verify":
            entries = ([reg.get(args.target)] if args.target
                       else reg.list_entries())
            print(json.dumps({e["id"]: reg.verify(e) for e in entries},
                             indent=2))
        elif args.command == "gate":
            print(json.dumps(reg.promotion_gate(reg.get(args.target)),
                             indent=2))
        elif args.command == "promote":
            print(json.dumps(reg.promote(args.target, args.actor,
                                         args.reason), indent=2))
        elif args.command == "rollback":
            print(json.dumps(reg.rollback(args.actor, args.reason),
                             indent=2))
        elif args.command == "register":
            entry = json.loads(Path(args.target).read_text())
            print(json.dumps(reg.register(entry), indent=2))
    except RegistryError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
