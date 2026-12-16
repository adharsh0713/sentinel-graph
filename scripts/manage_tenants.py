"""Tenant/key administration CLI (Phase 4). Keys shown once.

Usage:
  python scripts/manage_tenants.py create-tenant acme --name "Acme SOC"
  python scripts/manage_tenants.py create-key acme admin --label owner
  python scripts/manage_tenants.py list
  python scripts/manage_tenants.py revoke acme <prefix>
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.api.auth import TenantStore  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("create-tenant")
    t.add_argument("tenant_id")
    t.add_argument("--name", default="")
    t.add_argument("--rate-per-minute", type=int, default=120)
    t.add_argument("--daily-forecast-quota", type=int, default=100000)
    k = sub.add_parser("create-key")
    k.add_argument("tenant_id")
    k.add_argument("role", choices=["admin", "operator", "viewer"])
    k.add_argument("--label", default="")
    sub.add_parser("list")
    r = sub.add_parser("revoke")
    r.add_argument("tenant_id")
    r.add_argument("prefix")
    args = ap.parse_args()
    store = TenantStore()
    try:
        if args.cmd == "create-tenant":
            out = store.create_tenant(args.tenant_id, args.name,
                                      args.rate_per_minute,
                                      args.daily_forecast_quota)
        elif args.cmd == "create-key":
            out = store.create_key(args.tenant_id, args.role, args.label)
        elif args.cmd == "list":
            out = {"tenants": store.list_tenants()}
        else:
            out = store.revoke_key(args.tenant_id, args.prefix)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(1)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
