"""Tenancy + RBAC for SentinelGraph (Phase 4, ADR-0034).

Tenants own API keys. A key is `sgk_<prefix>.<secret>`; only the prefix
and SHA-256(secret) are stored, the full key is shown exactly once at
creation. Roles: viewer < operator < admin.

Modes:
- demo: no tenant store and no SENTINEL_API_TOKEN -> single local demo
  tenant with admin role, explicitly labelled. Localhost only.
- legacy: SENTINEL_API_TOKEN set, no tenant store -> that token is an
  admin key for tenant "default" (backward compatible).
- tenancy: tenant store file exists -> keys required, demo off.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import os
import secrets
import threading
import time
from dataclasses import dataclass
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent.parent
ROLES = {"viewer": 1, "operator": 2, "admin": 3}
DEFAULT_RATE_PER_MINUTE = 120
DEFAULT_DAILY_FORECAST_QUOTA = 100_000


@dataclass(frozen=True)
class Principal:
    tenant_id: str
    role: str
    key_prefix: str | None
    mode: str  # demo | legacy | tenancy

    def can(self, role: str) -> bool:
        return ROLES[self.role] >= ROLES[role]

    def public(self) -> dict:
        return {"tenant_id": self.tenant_id, "role": self.role,
                "auth_mode": self.mode,
                "demo_mode": self.mode == "demo"}


def _hash_secret(secret: str) -> str:
    return hashlib.sha256(secret.encode()).hexdigest()


class TenantStore:
    """JSON-backed tenant/key store. Writes are atomic (os.replace)."""

    def __init__(self, path: Path | None = None):
        env = os.environ.get("SENTINEL_TENANTS_FILE")
        self.path = Path(env) if env else (path or BASE_DIR / "data/tenants.json")
        self.lock = threading.Lock()
        self.data = {"tenants": {}}
        if self.path.exists():
            self.data = json.loads(self.path.read_text())
        self._quota_day: dict[str, tuple[str, int]] = {}

    @property
    def configured(self) -> bool:
        return bool(self.data.get("tenants"))

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.data, indent=2))
        os.replace(tmp, self.path)
        try:
            os.chmod(self.path, 0o600)
        except OSError:
            pass

    # -- tenant / key management (admin surface) --
    def create_tenant(self, tenant_id: str, name: str = "",
                      rate_per_minute: int = DEFAULT_RATE_PER_MINUTE,
                      daily_forecast_quota: int = DEFAULT_DAILY_FORECAST_QUOTA) -> dict:
        if not tenant_id or not all(c.isalnum() or c in "-_" for c in tenant_id):
            raise ValueError("tenant_id must be alphanumeric/-/_")
        with self.lock:
            if tenant_id in self.data["tenants"]:
                raise ValueError(f"tenant exists: {tenant_id}")
            tenant = {"id": tenant_id, "name": name or tenant_id,
                      "rate_per_minute": int(rate_per_minute),
                      "daily_forecast_quota": int(daily_forecast_quota),
                      "keys": [], "created_at": _now()}
            self.data["tenants"][tenant_id] = tenant
            self._save()
            return self._public_tenant(tenant)

    def list_tenants(self) -> list[dict]:
        return [self._public_tenant(t) for t in self.data["tenants"].values()]

    @staticmethod
    def _public_tenant(tenant: dict) -> dict:
        return {"id": tenant["id"], "name": tenant["name"],
                "rate_per_minute": tenant["rate_per_minute"],
                "daily_forecast_quota": tenant["daily_forecast_quota"],
                "created_at": tenant["created_at"],
                "keys": [{"prefix": k["prefix"], "role": k["role"],
                          "label": k.get("label", ""),
                          "created_at": k["created_at"],
                          "revoked": k.get("revoked", False)}
                         for k in tenant["keys"]]}

    def create_key(self, tenant_id: str, role: str, label: str = "") -> dict:
        if role not in ROLES:
            raise ValueError(f"role must be one of {sorted(ROLES)}")
        with self.lock:
            tenant = self.data["tenants"].get(tenant_id)
            if tenant is None:
                raise ValueError(f"unknown tenant: {tenant_id}")
            prefix = secrets.token_hex(4)
            secret = secrets.token_urlsafe(32)
            tenant["keys"].append({
                "prefix": prefix, "secret_sha256": _hash_secret(secret),
                "role": role, "label": label, "created_at": _now(),
                "revoked": False})
            self._save()
            # Shown once; only the hash is retained.
            return {"api_key": f"sgk_{prefix}.{secret}", "prefix": prefix,
                    "tenant_id": tenant_id, "role": role,
                    "note": "shown once; store it now"}

    def revoke_key(self, tenant_id: str, prefix: str) -> dict:
        with self.lock:
            tenant = self.data["tenants"].get(tenant_id)
            if tenant is None:
                raise ValueError(f"unknown tenant: {tenant_id}")
            for key in tenant["keys"]:
                if key["prefix"] == prefix:
                    key["revoked"] = True
                    self._save()
                    return {"tenant_id": tenant_id, "prefix": prefix,
                            "revoked": True}
            raise ValueError(f"unknown key prefix: {prefix}")

    # -- authentication / limits --
    def authenticate(self, authorization: str) -> Principal | None:
        token = authorization[7:] if authorization.startswith("Bearer ") else ""
        if self.configured:
            if not token.startswith("sgk_") or "." not in token:
                return None
            prefix, secret = token[4:].split(".", 1)
            digest = _hash_secret(secret)
            for tenant in self.data["tenants"].values():
                for key in tenant["keys"]:
                    if key["prefix"] == prefix and not key.get("revoked"):
                        if hmac.compare_digest(key["secret_sha256"], digest):
                            return Principal(tenant["id"], key["role"],
                                             prefix, "tenancy")
                        return None
            return None
        legacy = os.environ.get("SENTINEL_API_TOKEN", "")
        if legacy:
            if hmac.compare_digest(token, legacy):
                return Principal("default", "admin", None, "legacy")
            return None
        return Principal("demo", "admin", None, "demo")

    def limits(self, tenant_id: str) -> tuple[int, int]:
        tenant = self.data["tenants"].get(tenant_id)
        if tenant is None:
            return DEFAULT_RATE_PER_MINUTE, DEFAULT_DAILY_FORECAST_QUOTA
        return tenant["rate_per_minute"], tenant["daily_forecast_quota"]

    def consume_forecast_quota(self, tenant_id: str) -> bool:
        _, quota = self.limits(tenant_id)
        today = time.strftime("%Y-%m-%d", time.gmtime())
        with self.lock:
            day, count = self._quota_day.get(tenant_id, (today, 0))
            if day != today:
                day, count = today, 0
            if count >= quota:
                self._quota_day[tenant_id] = (day, count)
                return False
            self._quota_day[tenant_id] = (day, count + 1)
            return True


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
