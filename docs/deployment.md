# Deployment notes (Phase 4)

No deployment is performed by this repo; this is the operator runbook.

## Modes
- **Demo** (default, no tenants, no token): auth disabled, labelled
  `DEMO MODE` in console and `/health`. Localhost only.
- **Legacy**: `SENTINEL_API_TOKEN=<secret>` — single admin token,
  tenant `default`.
- **Tenancy** (production): create tenants/keys, demo turns off.

```bash
python scripts/manage_tenants.py create-tenant acme --name "Acme SOC"
python scripts/manage_tenants.py create-key acme admin --label owner   # shown once
python scripts/manage_tenants.py create-key acme operator
python scripts/manage_tenants.py create-key acme viewer
```
Store file `data/tenants.json` (0600, gitignored; override with
`SENTINEL_TENANTS_FILE`). Only SHA-256 hashes of key secrets are stored.

## TLS
Option A — terminate in-process:
```bash
bash scripts/gen_dev_cert.sh            # dev only, self-signed
SENTINEL_TLS_CERT=data/tls/cert.pem SENTINEL_TLS_KEY=data/tls/key.pem \
  python -m src.api.server 8443
```
Option B — reverse proxy (recommended in production): run the app on
localhost HTTP, terminate TLS at nginx/Caddy with a real certificate,
forward `Authorization` unchanged, set `X-Forwarded-For` only from the
trusted proxy. HSTS is emitted when in-process TLS is on; the proxy
should add it otherwise. Plain HTTP on a non-localhost bind prints a
startup warning and is demo-only.

## Roles
viewer: read + forecast. operator: + live sessions/ingest, shadow
config. admin: + tenants/keys, registry promote/rollback/register.
Per-tenant rate limit and daily forecast quota are set at tenant
creation. Audit logs are per-tenant under `logs/<tenant_id>/`.
