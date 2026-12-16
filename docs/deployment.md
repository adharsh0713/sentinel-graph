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

## Production package (Phase 5, ADR-0035)

No external deployment has been performed. Go-live needs owner
decisions: target host, domain + certificate, first tenant(s)/keys.

### Docker
```bash
cp deploy/.env.example .env   # edit; never commit
# provision tenants into the data volume before first prod start, or
# start once in demo on localhost only to create them via CLI volume
docker compose build
docker compose up -d app            # localhost:8080, behind-proxy mode
docker compose --profile tls up -d  # + Caddy (needs deploy/Caddyfile)
```
Image: non-root (uid 10001), pinned lockfile + CPU torch, healthcheck
on `/health/live`, read-only rootfs in compose, volumes for
data/logs/models. `SENTINEL_ENV=production` is fail-closed: tenant keys
and TLS (in-process cert/key or `SENTINEL_BEHIND_TLS_PROXY=1`) required;
legacy token refused.

### systemd alternative
`deploy/sentinelgraph.service` + `/etc/sentinelgraph/sentinelgraph.env`
(from `deploy/.env.example`), dedicated `sentinelgraph` user, hardened
unit (NoNewPrivileges, ProtectSystem=strict).

### Monitoring
- `GET /health/live` liveness, `GET /health/ready` readiness
  (model loaded, auth mode, TLS), `GET /ops/metrics` (viewer+):
  request counts by endpoint/status/tenant, latency buckets,
  forecast alert/degraded rates, 30s risk distribution, shadow
  agreement, live session lag/status, model version, uptime.
- Structured JSON logs to stderr (startup, config errors, request
  errors); audit JSONL per tenant under `logs/<tenant>/`.
- Alert rules (signals in `/ops/metrics.active_alert_rules`):
  5xx error rate >5% (n>=20); degraded rate >50% (n>=20 forecasts —
  host stream missing); alert-rate drift >0.25 vs 0.20 reference
  (n>=50 — regime shift, investigate before trusting thresholds);
  shadow alert agreement <80% (n>=20). Page on 5xx + readiness;
  ticket on drift/degraded/shadow. Console Models view shows the
  operations panel.

### Backup / restore
```bash
python scripts/backup_restore.py backup            # backups/*.tar.gz
python scripts/backup_restore.py verify <archive>  # SHA-256 manifest
python scripts/backup_restore.py restore <archive> --target DIR [--force]
```
Covers tenants, registry, champion, logs, reports; excludes raw data
and TLS keys (back keys up via your secret store). Retention: 7 daily
+ 4 weekly, one copy off-host. Restore drill verified locally
(Phase 5); repeat quarterly and after registry format changes.

### Upgrade / rollback / incident
Upgrade: backup, pull/build new image, `docker compose up -d`,
check `/health/ready` + `/ops/metrics`, shadow the new champion
before promotion (ADR-0033 gate). Rollback: previous image tag, or
registry rollback / `SENTINEL_MODEL=lstm` for model-only rollback.
Incident: readiness red -> check JSON logs + champion integrity
(`scripts/model_registry.py verify`); degraded spike -> host stream
ingestion; alert drift -> regime shift, do not retune thresholds on
live labels without a declared protocol; auth failures -> key
revocation/rotation via admin API.
