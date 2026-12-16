# ADR-0034: RBAC, TLS, multi-tenancy (Phase 4)

Date: 2026-12-16
Status: Accepted (owner approved Phase 4; no actual deployment)

## Decision
- Tenants own API keys `sgk_<prefix>.<secret>`; only prefix +
  SHA-256(secret) stored (`data/tenants.json`, 0600, gitignored,
  atomic writes), full key shown once at creation. Revocation by
  prefix. CLI `scripts/manage_tenants.py`, admin API `/admin/*`.
- Roles viewer < operator < admin, enforced per endpoint:
  viewer = read/forecast/replay/live-status; operator = + live
  start/stop/ingest/replay, shadow config; admin = + tenants/keys,
  registry promote/rollback/register. 401 unauthenticated,
  403 wrong role. Promotion actor is derived from the principal,
  never from the request body.
- Isolation: live sessions are per-tenant (a tenant cannot see or
  touch another's session); forecast audit logs per tenant under
  `logs/<tenant_id>/`; per-tenant rate limit + daily forecast quota.
  Registry/champion/shadow are global (one champion for all tenants);
  registry writes are admin-only.
- Modes: tenancy when a tenant store exists; legacy single
  `SENTINEL_API_TOKEN` (admin, tenant `default`) for backward
  compatibility; otherwise explicit local demo mode, labelled in
  `/health`, startup warning, and console chip. Demo is localhost
  only and never silent.
- TLS: in-process HTTPS via `SENTINEL_TLS_CERT/SENTINEL_TLS_KEY`
  (TLS ≥1.2, HSTS + nosniff/frame/referrer headers), self-signed dev
  cert script, reverse-proxy notes in `docs/deployment.md`. Plain
  HTTP beyond localhost warns at startup.
- Console: API-key entry (localStorage, sent as Bearer), tenant/role
  chip, demo-mode warning chip, operator actions disabled for
  viewers with reason.

## Threat model notes
- Key leakage: hashed at rest, shown once, revocable; prefix allows
  lookup without storing the secret. No real credentials in repo.
- Cross-tenant: session/audit/quota keyed by authenticated tenant id
  only; no tenant id is accepted from request bodies for scoping.
- Privilege escalation: role checked server-side on every endpoint;
  UI disabling is cosmetic. Actor spoofing closed (principal-derived).
- Residual: stdlib server (no framework hardening), in-memory quota/
  rate state resets on restart, tenant store is a single JSON file
  (fine for single-instance; Phase 5 deployment decides the store),
  shadow comparison log is global (admin-visible metadata only, no
  raw traffic). Capture privileges/mirror port remain deployment-side.

## Consequences
Phase 5 (deployment/monitoring) can ship a multi-tenant instance
behind TLS with per-tenant keys. Full-coverage challenger still
enters via register → shadow → gate → owner decision.
