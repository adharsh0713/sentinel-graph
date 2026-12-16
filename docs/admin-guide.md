# SentinelGraph admin guide

Model lifecycle, backup/restore, monitoring, upgrades, and incidents.
Day-to-day operation is the [operator guide](operator-guide.md);
deployment packaging is [deployment.md](deployment.md). Nothing here
changes the evidence limits: sustained-risk forecasting only (0/5 test
onsets, no early-warning claim), no cross-dataset generalisation,
MITRE candidate + abstention, degraded mode labelled, and thresholds
from a validation alert-budget policy (FPR ≤ 5% on validation, not a
guarantee). A model change does not waive any of that — the promotion
gate exists to keep it that way.

## Model registry

`models/registry.json` (schema v1) versions every model: artifact paths
+ SHA-256, feature contract, thresholds, metrics, caveats, training
provenance, and status (`champion` | `shadow` | `candidate` |
`retired`). Integrity (existence + hash) is verified on inspect, shadow
load, promotion, rollback, and champion reload.

Current entries (verify before quoting — the registry is the source of
truth): champion `sentinelnet-ens5-v1` (SentinelNet 5-seed ensemble,
ADR-0031), previous champion / rollback `lstm10-rollback`, shadow
`gru10-challenger`, candidate `lstm30-challenger` (30-step contract,
not servable on 10-step traffic), retired `gnn-subset` (gate not
passed), and a TCN-10 benchmark record with no retained checkpoint
(integrity honestly fails).

```bash
python scripts/model_registry.py list
python scripts/model_registry.py inspect sentinelnet-ens5-v1
python scripts/model_registry.py verify            # all entries
python scripts/model_registry.py verify gru10-challenger
python scripts/model_registry.py gate gru10-challenger
```

The same surface exists over the API: `GET /registry`,
`GET /registry/<id>` (viewer+; includes integrity and gate result),
`POST /registry/promote|rollback|register` (admin only).

## Shadow scoring

A challenger can score live traffic in parallel without affecting
forecasts or alerts — ever. Shadow failures are isolated: load or
scoring errors never reach the response.

```bash
# at startup
SENTINEL_SHADOW_MODEL=gru10-challenger SENTINEL_SHADOW_SAMPLE_RATE=1.0 \
  python -m src.api.server 8080
```

Or at runtime (operator+): `POST /shadow/config` with
`{"model_id": "gru10-challenger", "sample_rate": 0.5}` (omit/null
`model_id` to disable); `GET /shadow/status` shows enabled state, load
error, counters, and mean absolute 30s risk delta. Contract-incompatible
entries (e.g. LSTM-30's 30-step contract, GNN graph input) load as
disabled with the reason surfaced — that is expected, not an error to
force past.

Every sampled comparison (risk delta, alert agreement, latency) is
logged to `logs/shadow_comparison.jsonl`. This log is global across
tenants and contains model outputs only, no raw traffic; treat it as
admin-visible metadata. Shadow agreement is also summarised in
`/ops/metrics` (alert rule below).

## Promotion gate

Promotion is **never automatic** and always an owner decision. The gate
was predeclared in ADR-0033 before any Phase-3 evaluation; a candidate
must pass all of:

1. Integrity ok (artifacts exist, hashes match).
2. Servable kind.
3. Contract compatible with serving: 10 × 30s states, 24 aggregate
   features, horizons 30/60/120/300.
4. Metrics present.
5. Mean test F1 ≥ champion.
6. Quiet-day h1 F1 ≥ champion.
7. Onsets reported (reported — not necessarily caught; hiding the onset
   number fails the gate, a 0/5 does not).

Check first, then promote with a reason:

```bash
python scripts/model_registry.py gate <candidate-id>
python scripts/model_registry.py promote <candidate-id> \
  --actor <you> --reason "<ADR / decision reference>"
```

or `POST /registry/promote` with `{"model_id": "...", "reason": "..."}`
(admin; actor is derived from your key's tenant/role, never the body).
A failed gate rejects the promotion and audit-logs the rejection with
the failing checks. Current challengers fail the gate (GRU-10: F1 and
quiet-day below champion) — verified, not assumed.

Registering a new candidate: `python scripts/model_registry.py register
<entry.json>` (or `POST /registry/register`, admin). Entries need `id`,
`version`, `kind`, `contract`, `metrics`; artifact hashes are computed
if omitted. Register cannot create a champion — candidates enter as
`candidate`, run in shadow, and promote only through the gate. A
champion change also requires a new ADR, a manifest version bump, and a
rollback test (ADR-0031).

**CLI vs running server:** the CLI edits the registry file; a running
server keeps serving the engine it loaded until restarted. API
promote/rollback reloads the serving engine in-process. Prefer the API
for live switches, or restart after a CLI switch and confirm
`/health/ready` shows the new `model_version`.

## Rollback

Two tested paths:

```bash
# one audited switch back to the previous champion
curl -s -X POST https://<host>/registry/rollback \
  -H "Authorization: Bearer <admin-key>" -H "Content-Type: application/json" \
  -d '{"reason": "<why>"}'
# or: python scripts/model_registry.py rollback --reason "<why>"  (+ restart)
```

Rollback checks integrity + servability only; the beat-the-champion
gate is intentionally not applied, because rolling back to a known-good
model must not be blocked by the gate that promoted its replacement.
The registry swap is atomic, and every promote/reject/rollback/register
is audit-logged to `logs/model_switch_audit.jsonl`.

Emergency env rollback: restart with `SENTINEL_MODEL=lstm` to serve the
retained LSTM-10 (`models/multi_horizon/model.pt`) regardless of the
registry. Know its limits before you need it: aggregate-only, and its
corrected-protocol seed-42 F1 (0.253) was the worst of five seeds. It is
a continuity measure, not an equivalent model.

## Backup and restore

```bash
python scripts/backup_restore.py backup                 # backups/*.tar.gz
python scripts/backup_restore.py backup --out /path/to/sg-backup.tar.gz
python scripts/backup_restore.py verify <archive>       # SHA-256 manifest
python scripts/backup_restore.py restore <archive> --target DIR [--force]
```

Covered: tenant store, registry, champion artifacts, logs, reports.
**Excluded by design:** raw data/PCAPs and TLS private keys (`.pem` /
`.key` never enter the archive) — back keys up through your secret
store, and treat a backup as sensitive anyway (it contains key hashes
and audit logs). Restore verifies hashes first, refuses path traversal,
and refuses to overwrite existing files without `--force`; restore into
a scratch directory and diff before restoring over a live tree.

Retention policy: 7 daily + 4 weekly, one copy off-host, pruned
manually. Run a restore drill quarterly and after any registry format
change (a local drill was verified in Phase 5; that does not substitute
for yours).

## Monitoring and alert rules

- `GET /health/live` — liveness (process up).
- `GET /health/ready` — readiness: model loaded, `model_version`, auth
  mode, TLS. 503 when not ready.
- `GET /ops/metrics` (viewer+) — requests by endpoint/status/tenant,
  latency buckets, forecast alert/degraded rates, 30s risk distribution,
  shadow agreement, live session lag/status, model version, uptime.
  Counters are in-process and reset on restart; the audit JSONL is the
  durable record.
- Structured JSON logs to stderr (startup, config errors, request
  errors); per-tenant forecast audit under `logs/<tenant_id>/`.

Alert rules are computed in `/ops/metrics.active_alert_rules`, each
with a minimum-sample guard so small numbers do not page you:

| Signal | Rule | Response |
|---|---|---|
| 5xx error rate | > 5% (n ≥ 20 requests) | **Page.** Check JSON logs; readiness next. |
| Readiness red | `/health/ready` 503 | **Page.** Model failed to load or integrity failed. |
| Degraded rate | > 50% (n ≥ 20 forecasts) | Ticket. Host stream missing — ingestion fault, forecasts are aggregate-only. |
| Alert-rate drift | > 0.25 from the 0.20 reference (n ≥ 50 forecasts) | Ticket. Regime shift: investigate before trusting thresholds; do not re-tune on live labels without a declared protocol. |
| Shadow agreement | < 80% (n ≥ 20 comparisons) | Ticket. Challenger and champion disagree on alerts; review before any promotion discussion. |

Wire these to your paging/ticketing of choice — the service exposes the
signals; routing is an owner decision, as are target host, domain +
certificate, first tenants, and backup destination. **No external
deployment has been performed**; go-live needs those decisions first
(ADR-0035).

## Upgrade

1. Back up (above) and verify the archive.
2. Pull/build the new image (`docker compose build`) or update the
   systemd install; keep the previous image tag for rollback.
3. `docker compose up -d`, then check `/health/ready` (model version,
   auth mode, TLS) and `/ops/metrics` (error/degraded/alert rates sane).
4. If the upgrade carries a new champion candidate, register it, shadow
   it against live traffic, and promote only through the gate with an
   owner decision. Never let an upgrade silently change the champion.
5. Confirm a forecast end to end (console or `POST /forecast`) and that
   `model.degraded` matches the expected source configuration.

Model-only rollback is the registry rollback or `SENTINEL_MODEL=lstm`
above; full rollback is the previous image tag plus, if state changed,
a verified restore.

## Incident playbook

- **Readiness red / server refuses to start.** Production mode fails
  closed: read the `startup_config_error` JSON lines (missing tenants,
  TLS not configured, legacy token present). If the model will not load,
  run `python scripts/model_registry.py verify` — an integrity failure
  means artifacts on disk do not match the registry; restore from
  backup rather than editing hashes to match.
- **Degraded spike.** Host stream stopped arriving. Check the capture
  bridge / Zeek pipeline, `/live/status` counters (`dropped_late`,
  evictions, window fill), and whether `host_scope_cidrs` still matches
  the network. Forecasts continue aggregate-only and labelled; tell
  analysts the claim is weaker until fixed.
- **Alert-rate drift.** Treat as regime shift first (new traffic mix,
  capture change, real attack), not a threshold bug. Do not retune
  thresholds on live labels without a declared protocol; that is how
  the alert budget quietly becomes meaningless. Corroborate with
  IDS/SIEM and check `current_state_summary` against your telemetry.
- **Auth failures / suspected key leak.** `revoke` the prefix
  immediately (CLI or `POST /admin/keys/revoke`), issue a replacement,
  and review `logs/<tenant_id>/` audit entries for the exposure window.
  Keys are hashed at rest and shown once, so a leak is a client-side
  storage problem to fix at the source.
- **Shadow disagreement or load error.** Shadow never affects forecasts,
  so this is not user-facing. Check `GET /shadow/status` `load_error`
  (contract-incompatible entries are disabled by design) and
  `logs/shadow_comparison.jsonl` before drawing conclusions.
- **Bad promotion.** Registry rollback (above), confirm
  `/health/ready` model version, and keep the audit trail intact —
  `logs/model_switch_audit.jsonl` is the record of who switched what,
  when, and why.
