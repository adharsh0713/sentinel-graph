# SentinelGraph operator guide

For the person running the service day to day: tenants and keys, roles,
live ingestion, host scope, and TLS. Model lifecycle, backup, and
monitoring live in the [admin guide](admin-guide.md); the deployment
package itself is in [deployment.md](deployment.md).

Reminder of what you are operating: a **sustained-risk forecaster**
(0/5 test onsets caught — not proven early warning), whose thresholds
come from a validation alert-budget policy (FPR ≤ 5% on validation, not
a guarantee on your traffic), and whose operating point does not
transfer to a new network without local labelled data (ADR-0029).

## Auth modes

Exactly one mode is active, reported as `auth_mode` by `GET /health`:

| Mode | When | Behaviour |
|---|---|---|
| `demo` | No tenant store, no `SENTINEL_API_TOKEN` | Auth disabled, labelled `DEMO MODE` in console and `/health`. Localhost only; never expose the port. |
| `legacy` | `SENTINEL_API_TOKEN` set, no tenants | That token is a single admin key for tenant `default`. Backward compatibility only; refused in production mode. |
| `tenancy` | Tenant store exists | Per-tenant API keys required; demo off. This is the production mode. |

Production mode (`SENTINEL_ENV=production`) fails closed at startup:
tenant keys required, TLS required (in-process cert/key or
`SENTINEL_BEHIND_TLS_PROXY=1` behind a TLS reverse proxy), legacy token
refused. See [deployment.md](deployment.md) for Docker/systemd.

## Tenants, keys, roles

Create tenants and keys with the CLI (keys are shown **once**; only the
prefix and a SHA-256 hash of the secret are stored, in
`data/tenants.json`, mode 0600, gitignored; override the path with
`SENTINEL_TENANTS_FILE`):

```bash
python scripts/manage_tenants.py create-tenant acme --name "Acme SOC"
python scripts/manage_tenants.py create-key acme admin    --label owner
python scripts/manage_tenants.py create-key acme operator --label ingest-bridge
python scripts/manage_tenants.py create-key acme viewer   --label soc-console
python scripts/manage_tenants.py list
python scripts/manage_tenants.py revoke acme <prefix>
```

Optional tenant limits at creation (defaults shown):
`--rate-per-minute 120` and `--daily-forecast-quota 100000`. The rate
limit applies per tenant + client IP; the quota counts `/forecast` and
`/live/forecast` calls per UTC day. Both counters are in-memory and
reset on restart — they are abuse guards, not billing meters.

A key looks like `sgk_<prefix>.<secret>` and is sent as a bearer token:

```bash
curl -s https://<host>/auth/me -H "Authorization: Bearer sgk_<prefix>.<secret>"
```

Roles are hierarchical (`viewer` < `operator` < `admin`), enforced
server-side on every endpoint (401 unauthenticated, 403 wrong role):

| Capability | viewer | operator | admin |
|---|:---:|:---:|:---:|
| Read health/metrics/registry/shadow status, forecast, replay, live status/forecast | ✓ | ✓ | ✓ |
| Live start/stop/ingest/replay, shadow config | | ✓ | ✓ |
| Tenants/keys, registry promote/rollback/register | | | ✓ |

Isolation: live sessions, forecast audit logs (`logs/<tenant_id>/`), rate
limits, and quotas are per-tenant; a tenant cannot see or touch another
tenant's session. The champion/shadow/registry are global — one champion
serves all tenants.

Key hygiene:

- Store each key in your secret store at creation; it cannot be shown
  again. Lost key = create a new one, revoke the old prefix.
- Rotate by creating the replacement key, switching the client, then
  `revoke` the old prefix. Revocation takes effect immediately.
- Give the ingest bridge an `operator` key and consoles `viewer` keys;
  reserve `admin` for tenant/model administration.
- Admins can also manage tenants over the API (`GET/POST /admin/tenants`,
  `POST /admin/keys`, `POST /admin/keys/revoke`); the promotion actor is
  always derived from the authenticated principal, never the request body.

## Live ingestion

Live mode turns a packet or flow stream into the same 30-second states
the model was trained on (ADR-0032): ten consecutive states form the
forecast window. Sessions are per-tenant; starting a session replaces
that tenant's previous one.

```bash
# start (operator+)
curl -s -X POST https://<host>/live/start \
  -H "Authorization: Bearer <operator-key>" -H "Content-Type: application/json" \
  -d '{"source": "packets",
       "internal_cidrs": ["10.0.0.0/8"],
       "host_scope_cidrs": ["10.0.4.0/24"]}'
```

`source` is one of `packets`, `flows`, `zeek`, `cic` (it declares what
you will send and whether a host stream is expected). Other endpoints:
`POST /live/ingest`, `POST /live/replay`, `POST /live/stop`,
`GET /live/status`, `GET /live/forecast` (409 until the 10-state window
is full).

### The three sources, honestly

- **Packets (primary).** Your capture bridge posts packet records; the
  builder reconstructs bidirectional flows for the aggregate 24 features
  and computes the host 24 + coverage mask from the same packets. One
  capture, both streams, no degraded mode. Caveat: packet-only aggregate
  parity is proven only at full-interface coverage. On subset captures
  (the training pcaps saw ~11% of packets) it failed parity badly
  (median feature r = 0.072) — that is a coverage gap, not a builder
  bug, and it closes only with full-coverage capture, re-proven there.
  Real capture needs privileges / a mirror port on the target network;
  there is no built-in libpcap capture in the server today, so the
  bridge is yours to run.
- **Zeek `conn.log`.** The adapter (`zeek_conn_records` in
  `src/pipeline/live_ingestion.py`) maps conn records to the normalised
  flow contract, preserving endpoints, so host features are approximated
  from flow endpoints and flag counts from the `history` field. It is a
  library adapter, not a file-upload endpoint: your bridge reads the log
  and posts the resulting records to `/live/ingest` as `flows`.
- **CICFlowMeter CSV.** The adapter (`cic_csv_records`) gives exact
  aggregate semantics, but the processed CSV has no endpoints, so the
  host stream is absent and forecasts are labelled **degraded** unless
  paired with packets. Like Zeek, it runs in your bridge (or via
  `/live/replay` for the bundled recorded days). Note the adapter
  declares the CIC timestamps as AST (UTC-4) and applies the 12-hour
  correction explicitly (ADR-0019).

The combined configuration — full-coverage aggregate from flow records
plus a scoped host stream from packets — is the one that passed parity
end to end (risk |Δ| median 0.00001). If you cannot capture the full
interface, prefer that shape over packet-only subset capture.

### Ingest payloads

`POST /live/ingest` accepts up to 5,000 items per call (1 MB body cap):

```json
{"packets": [{"ts": 1700000000.0, "src": "10.0.4.7", "dst": "203.0.113.9",
              "sport": 51000, "dport": 443, "proto": 6,
              "frame_len": 1400, "flags": 24, "seq": 12345,
              "payload_len": 1348}],
 "flows":   [{"start_ts": 1700000000.0, "duration_us": 250000,
              "fwd_packets": 12, "bwd_packets": 10,
              "fwd_bytes": 8000, "bwd_bytes": 14000,
              "syn_count": 1, "ack_count": 1, "rst_count": 0,
              "src": "10.0.4.7", "dst": "203.0.113.9",
              "sport": 51000, "dport": 443, "proto": 6}],
 "flush": false}
```

Timestamps are **epoch seconds (UTC)** everywhere; 30-second bins are
epoch-aligned and a flow belongs to the bin containing its start time,
matching offline aggregation. Adapters that read naive timestamps must
declare their timezone — never feed local-time values in as epoch.

### Timing and lag — read this before promising "live"

A state is emitted when the watermark (latest observed timestamp minus
5 s allowed lateness) passes the bin end plus a 180 s flow grace period,
or on explicit `flush`. So live forecasts lag real time by roughly
**185 seconds** by design; `GET /live/status` reports `emit_lag_s`,
`watermark_epoch`, window fill, and counters rather than hiding it.
Late data for already-emitted bins is counted (`dropped_late`) and
dropped; emitted states never mutate. Empty bins between activity are
explicit zero-traffic states. Memory is bounded (open-flow table and
seen-host/edge sets are capped, with eviction counters in status);
novelty counts may over-count after eviction.

For recorded evaluation, `POST /live/replay` with
`{"kind": "pcap_sample"}` or `{"kind": "cic_day", "day": "<day>"}`
replays data already on the server (404 if it is not) and flushes by
default.

### Host scope CIDRs

Two different knobs, do not confuse them:

- `internal_cidrs` — which addresses count as internal hosts for host
  features. **Required on `/live/start`** (Stage 5 fail-safe: no silent
  training-network default on a live deployment; missing, empty, or
  malformed config is a 400). Set this to your network; external peers
  collapse to one supernode for edge counting, matching training
  semantics. The offline builders keep the `172.31.0.0/16` training
  default for dataset reproduction only.
- `host_scope_cidrs` — optionally restrict the host stream to packets
  involving these hosts, while the aggregate stream uses full capture.
  This matches the subset-capture distribution the champion's host
  features were trained on, and is the parity-proven combined
  configuration. Full-capture host features shift distribution (distinct
  hosts, edges, coverage ratio ~1 vs training mean 0.17): that train/serve
  skew is real, and closing it needs either scoping (implemented) or a
  full-coverage retrain through the promotion gate.

The offline host-graph builder (`src/pipeline/host_graph.py`,
`build_day(..., internal_cidrs=[...])` / `is_internal(ip, cidrs)`)
takes the same explicit CIDR config (ADR-0076). Its default is the
training network `172.31.0.0/16`, preserving existing dataset
reproduction exactly; building features for any other network must
pass that network's CIDRs, and an empty/malformed config is an error
rather than silently classifying every host as external. The
canonicalised CIDRs are returned in the builder result for
provenance.

Set `aggregate_from_packets: false` when aggregate comes from flow
records and packets only feed the scoped host stream.

If the window has no host stream, `/live/status` and the forecast say so
(`degraded: true` with a reason). A rising degraded rate is an ingestion
problem to fix, not a model setting — see the admin guide's alert rules.

## TLS

Option A — terminate in-process (TLS ≥ 1.2, HSTS + security headers):

```bash
bash scripts/gen_dev_cert.sh            # dev only, self-signed
SENTINEL_TLS_CERT=data/tls/cert.pem SENTINEL_TLS_KEY=data/tls/key.pem \
  python -m src.api.server 8443
```

Option B — reverse proxy (recommended in production): run the app on
localhost HTTP, terminate TLS at nginx/Caddy with a real certificate,
forward `Authorization` unchanged, set `X-Forwarded-For` only from the
trusted proxy, and add HSTS at the proxy. Declare it with
`SENTINEL_BEHIND_TLS_PROXY=1` so production mode accepts the setup.
Plain HTTP on a non-localhost bind prints a startup warning and is
demo-only. The compose file ships an optional Caddy TLS profile
(`docker compose --profile tls up -d`); see [deployment.md](deployment.md).

TLS private keys are deliberately excluded from backups — keep them in
your secret store (admin guide).
