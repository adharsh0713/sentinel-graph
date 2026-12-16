# SentinelGraph API reference

Source of truth: `src/api/server.py` (plus `src/api/auth.py`,
`src/api/monitoring.py`, `src/pipeline/registry.py`,
`src/pipeline/champion.py`, `src/pipeline/live_ingestion.py`) at commit
`77a4771`. Machine-readable spec: [`openapi.yaml`](openapi.yaml)
(OpenAPI 3.0.3, same 31 operations).

**31 operations on 30 paths**: 19 `GET`, 12 `POST`. Only `GET` and `POST`
are implemented; any other method gets the Python stdlib `501` HTML page.

Examples below are **real responses**, executed 2026-12-16 against the
server bound to `127.0.0.1` in demo mode (champion
`sentinelnet-ens5-v1`, CPU), trimmed where marked. The `401`/`403`
examples come from a second run with a throwaway tenancy store in `/tmp`
(viewer key), because demo mode never returns them. Latency/uptime values
will differ per run. Mutating admin/registry calls (create tenant/key,
register, promote, rollback) were deliberately **not** executed against
the real store; their shapes are from code, and only their `400`
missing-field paths were exercised.

## Running

```bash
.venv/bin/python src/api/server.py 8080        # port is argv[1], default 8080
# or, binding localhost explicitly:
.venv/bin/python -c "from src.api.server import run_server; run_server(port=8080, host='127.0.0.1')"
```

Startup loads the champion from the model registry (integrity-verified)
or, with `SENTINEL_MODEL=lstm`, the LSTM-10 rollback. If the champion
fails integrity, startup raises instead of serving.

### Environment

| Variable | Effect |
|---|---|
| `SENTINEL_TENANTS_FILE` | Tenant store path (default `data/tenants.json`). Non-empty store ⇒ tenancy auth. |
| `SENTINEL_API_TOKEN` | Legacy mode: this value as a Bearer token is an `admin` key for tenant `default` (only when no tenant store). |
| `SENTINEL_MODEL` | `lstm` serves the rollback LSTM-10; anything else serves the registry champion. |
| `SENTINEL_SHADOW_MODEL` / `SENTINEL_SHADOW_SAMPLE_RATE` | Shadow model id / sample rate (default `1.0`) at startup. |
| `SENTINEL_TLS_CERT` / `SENTINEL_TLS_KEY` | Serve HTTPS in-process (TLS ≥ 1.2) when both set. |
| `SENTINEL_ENV` | `demo` (default) or `production`. Production is fail-closed: requires tenancy auth, TLS (in-process or `SENTINEL_BEHIND_TLS_PROXY=1`), and no legacy token; see `docs/deployment.md`. |
| `SENTINEL_BEHIND_TLS_PROXY` | `1`/`true`/`yes` declares a trusted TLS reverse proxy (production only). |

## Authentication and roles

Three modes, reported as `auth_mode` by `/health`:

- **demo** — no tenant store and no `SENTINEL_API_TOKEN`: every request
  is a local `admin` principal for tenant `demo`, no header needed.
  Localhost only; `/health` carries a `demo_mode_warning`.
- **legacy** — `SENTINEL_API_TOKEN` set, no tenant store:
  `Authorization: Bearer <token>` ⇒ `admin`, tenant `default`.
- **tenancy** — tenant store has tenants: keys are
  `sgk_<prefix>.<secret>`, sent as `Authorization: Bearer sgk_…`.
  Only the prefix and SHA-256 of the secret are stored; the full key is
  shown once at creation. Roles are hierarchical:
  `viewer` (1) < `operator` (2) < `admin` (3).

Failures: no/invalid/revoked key ⇒ `401 {"error": "Unauthorized."}`;
valid key, role too low ⇒ `403 {"error": "Requires <role> role.",
"your_role": "<role>"}`. Both verified live:

```http
GET /auth/me                      → 401 {"error": "Unauthorized."}
GET /admin/tenants   (viewer key) → 403 {"error": "Requires admin role.", "your_role": "viewer"}
POST /live/start     (viewer key) → 403 {"error": "Requires operator role.", "your_role": "viewer"}
GET /auth/me         (viewer key) → 200 {"tenant_id": "docs-demo", "role": "viewer",
                                         "auth_mode": "tenancy", "demo_mode": false}
```

## Conventions and limits

- **Exact-path routing.** Trailing slashes matter (`/app` and `/app/`
  both work; `/health/` does not). Only `GET /replay` reads a query
  string — a query string on any other path makes it `404`.
- **JSON everywhere** except console/static. JSON responses carry
  `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`,
  `Referrer-Policy: no-referrer` (plus HSTS when TLS is on). Redirects
  and static files do not get these headers. Request bodies are parsed
  as JSON regardless of `Content-Type`.
- **Body caps:** 256 KiB for most `POST`s, 1 MiB for `/live/*`. Empty or
  oversized body ⇒ `413 {"error": "Request body too large."}` — so even
  field-less `POST`s (`/live/stop`, `/registry/rollback`) need a body;
  send `{}`. Invalid JSON ⇒ `400`.
- **Rate limit:** sliding 60 s window per tenant+client-IP, tenant's
  `rate_per_minute` (default 120). Applied to `POST /forecast`,
  `GET /live/forecast`, and all `POST /admin/*`, `/registry/*`,
  `/shadow/config`, `/live/*`. Exceeding it ⇒ `429`.
- **Daily forecast quota:** per tenant per UTC day (default 100 000),
  in-memory (resets on restart), shared by `POST /forecast` and
  `GET /live/forecast`. It is consumed **before** body validation
  (`/forecast`) and before the session check (`/live/forecast`), so
  rejected requests still count. Exhausted ⇒
  `429 {"error": "Daily forecast quota exceeded."}`.
- **Errors** are `{"error": "<message>"}` unless noted. Unknown paths ⇒
  `404 {"error": "Endpoint not found."}` (verified). Unknown sub-paths
  under `POST /admin/`, `/registry/`, `/live/` also `404`, but only
  after auth (and, for admin/registry/live, after a valid JSON body).
- Every forecast appends an audit line (input SHA-256 + outcome, never
  raw traffic) to `logs/<tenant_id>/forecast_audit.jsonl`.

## Endpoint index

| Method & path | Role | Purpose |
|---|---|---|
| `GET /` | public | 302 → `/app/` |
| `GET /dashboard` | public | 302 → `/app/` |
| `GET /app`, `GET /app/` | public | Console SPA (`frontend/dist/index.html`) |
| `GET /assets/{file}`, `GET /app/assets/{file}` | public | Console static assets |
| `GET /health` | public | Status, model, auth mode |
| `GET /health/live` | public | Liveness |
| `GET /health/ready` | public | Readiness (200/503) |
| `GET /ops/metrics` | viewer | In-process ops snapshot |
| `GET /auth/me` | viewer | Current principal |
| `GET /admin/tenants` | admin | List tenants |
| `POST /admin/tenants` | admin | Create tenant (201) |
| `POST /admin/keys` | admin | Create API key (201, shown once) |
| `POST /admin/keys/revoke` | admin | Revoke key by prefix |
| `GET /metrics` | viewer | Research metrics bundle |
| `GET /replay` | viewer | Recorded sequences for a day |
| `GET /registry` | viewer | Model registry + integrity |
| `GET /registry/{model_id}` | viewer | One entry + promotion gate |
| `POST /registry/promote` | admin | Gated promotion to champion |
| `POST /registry/rollback` | admin | Roll back to previous champion |
| `POST /registry/register` | admin | Register candidate entry |
| `GET /shadow/status` | viewer | Shadow scorer status |
| `POST /shadow/config` | operator | Configure/disable shadow scorer |
| `GET /live/status` | viewer | Caller's live-session status |
| `GET /live/forecast` | viewer | Forecast from live window |
| `POST /live/start` | operator | Start/replace live session |
| `POST /live/stop` | operator | Flush + stop live session |
| `POST /live/ingest` | operator | Ingest packets/flows |
| `POST /live/replay` | operator | Replay sample pcaps / CIC day |
| `POST /forecast` | viewer | Forecast from a 10×24 sequence |

## Console and static

`GET /` and `GET /dashboard` → `302` with `Location: /app/` (verified,
empty body). `GET /app` and `GET /app/` serve
`frontend/dist/index.html` as `text/html; charset=utf-8` (972 B in the
reference run), or `404 {"error": "Frontend build not found. Run 'npm
--prefix frontend run build' first."}` if the build is absent.
`GET /assets/{file}` and `GET /app/assets/{file}` serve files from
`frontend/dist/assets/` with `Cache-Control: public, max-age=31536000`
and a content type by extension (`.js`, `.css`, `.svg`, `.png`,
`.woff`/`.woff2`, else `application/octet-stream`). Paths resolving
outside the assets root and missing files ⇒
`404 {"error": "Asset not found."}` (verified both ways;
`index-DiOWvFaJ.js` was 202 129 B).

## Health

```http
GET /health → 200
{
  "status": "healthy",
  "system": "SentinelGraph Attack Forecasting MVP",
  "device": "cpu",
  "models_loaded": {"champion_sentinelnet": true, "rollback_lstm": false,
                    "thresholds_from_validation": true},
  "model_version": "sentinelnet-ens5-v1",
  "auth_mode": "demo",
  "demo_mode_warning": "LOCAL DEMO MODE: auth disabled, localhost only",
  "tls": false
}
GET /health/live  → 200 {"status": "alive"}
GET /health/ready → 200 {"status": "ready", "model_version": "sentinelnet-ens5-v1",
                         "tls": false, "auth_mode": "demo"}
```

`/health/ready` returns `503` with `"status": "not_ready"` if no
pipeline is loaded (in practice startup loads one or exits).
`thresholds_from_validation` is simply "pipeline is loaded".

## Auth and admin

`GET /auth/me` (viewer) returns the principal:
`{"tenant_id", "role", "auth_mode", "demo_mode"}`. Demo example:
`{"tenant_id": "demo", "role": "admin", "auth_mode": "demo",
"demo_mode": true}`.

`GET /admin/tenants` (admin) → `{"tenants": [...]}`; each tenant is
`{id, name, rate_per_minute, daily_forecast_quota, created_at, keys}`
where keys are `{prefix, role, label, created_at, revoked}` — never
secrets. Demo mode: `{"tenants": []}` (verified).

`POST /admin/tenants` (admin) — body
`{tenant_id (required, [A-Za-z0-9_-]+), name="", rate_per_minute=120,
daily_forecast_quota=100000}` → `201` with the tenant object above.
Duplicate or invalid `tenant_id` ⇒ `400`.

`POST /admin/keys` (admin) — body `{tenant_id, role
(viewer|operator|admin), label=""}` → `201`
`{api_key: "sgk_<prefix>.<secret>", prefix, tenant_id, role,
note: "shown once; store it now"}`. Unknown tenant or bad role ⇒ `400`
(missing fields verified: `POST /admin/keys {}` →
`400 {"error": "'tenant_id'"}`).

`POST /admin/keys/revoke` (admin) — body `{tenant_id, prefix}` →
`200 {tenant_id, prefix, revoked: true}`. Unknown tenant/prefix ⇒
`400`. Revoking an already-revoked key returns the same `200`.

Note: creating the first tenant switches the server to tenancy mode for
subsequent requests — demo access ends immediately.

## Forecast

`POST /forecast` (viewer) — the main inference endpoint. Body:

```json
{"sequence": [[...24 numbers...], "... 10 rows total, oldest first ..."],
 "host_features": [[...24 numbers...], "... optional, also 10x24 ..."]}
```

`sequence` is 10 consecutive 30 s aggregate states. Column order
(`src/pipeline/m2_inference.py:FEATURES`, also the header of every
`samples/*.csv`):

```
total_packets_mean, total_packets_sum, total_packets_max,
total_bytes_mean, total_bytes_sum, total_bytes_max,
avg_packet_size_mean, avg_packet_size_max,
fwd_ratio_mean, fwd_ratio_max, bwd_ratio_mean, bwd_ratio_max,
byte_rate_mean, byte_rate_max, packet_rate_mean, packet_rate_max,
syn_rate_mean, syn_rate_max, ack_rate_mean, ack_rate_max,
rst_rate_mean, rst_rate_max, flow_duration_mean, flow_duration_max
```

Optional `host_features` (10×24, champion only) column order
(`src/pipeline/host_packet_features.py:FEATURES`):

```
log_active_src_hosts, log_active_dst_hosts, log_distinct_src_all,
log_distinct_dst_all, log_new_src_hosts, new_src_rate, log_edge_count,
log_new_edges, new_edge_rate, log_fan_out_max, log_fan_in_max,
max_host_packet_share, syn_ratio_host_max, rst_ratio_host_max,
log_external_peers_max, dst_port_entropy, log_distinct_dst_ports,
rare_port_packet_frac, log_rare_port_hosts, small_packet_frac,
burstiness_cv, syn_noack_frac, log_coverage_packets, coverage_ratio
```

Without `host_features` the champion imputes the host block with
train means, sets the coverage mask to 0, and labels the response
`model.degraded: true`. With the LSTM rollback (`SENTINEL_MODEL=lstm`)
`host_features` is ignored and `model` is
`{name: "LSTM-10 rollback", version: "lstm-10-rollback", degraded: false}`.

Build a request from a sample file:

```python
import csv, json, urllib.request
seq = [[float(v) for v in row.values()] for row in
       csv.DictReader(open("samples/dashboard_benign_true_negative.csv"))]
req = urllib.request.Request("http://127.0.0.1:8080/forecast",
        data=json.dumps({"sequence": seq}).encode(),
        headers={"Content-Type": "application/json"})
print(urllib.request.urlopen(req).read().decode())
```

Real response for that sample (trimmed: `attributions_by_horizon` —
top-5 features for each of 30/60/120/300 s — omitted; `top_attributions`
is its 30 s entry):

```json
{
  "model": {"name": "SentinelNet", "version": "sentinelnet-ens5-v1", "members": 5,
            "degraded": true,
            "degraded_reason": "host stream missing: train-mean imputed, coverage mask 0",
            "latency_ms": 219.53},
  "forecast_horizons": {"30s_ahead": 0.0576, "60s_ahead": 0.0435,
                        "120s_ahead": 0.0651, "300s_ahead": 0.1248},
  "thresholds_by_horizon": {"30s_ahead": 0.3878, "60s_ahead": 0.4030,
                            "120s_ahead": 0.4334, "300s_ahead": 0.4525},
  "predicted_intensity": 0.01246,
  "intensity_by_horizon": {"30s_ahead": 0.01246, "60s_ahead": 0.01914,
                           "120s_ahead": 0.00579, "300s_ahead": 0.00960},
  "early_warning": {"status": "NORMAL", "threshold": 0.3878,
                    "validation_fpr_target": 0.05},
  "mitre_attack": {"tactic": "Unassigned", "technique_id": "N/A",
                   "status": "abstained", "family_candidate": "benign",
                   "confidence": 0.9957,
                   "evidence": ["ack_rate_mean", "rst_rate_mean", "packet_rate_max"],
                   "description": "Family classifier leans benign (1.00); no technique assigned."},
  "top_attributions": [
    {"feature": "ack_rate_mean", "attribution": 0.0601, "delta": 0.0601, "current_value": 0.0},
    {"feature": "rst_rate_mean", "attribution": 0.0489, "delta": 0.0489, "current_value": 0.0147},
    "... 3 more ..."],
  "current_state_summary": {"total_packets": 68.0, "total_bytes": 10860.0,
                            "packet_rate": 6.3613}
}
```

Field notes:

- `forecast_horizons` — attack-risk probability 30/60/120/300 s ahead.
  `thresholds_by_horizon` — validation-selected alert thresholds
  (FPR ≤ 5% alert budget). `predicted_intensity` is the 30 s entry of
  `intensity_by_horizon`.
- `early_warning.status` from the 30 s risk vs its threshold `t`:
  `CRITICAL` ≥ max(0.85, t), `ELEVATED` ≥ max(0.5, t), `WATCH` ≥ t,
  else `NORMAL`. This is sustained-risk forecasting, not proven early
  warning (onsets 0/5; see registry caveats).
- `mitre_attack` always abstains (ADR-0014): candidate family +
  confidence + evidence features, `tactic: "Unassigned"`,
  `technique_id: "N/A"`, and a `candidate_mapping` when the family has
  one. Never treat it as an assigned technique.
- `current_state_summary` echoes the last state's `total_packets_sum`,
  `total_bytes_sum`, `packet_rate_mean`.

Errors (all verified): missing `sequence` ⇒
`400 {"error": "Missing 'sequence' field in request body. Must be (10, 24) array."}`;
wrong shape ⇒ `400 {"error": "Invalid sequence shape: expected (10, 24), got (1, 24)"}`;
non-finite values ⇒ `400`; invalid JSON ⇒
`400 {"error": "Invalid request body."}` — a wrong-shape
`host_features` also lands in that generic `400`. Oversized body ⇒
`413`; quota/rate ⇒ `429`; unexpected failure ⇒
`500 {"error": "Internal error."}`.

## Live ingestion

Per-tenant session (a tenant only ever sees its own). States are
epoch-aligned 30 s bins; the forecast window needs 10 emitted states.
Without `flush`, bins emit after watermark + grace (`emit_lag_s: 185`
by default). Lifecycle: `start` → `ingest`/`replay` → `status` /
`forecast` → `stop`.

`POST /live/start` (operator) — body `{source: "packets"|"flows"|
"zeek"|"cic" (default "packets"), internal_cidrs: ["172.31.0.0/16"],
host_scope_cidrs: null, aggregate_from_packets: true}`. Replaces any
existing session for the tenant. `source` mainly sets whether a host
stream is expected (`packets`/`zeek` yes; `flows`/`cic` no ⇒ degraded);
ingest accepts packets and flows regardless of the label. Bad source
(verified): `400 {"error": "source must be packets|flows|zeek|cic"}`.
Returns the live status:

```json
{"active": true, "tenant_id": "demo", "source": "flows",
 "started_at": "2026-12-16T16:32:39Z", "degraded": true,
 "degraded_reason": "host stream absent in window; forecast runs aggregate-only",
 "counters": {}, "open_flows": 0, "pending_bins": 0, "window_states": 0,
 "host_stream_seen": false, "watermark_epoch": null, "emit_lag_s": 185.0,
 "seen_src_evictions": 0, "seen_edge_evictions": 0, "dedup_evictions": 0}
```

`GET /live/status` (viewer) — same object, or
`{"active": false, "tenant_id": "demo"}` with no session (verified).
`degraded` is true while the window is incomplete or host features are
absent. `counters` keys appear as events occur (e.g. `flows`,
`packets`, `states_emitted`, late/dropped counts).

`POST /live/ingest` (operator) — body `{packets: [...], flows: [...],
flush: false}`; combined items ≤ 5000 (`413` above), body ≤ 1 MiB.
No session ⇒ `409 {"error": "No live session."}`.

- Packet: `{ts, src, dst}` required (epoch seconds, IPs);
  `sport, dport, proto, frame_len, flags, seq` default 0;
  `payload_len` optional. Missing/invalid fields ⇒ `400`.
- Flow: `FlowRecord` fields — `start_ts` required; `duration_us`,
  `fwd_packets`, `bwd_packets`, `fwd_bytes`, `bwd_bytes`, `syn_count`,
  `ack_count`, `rst_count` default 0; `byte_rate`/`packet_rate`
  derived when omitted; `src`, `dst`, `sport`, `dport`, `proto`
  optional (endpoints enable host features). Unknown keys are ignored.

Verified: 10 synthetic flows, one per 30 s bin, `flush: true` →
`counters: {"flows": 10, "states_emitted": 10}`, `window_states: 10`.

`POST /live/replay` (operator) — replay server-side data into the
session. Body `{kind: "pcap_sample"|"cic_day" (default "pcap_sample"),
day, max_packets: 200000, max_flows: 200000, flush: true}`; caps are
clamped to 2 000 000. `pcap_sample` merges `data/pcap_sample/*.pcap`
in timestamp order (`404` if none). `cic_day` reads
`data/raw/CIC-IDS2018/<day>_TrafficForML_CICFlowMeter.csv` (`404` if
absent) for one of `Wednesday-28-02-2018`, `Thursday-01-03-2018`,
`Friday-02-03-2018`, `Thursday-15-02-2018`, `Thursday-22-02-2018`,
`Friday-23-02-2018`; unknown day ⇒ `400` with the `days` list, bad
kind ⇒ `400`. No session ⇒ `409`. (Not executed in the reference run —
it ingests up to 200k packets/flows; shapes are from code.)

`GET /live/forecast` (viewer) — forecast response as `POST /forecast`
plus a `live` block `{source, host_masks: [10 floats], status}`.
No session ⇒ `409 {"error": "No live session. POST /live/start first."}`
(verified); window < 10 states ⇒ `409` with `error` + `status`.
Verified end-to-end on the synthetic flows above:
`forecast_horizons: {"30s_ahead": 0.1592, "60s_ahead": 0.1453,
"120s_ahead": 0.1623, "300s_ahead": 0.2165}`, `degraded: true`,
`host_masks` all `0.0`.

`POST /live/stop` (operator) — body `{}`. Flushes, tears the session
down, returns `{"stopped": true, "final": <status before teardown>}`
(verified; note `final.active` is still `true` — it is the pre-stop
snapshot). Stopping with no session also returns `200` with
`final: {"active": false, ...}`.

## Replay (recorded sequences)

`GET /replay?day=<day>&start=<n>&count=<n>` (viewer) — the only
query-string endpoint. `day` ∈ `Wednesday-28-02-2018`,
`Thursday-01-03-2018`, `Friday-02-03-2018`, `Thursday-22-02-2018`,
`Friday-23-02-2018` (note: unlike live `cic_day`, no
`Thursday-15-02-2018`). `start` defaults 0 (clamped ≥ 0), `count`
defaults 60 (clamped 1–200). Reads
`data/sequences_unified/<day>_TrafficForML_CICFlowMeter.npz`.

Verified `GET /replay?day=Wednesday-28-02-2018&start=0&count=2` →
`{day, start: 0, count: 2, sequences: [2 × (10×24)],
truth_attack_30s: [0, 0], timestamps: ["2018-02-28T08:26:00.000000000",
"2018-02-28T08:26:30.000000000"]}` (NaNs in sequences are zeroed).
Unknown/missing day ⇒ `400 {"error": "Unknown replay day.", "days":
[...]}` (verified); non-integer start/count ⇒
`400 {"error": "Invalid start/count."}`; npz missing ⇒ `404`.

## Metrics bundle

`GET /metrics` (viewer) — research reports as one JSON object
(1 705 814 B in the reference run; cache it client-side). `metrics`
(from `reports/m2_multi_horizon_metrics.json`, keyed `1_steps` …
`10_steps`) is required — missing file ⇒
`404 {"error": "Metrics not found."}`. Every other key appears only if
its file exists:

| Key | File |
|---|---|
| `champion` | `models/champion/manifest.json` |
| `calibration_leadtime` | `reports/calibration_leadtime.json` |
| `challenger_benchmark` | `reports/challenger_benchmark.json` |
| `family_mitre` | `reports/family_mitre_metrics.json` |
| `gnn_challenger` | `reports/gnn_challenger.json` |
| `multiseed_benchmark` | `reports/multiseed_benchmark.json` |
| `challenger_batch2` | `reports/challenger_batch2.json` |
| `quiet_host_packet` | `reports/quiet_host_packet_features.json` |
| `gru_programme` | `reports/gru_programme.json` |
| `host_programme` | `reports/host_programme.json` |
| `own_formulation` | `reports/own_formulation.json` |
| `coverage_feature_retest` | `reports/coverage_feature_retest.json` |
| `calibration_regime` | `reports/calibration_regime.json` |
| `cross_dataset_r5` | `reports/cross_dataset_r5.json` |
| `live_parity` | `reports/live_parity.json` |

All 16 keys were present in the reference run. Contents are the files
verbatim — treat them as opaque, versioned research artifacts.

## Model registry

`GET /registry` (viewer) → `{champion_id, previous_champion_id,
entries: [...]}`. Each entry: `{id, version, kind, status
(champion|shadow|candidate|retired), artifacts: [{path, sha256,
exists}], contract, thresholds_by_horizon_seconds, metrics, caveats,
provenance, integrity: {ok, problems}}` (extra keys pass through).
Verified registry: champion `sentinelnet-ens5-v1`
(`sentinelnet_ensemble`), previous `lstm10-rollback`; entries
`sentinelnet-ens5-v1`, `lstm10-rollback`, `gru10-challenger` (shadow),
`lstm30-challenger` (candidate), `gnn-subset` (retired),
`tcn10-benchmark` (retired, `integrity.ok: false`,
`problems: ["no artifacts registered"]`); all others integrity-ok.

`GET /registry/{model_id}` (viewer) — one entry plus
`promotion_gate: {passed, checks, champion_id, candidate_id}` where
checks are `integrity`, `servable_kind` (`sentinelnet_ensemble`,
`lstm`, `gru`), `contract_compatible` (10×30 s, 24 aggregate features,
horizons 30/60/120/300), `metrics_present`, `f1_at_least_champion`,
`quiet_at_least_champion` (when the champion reports it),
`onsets_reported`. The champion itself passes its own gate (verified).
Unknown id ⇒ `404 {"error": "Unknown model id: <id>"}` (verified).
`{model_id}` is the whole remainder of the path.

`POST /registry/promote` (admin) — body `{model_id, reason=""}`.
Runs the promotion gate; on success swaps champion/previous, audit-logs
to `logs/model_switch_audit.jsonl`, reloads the serving pipeline, and
returns `200 {champion_id, previous_id, gate}`. Unknown id, already
champion, or gate failure ⇒ `409` with the reason. Missing `model_id`
⇒ `400 {"error": "Invalid request: 'model_id'"}` (verified). Note: if
the post-promotion pipeline reload fails integrity, the response is
`409` but the registry file has already switched.

`POST /registry/rollback` (admin) — body `{reason=""}` (send `{}`).
Switches back to `previous_champion_id` (integrity + servable-kind
checked; the beat-the-champion gate is intentionally skipped),
reloads the pipeline, returns `200 {champion_id, previous_id}`.
No previous champion / integrity failure ⇒ `409`.

`POST /registry/register` (admin) — body is a full entry; required
`id, version, kind, contract, metrics`; `status` defaults `candidate`
and must not be `champion` (promotion is the only path there);
`caveats`/`provenance` default `[]`/`{}`; artifact `sha256`/`exists`
are filled in when omitted. Returns `200` with the stored entry.
Missing field, bad status, duplicate id, or `status: "champion"` ⇒
`409`. The entry is stored as given — validate metrics/provenance
before registering.

## Shadow scoring

Shadow scores forecast traffic in parallel; it never affects responses
or alerts, and load/scoring failures are isolated.

`GET /shadow/status` (viewer), verified idle state:

```json
{"enabled": false, "model_id": null, "sample_rate": 1.0, "load_error": null,
 "counters": {"scored": 0, "sampled_out": 0, "errors": 0,
              "alert_agree": 0, "alert_disagree": 0},
 "mean_abs_risk_delta_30s": null, "recent": []}
```

`recent` holds the last ≤10 comparison records (shadow vs champion
risks, 30 s delta, alert agreement, latency); comparisons also append
to `logs/shadow_comparison.jsonl`.

`POST /shadow/config` (operator) — body `{model_id, sample_rate=1.0}`;
`model_id: null`/omitted disables (verified: returns the idle status
above). `sample_rate` is clamped to 0–1. Scorable kinds: `gru`,
`lstm`, `sentinelnet_ensemble` with a 10-state contract and passing
integrity; anything else leaves `enabled: false` with `load_error`
set — still `200`, so check `enabled`/`load_error` in the response.

## Ops metrics

`GET /ops/metrics` (viewer) — in-process snapshot since startup:
`{uptime_s, model_version, requests_total,
requests_by_endpoint_status: [{method, endpoint, status, count}],
requests_by_tenant, errors_5xx, client_errors_4xx,
latency_by_endpoint: {endpoint: {count, mean_ms, buckets_ms}},
forecasts, forecast_alerts, forecast_degraded, risk_30s_buckets,
signals: {error_rate_5xx, alert_rate, alert_rate_reference: 0.2,
alert_rate_drift, degraded_rate, mean_risk_30s_recent},
active_alert_rules: [...], shadow: {...} | null,
live_sessions: [<live status per tenant>]}`.
Endpoint labels are templated (`/registry/{id}`, `/assets/{file}`).
Alert rules fire at minimum sample sizes (e.g. `error_rate_5xx>5%`
needs ≥20 requests); see `docs/deployment.md` for the runbook.

Verified excerpt after the example traffic (trimmed):

```json
{"uptime_s": 2.7, "model_version": "sentinelnet-ens5-v1", "requests_total": 35,
 "requests_by_tenant": {"anon": 10, "demo": 25}, "errors_5xx": 4,
 "client_errors_4xx": 12, "forecasts": 2, "forecast_alerts": 0,
 "forecast_degraded": 2, "risk_30s_buckets": {"0.1": 1, "0.25": 1},
 "active_alert_rules": ["error_rate_5xx>5%"]}
```

**Known quirk:** console/static responses (`/`, `/dashboard`, `/app/`,
assets) are recorded with status `500` in ops metrics — the handler
only sets the recorded status on the JSON path. In the run above all
4 `errors_5xx` were the 4 static requests, which also tripped the
`error_rate_5xx>5%` rule. Discount static endpoints when reading
`errors_5xx`/`signals.error_rate_5xx`. Public endpoints count under
tenant `anon` even in demo mode.

## OpenAPI spec

[`openapi.yaml`](openapi.yaml) describes all 31 operations (minimum
role in `x-required-role`; public operations have `security: []`),
request/response schemas, and the error responses each operation can
return. It was validated by parsing with PyYAML and a structural check
(every operation has responses + role, every `$ref` resolves, path
parameters declared); no `jsonschema`/OpenAPI validator is installed in
the project venv, so it has not been checked against the official
OpenAPI 3.0 schema.
