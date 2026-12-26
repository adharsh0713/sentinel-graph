"""
SentinelGraph - REST API Server (Phase 9 MVP)
Standard library microservice serving multi-horizon network attack forecasting,
early-warning detection alerts, intensity prediction, and metrics.
"""

import hashlib
import hmac
import json
import os
from urllib.parse import urlparse, parse_qs
import time
from collections import defaultdict, deque
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from pathlib import Path
import sys
import ssl
import threading
import numpy as np

MAX_BODY_BYTES = 256 * 1024
RATE_LIMIT_PER_MINUTE = 120
_rate_buckets: dict[str, deque] = defaultdict(deque)

BASE_DIR = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(BASE_DIR))

from src.api.auth import TenantStore
from src.api.monitoring import OpsMetrics, log_json, validate_startup_config
from src.pipeline.champion import ChampionEngine
from src.pipeline.live_ingestion import (
    FlowRecord, LiveStateBuilder, cic_csv_records, merge_sorted_packets)
from src.pipeline.m2_inference import ForecastEngine
from src.pipeline.registry import (ModelRegistry, RegistryError,
                                   ShadowScorer, make_serving_engine)

REGISTRY = ModelRegistry()
SHADOW = ShadowScorer(
    REGISTRY,
    os.environ.get("SENTINEL_SHADOW_MODEL") or None,
    float(os.environ.get("SENTINEL_SHADOW_SAMPLE_RATE", "1.0")))
REGISTRY_LOCK = threading.Lock()
TENANTS = TenantStore()
TLS_ENABLED = False
OPS = OpsMetrics()


def _reload_pipeline_from_registry():
    global PIPELINE
    entry = REGISTRY.champion()
    integrity = REGISTRY.verify(entry)
    if not integrity["ok"]:
        raise RegistryError(f"champion integrity: {integrity['problems']}")
    PIPELINE = make_serving_engine(entry)
    return entry

PIPELINE = None

# Per-tenant live sessions (Phase 4). Guarded by lock; a tenant can
# only ever see/touch its own session.
LIVE_SESSIONS: dict[str, dict] = {}
LIVE_LOCK = threading.Lock()
MAX_INGEST_ITEMS = 5000
LIVE_REPLAY_DAYS = {"Wednesday-28-02-2018", "Thursday-01-03-2018",
                    "Friday-02-03-2018", "Thursday-15-02-2018",
                    "Thursday-22-02-2018", "Friday-23-02-2018"}


def _session(tenant_id: str) -> dict:
    return LIVE_SESSIONS.setdefault(
        tenant_id, {"builder": None, "source": None, "started_at": None})


def _live_status(tenant_id: str) -> dict:
    session = _session(tenant_id)
    builder = session["builder"]
    if builder is None:
        return {"active": False, "tenant_id": tenant_id}
    status = builder.status()
    window = builder.window()
    degraded = window is None or window[1] is None
    return {"active": True, "tenant_id": tenant_id,
            "source": session["source"],
            "started_at": session["started_at"],
            "degraded": degraded,
            "degraded_reason": ("host stream absent in window; forecast "
                                "runs aggregate-only" if degraded else None),
            **status}



def _audit_forecast(seq, forecast, tenant_id="demo") -> None:
    """Append-only forecast audit log: input hash + outcome, never raw traffic."""
    try:
        log_dir = BASE_DIR / "logs" / tenant_id
        log_dir.mkdir(parents=True, exist_ok=True)
        entry = {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "input_sha256": hashlib.sha256(np.asarray(seq, dtype=np.float32).tobytes()).hexdigest(),
            "risk_by_horizon": forecast.get("forecast_horizons"),
            "alert": forecast.get("early_warning", {}).get("status"),
            "model": forecast.get("model"), "tenant_id": tenant_id,
        }
        with open(log_dir / "forecast_audit.jsonl", "a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry) + "\n")
    except Exception:
        pass  # audit failure must not break forecasting; surfaced via log absence


class SentinelRequestHandler(BaseHTTPRequestHandler):
    def send_response(self, code, message=None):
        # Record every response path (JSON, redirect, SPA, static
        # assets, send_error) for /ops/metrics; previously only the
        # JSON path set _response_status, so console/static hits were
        # recorded as the 500 default and could trip the 5xx alert.
        self._response_status = code
        super().send_response(code, message)

    def _principal(self):
        if not hasattr(self, "_principal_cache"):
            self._principal_cache = TENANTS.authenticate(
                self.headers.get("Authorization", ""))
        return self._principal_cache

    def _require(self, role: str = "viewer") -> bool:
        """Enforce authentication + RBAC. Sends 401/403 and returns False."""
        principal = self._principal()
        if principal is None:
            self._send_json(401, {"error": "Unauthorized."})
            return False
        if not principal.can(role):
            self._send_json(403, {"error": f"Requires {role} role.",
                                  "your_role": principal.role})
            return False
        return True

    def _authorized(self) -> bool:  # legacy shim
        return self._principal() is not None

    def _rate_limited(self) -> bool:
        principal = self._principal()
        tenant_id = principal.tenant_id if principal else "anon"
        limit, _ = TENANTS.limits(tenant_id)
        now = time.monotonic()
        bucket = _rate_buckets[f"{tenant_id}:{self.client_address[0]}"]
        while bucket and now - bucket[0] > 60:
            bucket.popleft()
        if len(bucket) >= limit:
            return True
        bucket.append(now)
        return False

    def _security_headers(self):
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Referrer-Policy", "no-referrer")
        if TLS_ENABLED:
            self.send_header("Strict-Transport-Security",
                             "max-age=31536000; includeSubDomains")

    def _send_json(self, status_code, data):
        self._response_status = status_code
        self.send_response(status_code)
        self.send_header("Content-Type", "application/json")
        self._security_headers()
        self.end_headers()
        self.wfile.write(json.dumps(data, indent=2).encode("utf-8"))

    def _endpoint_template(self):
        path = urlparse(self.path).path
        if path.startswith("/registry/"):
            return "/registry/{id}"
        if path.startswith(("/assets/", "/app/assets/")):
            return "/assets/{file}"
        return path

    def _dispatch(self, handler):
        self._response_status = 500
        t0 = time.perf_counter()
        try:
            handler()
        except BrokenPipeError:
            self._response_status = 499
        except Exception:
            log_json("request_error", method=self.command,
                     endpoint=self._endpoint_template())
            raise
        finally:
            principal = getattr(self, "_principal_cache", None)
            OPS.record_request(
                self.command, self._endpoint_template(),
                self._response_status,
                (time.perf_counter() - t0) * 1000,
                principal.tenant_id if principal else "anon")

    def do_GET(self):
        self._dispatch(self._do_GET)

    def do_POST(self):
        self._dispatch(self._do_POST)

    def _do_GET(self):
        if self.path in ["/", "/dashboard"]:
            self.send_response(302)
            self.send_header("Location", "/app/")
            self.end_headers()
            return
        elif self.path in ["/app", "/app/"]:
            spa_index = BASE_DIR / "frontend/dist/index.html"
            if spa_index.exists():
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.end_headers()
                with open(spa_index, "rb") as f:
                    self.wfile.write(f.read())
                return
            self._send_json(404, {"error": "Frontend build not found. Run 'npm --prefix frontend run build' first."})
            return
        elif self.path.startswith("/assets/") or self.path.startswith("/app/assets/"):
            rel_path = self.path.replace("/app/assets/", "").replace("/assets/", "")
            assets_root = (BASE_DIR / "frontend/dist/assets").resolve()
            asset_path = (assets_root / rel_path).resolve()
            if assets_root in asset_path.parents and asset_path.is_file():
                content_type = "application/octet-stream"
                if asset_path.suffix == ".js":
                    content_type = "application/javascript; charset=utf-8"
                elif asset_path.suffix == ".css":
                    content_type = "text/css; charset=utf-8"
                elif asset_path.suffix == ".svg":
                    content_type = "image/svg+xml"
                elif asset_path.suffix == ".png":
                    content_type = "image/png"
                elif asset_path.suffix in [".woff", ".woff2"]:
                    content_type = f"font/{asset_path.suffix[1:]}"

                self.send_response(200)
                self.send_header("Content-Type", content_type)
                self.send_header("Cache-Control", "public, max-age=31536000")
                self.end_headers()
                with open(asset_path, "rb") as f:
                    self.wfile.write(f.read())
                return
            self._send_json(404, {"error": "Asset not found."})
            return
        elif self.path == "/health":
            self._send_json(200, {
                "status": "healthy",
                "system": "SentinelGraph Attack Forecasting MVP",
                "device": PIPELINE.device if PIPELINE else "uninitialized",
                "models_loaded": {
                    "champion_sentinelnet": isinstance(PIPELINE, ChampionEngine),
                    "rollback_lstm": isinstance(PIPELINE, ForecastEngine),
                    "thresholds_from_validation": PIPELINE is not None,
                },
                "model_version": getattr(PIPELINE, "version", "lstm-10-rollback"),
                "auth_mode": ("tenancy" if TENANTS.configured else
                              "legacy" if os.environ.get("SENTINEL_API_TOKEN")
                              else "demo"),
                "demo_mode_warning": (None if TENANTS.configured or
                    os.environ.get("SENTINEL_API_TOKEN") else
                    "LOCAL DEMO MODE: auth disabled, localhost only"),
                "tls": TLS_ENABLED,
            })
        elif self.path == "/health/live":
            self._send_json(200, {"status": "alive"})
        elif self.path == "/health/ready":
            ready = PIPELINE is not None
            self._send_json(200 if ready else 503, {
                "status": "ready" if ready else "not_ready",
                "model_version": getattr(PIPELINE, "version", None),
                "tls": TLS_ENABLED,
                "auth_mode": ("tenancy" if TENANTS.configured else
                              "legacy" if os.environ.get("SENTINEL_API_TOKEN")
                              else "demo")})
        elif self.path == "/ops/metrics":
            if not self._require("viewer"):
                return
            with LIVE_LOCK:
                sessions = [_live_status(t) for t in list(LIVE_SESSIONS)]
            self._send_json(200, OPS.snapshot(
                model_version=getattr(PIPELINE, "version", None),
                shadow=SHADOW.status(), live_sessions=sessions))
        elif self.path == "/auth/me":
            if not self._require("viewer"):
                return
            self._send_json(200, self._principal().public())
        elif self.path == "/admin/tenants":
            if not self._require("admin"):
                return
            self._send_json(200, {"tenants": TENANTS.list_tenants()})
        elif self.path == "/metrics":
            if not self._require("viewer"):
                return
            report_file = BASE_DIR / "reports/m2_multi_horizon_metrics.json"
            if report_file.exists():
                payload = {"metrics": json.loads(report_file.read_text())}
                champ = BASE_DIR / "models/champion/manifest.json"
                if champ.exists():
                    payload["champion"] = json.loads(champ.read_text())
                for key, name in (("calibration_leadtime", "calibration_leadtime.json"),
                                  ("challenger_benchmark", "challenger_benchmark.json"),
                                  ("family_mitre", "family_mitre_metrics.json"),
                                  ("gnn_challenger", "gnn_challenger.json"),
                                  ("multiseed_benchmark", "multiseed_benchmark.json"),
                                  ("challenger_batch2", "challenger_batch2.json"),
                                  ("quiet_host_packet", "quiet_host_packet_features.json"),
                                  ("gru_programme", "gru_programme.json"),
                                  ("host_programme", "host_programme.json"),
                                  ("own_formulation", "own_formulation.json"),
                                  ("coverage_feature_retest", "coverage_feature_retest.json"),
                                  ("calibration_regime", "calibration_regime.json"),
                                  ("cross_dataset_r5", "cross_dataset_r5.json"),
                                  ("full_coverage_retrain", "full_coverage_retrain.json"),
                                  ("packet_feature_retrain", "packet_feature_retrain.json"),
                                  ("world_model_w2", "world_model_w2.json"),
                                  ("world_model_v2", "world_model_v2.json"),
                                  ("world_model_v3", "world_model_v3.json"),
                                  ("world_model_v4", "world_model_v4.json"),
                                  ("world_model_v5", "world_model_v5.json"),
                                  ("ensemble_blend", "ensemble_blend.json"),
                                  ("operating_point_fix", "operating_point_fix.json"),
                                  ("lofo_detached_v6", "lofo_detached_v6.json"),
                                  ("lofo_operating_curve", "lofo_operating_curve.json"),
                                  ("threshold_crossfit", "threshold_crossfit.json"),
                                  ("protocol_audit", "protocol_audit.json"),
                                  ("live_parity", "live_parity.json"),
                                  ("precursor_verdict", "precursor_verdict.json"),
                                  ("stage_progression", "stage_progression.json"),
                                  ("ddos_external", "ddos_external.json"),
                                  ("cross_dataset_w4", "cross_dataset_w4.json"),
                                  ("calibration_adaptive", "calibration_adaptive.json"),
                                  ("final_test_run", "final_test_run.json")):
                    extra = BASE_DIR / "reports" / name
                    if extra.exists():
                        payload[key] = json.loads(extra.read_text())
                self._send_json(200, payload)
            else:
                self._send_json(404, {"error": "Metrics not found."})
        elif urlparse(self.path).path == "/replay":
            if not self._require("viewer"):
                return
            qs = parse_qs(urlparse(self.path).query)
            day = qs.get("day", [""])[0]
            allowed = {"Wednesday-28-02-2018", "Thursday-01-03-2018", "Friday-02-03-2018",
                       "Thursday-22-02-2018", "Friday-23-02-2018"}
            if day not in allowed:
                self._send_json(400, {"error": "Unknown replay day.", "days": sorted(allowed)})
                return
            try:
                start = max(0, int(qs.get("start", ["0"])[0]))
                count = min(200, max(1, int(qs.get("count", ["60"])[0])))
            except ValueError:
                self._send_json(400, {"error": "Invalid start/count."})
                return
            path = BASE_DIR / "data/sequences_unified" / f"{day}_TrafficForML_CICFlowMeter.npz"
            if not path.exists():
                self._send_json(404, {"error": "Replay data not built on this server."})
                return
            with np.load(path) as d:
                X = np.asarray(d["X"])[start:start + count]
                y = np.asarray(d["y_attack_h1"])[start:start + count]
                ts = np.asarray(d["timestamps"])[start:start + count]
            self._send_json(200, {
                "day": day, "start": start, "count": int(len(X)),
                "sequences": np.nan_to_num(X).tolist(),
                "truth_attack_30s": [int(v) for v in y],
                "timestamps": [str(v) for v in ts],
            })
        elif self.path == "/registry":
            if not self._require("viewer"):
                return
            self._send_json(200, {
                "champion_id": REGISTRY.data["champion_id"],
                "previous_champion_id": REGISTRY.data.get(
                    "previous_champion_id"),
                "entries": [{**e, "integrity": REGISTRY.verify(e)}
                            for e in REGISTRY.list_entries()]})
        elif self.path.startswith("/registry/"):
            if not self._require("viewer"):
                return
            model_id = self.path[len("/registry/"):]
            try:
                entry = REGISTRY.get(model_id)
                self._send_json(200, {**entry,
                                      "integrity": REGISTRY.verify(entry),
                                      "promotion_gate":
                                          REGISTRY.promotion_gate(entry)})
            except RegistryError as exc:
                self._send_json(404, {"error": str(exc)})
        elif self.path == "/shadow/status":
            if not self._require("viewer"):
                return
            self._send_json(200, SHADOW.status())
        elif self.path == "/live/status":
            if not self._require("viewer"):
                return
            with LIVE_LOCK:
                self._send_json(200, _live_status(self._principal().tenant_id))
        elif self.path == "/live/forecast":
            if not self._require("viewer"):
                return
            if self._rate_limited():
                self._send_json(429, {"error": "Rate limit exceeded."})
                return
            tenant_id = self._principal().tenant_id
            if not TENANTS.consume_forecast_quota(tenant_id):
                self._send_json(429, {"error": "Daily forecast quota exceeded."})
                return
            with LIVE_LOCK:
                builder = _session(tenant_id)["builder"]
                if builder is None:
                    self._send_json(409, {"error": "No live session. POST /live/start first."})
                    return
                window = builder.window()
                if window is None:
                    self._send_json(409, {"error": "Window not full yet (need 10 states).",
                                          "status": _live_status(tenant_id)})
                    return
                agg, host, masks = window
                try:
                    forecast = PIPELINE.predict(agg, host)
                except TypeError:
                    forecast = PIPELINE.predict(agg)
                    forecast.setdefault("model", {
                        "name": "LSTM-10 rollback",
                        "version": "lstm-10-rollback",
                        "degraded": host is None})
                SHADOW.observe(agg, host, forecast)
                OPS.record_forecast(forecast)
                forecast["live"] = {"source": _session(tenant_id)["source"],
                                    "host_masks": masks,
                                    "status": _live_status(tenant_id)}
                _audit_forecast(agg, forecast, tenant_id)
                self._send_json(200, forecast)
        else:
            self._send_json(404, {"error": "Endpoint not found."})

    def _read_json_body(self, max_bytes=MAX_BODY_BYTES):
        try:
            content_length = int(self.headers.get("Content-Length", 0))
        except ValueError:
            return None, (400, {"error": "Invalid Content-Length."})
        if content_length <= 0 or content_length > max_bytes:
            return None, (413, {"error": "Request body too large."})
        try:
            return json.loads(self.rfile.read(content_length).decode("utf-8")), None
        except (ValueError, UnicodeDecodeError):
            return None, (400, {"error": "Invalid JSON body."})

    def _live_post(self):
        if not self._require("operator"):
            return
        tenant_id = self._principal().tenant_id
        session = _session(tenant_id)
        if self._rate_limited():
            self._send_json(429, {"error": "Rate limit exceeded."})
            return
        payload, err = self._read_json_body(1024 * 1024)
        if err:
            self._send_json(*err)
            return
        try:
            with LIVE_LOCK:
                if self.path == "/live/start":
                    source = payload.get("source", "packets")
                    if source not in ("packets", "flows", "zeek", "cic"):
                        self._send_json(400, {"error": "source must be packets|flows|zeek|cic"})
                        return
                    # Stage 5 fail-safe: internal CIDRs are explicit
                    # live configuration. No silent training-network
                    # default on a live deployment (audit Section 6);
                    # missing/empty/malformed is a 400, never a
                    # quiet all-external classification.
                    if not payload.get("internal_cidrs"):
                        self._send_json(400, {
                            "error": "internal_cidrs is required for "
                                     "/live/start (explicit live "
                                     "configuration, no default)"})
                        return
                    session["builder"] = LiveStateBuilder(
                        internal_cidrs=payload["internal_cidrs"],
                        host_scope_cidrs=payload.get("host_scope_cidrs"),
                        aggregate_from_packets=payload.get(
                            "aggregate_from_packets", True),
                        host_stream_expected=source in ("packets", "zeek"))
                    session["source"] = source
                    session["started_at"] = time.strftime(
                        "%Y-%m-%dT%H:%M:%SZ", time.gmtime())
                    self._send_json(200, _live_status(tenant_id))
                elif self.path == "/live/stop":
                    builder = session["builder"]
                    if builder is not None:
                        builder.flush()
                    status = _live_status(tenant_id)
                    session["builder"] = None
                    session["source"] = None
                    self._send_json(200, {"stopped": True, "final": status})
                elif self.path == "/live/ingest":
                    builder = session["builder"]
                    if builder is None:
                        self._send_json(409, {"error": "No live session."})
                        return
                    packets = payload.get("packets", [])
                    flows = payload.get("flows", [])
                    if len(packets) + len(flows) > MAX_INGEST_ITEMS:
                        self._send_json(413, {"error": "Too many items per ingest."})
                        return
                    for pkt in packets:
                        builder.ingest_packet(
                            float(pkt["ts"]), str(pkt["src"]), str(pkt["dst"]),
                            int(pkt.get("sport", 0)), int(pkt.get("dport", 0)),
                            int(pkt.get("proto", 0)),
                            int(pkt.get("frame_len", 0)),
                            int(pkt.get("flags", 0)), int(pkt.get("seq", 0)),
                            pkt.get("payload_len"))
                    for fl in flows:
                        builder.ingest_flow(FlowRecord(**{
                            k: fl[k] for k in fl
                            if k in FlowRecord.__dataclass_fields__}))
                    if payload.get("flush"):
                        builder.flush()
                    self._send_json(200, _live_status(tenant_id))
                elif self.path == "/live/replay":
                    builder = session["builder"]
                    if builder is None:
                        self._send_json(409, {"error": "No live session."})
                        return
                    kind = payload.get("kind", "pcap_sample")
                    if kind == "pcap_sample":
                        paths = sorted((BASE_DIR / "data/pcap_sample")
                                       .glob("*.pcap"))
                        if not paths:
                            self._send_json(404, {"error": "No sample pcaps on server."})
                            return
                        cap = min(int(payload.get("max_packets", 200000)),
                                  2000000)
                        n = 0
                        for pkt in merge_sorted_packets(paths):
                            builder.ingest_packet(*pkt)
                            n += 1
                            if n >= cap:
                                break
                    elif kind == "cic_day":
                        day = payload.get("day", "")
                        if day not in LIVE_REPLAY_DAYS:
                            self._send_json(400, {"error": "Unknown day.",
                                                  "days": sorted(LIVE_REPLAY_DAYS)})
                            return
                        path = (BASE_DIR / "data/raw/CIC-IDS2018"
                                / f"{day}_TrafficForML_CICFlowMeter.csv")
                        if not path.exists():
                            self._send_json(404, {"error": "Day data not on server."})
                            return
                        cap = min(int(payload.get("max_flows", 200000)),
                                  2000000)
                        n = 0
                        for rec in cic_csv_records(path):
                            builder.ingest_flow(rec)
                            n += 1
                            if n >= cap:
                                break
                    else:
                        self._send_json(400, {"error": "kind must be pcap_sample|cic_day"})
                        return
                    if payload.get("flush", True):
                        builder.flush()
                    self._send_json(200, _live_status(tenant_id))
                else:
                    self._send_json(404, {"error": "Endpoint not found."})
        except (ValueError, TypeError, KeyError) as exc:
            self._send_json(400, {"error": f"Invalid live request: {exc}"})
        except Exception:
            self._send_json(500, {"error": "Internal error."})

    def _do_POST(self):
        if self.path.startswith("/admin/"):
            if not self._require("admin"):
                return
            if self._rate_limited():
                self._send_json(429, {"error": "Rate limit exceeded."})
                return
            payload, err = self._read_json_body()
            if err:
                self._send_json(*err)
                return
            try:
                if self.path == "/admin/tenants":
                    self._send_json(201, TENANTS.create_tenant(
                        payload["tenant_id"], payload.get("name", ""),
                        payload.get("rate_per_minute", 120),
                        payload.get("daily_forecast_quota", 100000)))
                elif self.path == "/admin/keys":
                    self._send_json(201, TENANTS.create_key(
                        payload["tenant_id"], payload["role"],
                        payload.get("label", "")))
                elif self.path == "/admin/keys/revoke":
                    self._send_json(200, TENANTS.revoke_key(
                        payload["tenant_id"], payload["prefix"]))
                else:
                    self._send_json(404, {"error": "Endpoint not found."})
            except (KeyError, ValueError) as exc:
                self._send_json(400, {"error": str(exc)})
        elif self.path.startswith("/registry/") or self.path == "/shadow/config":
            role = "operator" if self.path == "/shadow/config" else "admin"
            if not self._require(role):
                return
            if self._rate_limited():
                self._send_json(429, {"error": "Rate limit exceeded."})
                return
            payload, err = self._read_json_body()
            if err:
                self._send_json(*err)
                return
            try:
                with REGISTRY_LOCK:
                    if self.path == "/registry/promote":
                        result = REGISTRY.promote(
                            payload["model_id"],
                            actor=f"{self._principal().tenant_id}:{self._principal().role}",
                            reason=payload.get("reason", ""))
                        _reload_pipeline_from_registry()
                        self._send_json(200, result)
                    elif self.path == "/registry/rollback":
                        result = REGISTRY.rollback(
                            actor=f"{self._principal().tenant_id}:{self._principal().role}",
                            reason=payload.get("reason", ""))
                        _reload_pipeline_from_registry()
                        self._send_json(200, result)
                    elif self.path == "/registry/register":
                        self._send_json(200, REGISTRY.register(payload))
                    elif self.path == "/shadow/config":
                        self._send_json(200, SHADOW.configure(
                            payload.get("model_id"),
                            payload.get("sample_rate", 1.0)))
                    else:
                        self._send_json(404, {"error": "Endpoint not found."})
            except RegistryError as exc:
                self._send_json(409, {"error": str(exc)})
            except (KeyError, TypeError, ValueError) as exc:
                self._send_json(400, {"error": f"Invalid request: {exc}"})
        elif self.path.startswith("/live/"):
            self._live_post()
        elif self.path == "/forecast":
            if not self._require("viewer"):
                return
            if not TENANTS.consume_forecast_quota(self._principal().tenant_id):
                self._send_json(429, {"error": "Daily forecast quota exceeded."})
                return
            if self._rate_limited():
                self._send_json(429, {"error": "Rate limit exceeded."})
                return
            try:
                content_length = int(self.headers.get("Content-Length", 0))
            except ValueError:
                self._send_json(400, {"error": "Invalid Content-Length."})
                return
            if content_length <= 0 or content_length > MAX_BODY_BYTES:
                self._send_json(413, {"error": "Request body too large."})
                return
            body = self.rfile.read(content_length)
            try:
                payload = json.loads(body.decode("utf-8"))
                # Expects a 10x24 array of historical states
                if "sequence" not in payload:
                    self._send_json(400, {"error": "Missing 'sequence' field in request body. Must be (10, 24) array."})
                    return
                seq = np.asarray(payload["sequence"], dtype=np.float32)
                if seq.shape != (10, 24):
                    self._send_json(400, {"error": f"Invalid sequence shape: expected (10, 24), got {seq.shape}"})
                    return
                if not np.isfinite(seq).all():
                    self._send_json(400, {"error": "Sequence contains non-finite values."})
                    return
                host = payload.get("host_features")
                try:
                    forecast = PIPELINE.predict(seq, host)
                except TypeError:
                    forecast = PIPELINE.predict(seq)
                    forecast.setdefault("model", {
                        "name": "LSTM-10 rollback",
                        "version": "lstm-10-rollback", "degraded": False})
                SHADOW.observe(seq, host, forecast)
                OPS.record_forecast(forecast)
                _audit_forecast(seq, forecast, self._principal().tenant_id)
                self._send_json(200, forecast)
            except (ValueError, TypeError, json.JSONDecodeError):
                self._send_json(400, {"error": "Invalid request body."})
            except Exception:
                self._send_json(500, {"error": "Internal error."})
        else:
            self._send_json(404, {"error": "Endpoint not found."})


def run_server(port=8080, host=""):
    global PIPELINE
    # Flexible argument parsing if host and port are swapped
    if isinstance(port, str) and not port.isdigit():
        host, port = port, (host if isinstance(host, int) else 8080)
    port = int(port)
    host = str(host)

    problems = validate_startup_config(
        tenants_configured=TENANTS.configured,
        tls_cert=os.environ.get("SENTINEL_TLS_CERT", ""),
        tls_key=os.environ.get("SENTINEL_TLS_KEY", ""), host=host)
    if problems:
        for problem in problems:
            log_json("startup_config_error", problem=problem)
        raise SystemExit("Refusing to start (fail-closed): "
                         + "; ".join(problems))
    print(f"Initializing SentinelGraph Inference Engine...")
    # Champion by default; SENTINEL_MODEL=lstm is the tested rollback.
    if os.environ.get("SENTINEL_MODEL", "champion").lower() == "lstm":
        PIPELINE = ForecastEngine()
        print("Serving rollback LSTM-10 (SENTINEL_MODEL=lstm)")
    else:
        entry = _reload_pipeline_from_registry()
        print(f"Serving champion {entry['id']} ({PIPELINE.version})")
    if SHADOW.model_id:
        print(f"Shadow scoring: {SHADOW.model_id} "
              f"sample_rate={SHADOW.sample_rate} "
              f"enabled={SHADOW.status()['enabled']}")
    global TLS_ENABLED
    cert = os.environ.get("SENTINEL_TLS_CERT", "")
    key = os.environ.get("SENTINEL_TLS_KEY", "")
    if not TENANTS.configured and not os.environ.get("SENTINEL_API_TOKEN"):
        print("WARNING: LOCAL DEMO MODE - auth disabled, localhost only. "
              "Create tenants (scripts/manage_tenants.py) for real use.")
    server_address = (host, port)
    ThreadingHTTPServer.allow_reuse_address = True
    httpd = ThreadingHTTPServer(server_address, SentinelRequestHandler)
    scheme = "http"
    if cert and key:
        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        ctx.minimum_version = ssl.TLSVersion.TLSv1_2
        ctx.load_cert_chain(cert, key)
        httpd.socket = ctx.wrap_socket(httpd.socket, server_side=True)
        TLS_ENABLED = True
        scheme = "https"
    elif host not in ("", "127.0.0.1", "localhost"):
        print("WARNING: serving plain HTTP on a non-localhost bind. "
              "Set SENTINEL_TLS_CERT/SENTINEL_TLS_KEY or use a TLS "
              "reverse proxy (see docs/deployment.md).")
    log_json("startup", port=port, scheme=scheme,
             model_version=getattr(PIPELINE, "version", None),
             env=os.environ.get("SENTINEL_ENV", "demo"),
             auth_mode=("tenancy" if TENANTS.configured else
                        "legacy" if os.environ.get("SENTINEL_API_TOKEN")
                        else "demo"))
    print(f"SentinelGraph REST API Server listening on port {port}...")
    print(f"  Intelligence Platform: {scheme}://localhost:{port}/app/")
    print(f"  Health Check:          {scheme}://localhost:{port}/health")
    print(f"  Forecast Endpoint:     POST http://localhost:{port}/forecast")
    print(f"  Metrics Endpoint:      http://localhost:{port}/metrics")
    httpd.serve_forever()


if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else int(os.environ.get("PORT", "8080"))
    run_server(port=port)

