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
import numpy as np

MAX_BODY_BYTES = 256 * 1024
RATE_LIMIT_PER_MINUTE = 120
_rate_buckets: dict[str, deque] = defaultdict(deque)

BASE_DIR = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(BASE_DIR))

from src.pipeline.champion import ChampionEngine
from src.pipeline.m2_inference import ForecastEngine

PIPELINE = None


def _audit_forecast(seq, forecast) -> None:
    """Append-only forecast audit log: input hash + outcome, never raw traffic."""
    try:
        log_dir = BASE_DIR / "logs"
        log_dir.mkdir(exist_ok=True)
        entry = {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "input_sha256": hashlib.sha256(np.asarray(seq, dtype=np.float32).tobytes()).hexdigest(),
            "risk_by_horizon": forecast.get("forecast_horizons"),
            "alert": forecast.get("early_warning", {}).get("status"),
            "model": forecast.get("model"),
        }
        with open(log_dir / "forecast_audit.jsonl", "a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry) + "\n")
    except Exception:
        pass  # audit failure must not break forecasting; surfaced via log absence


class SentinelRequestHandler(BaseHTTPRequestHandler):
    def _authorized(self) -> bool:
        token = os.environ.get("SENTINEL_API_TOKEN", "")
        if not token:
            return True  # local demo mode; set SENTINEL_API_TOKEN to require auth
        supplied = self.headers.get("Authorization", "")
        return hmac.compare_digest(supplied, f"Bearer {token}")

    def _rate_limited(self) -> bool:
        now = time.monotonic()
        bucket = _rate_buckets[self.client_address[0]]
        while bucket and now - bucket[0] > 60:
            bucket.popleft()
        if len(bucket) >= RATE_LIMIT_PER_MINUTE:
            return True
        bucket.append(now)
        return False

    def _send_json(self, status_code, data):
        self.send_response(status_code)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(json.dumps(data, indent=2).encode("utf-8"))

    def do_GET(self):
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
            })
        elif self.path == "/metrics":
            if not self._authorized():
                self._send_json(401, {"error": "Unauthorized."})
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
                                  ("cross_dataset_r5", "cross_dataset_r5.json")):
                    extra = BASE_DIR / "reports" / name
                    if extra.exists():
                        payload[key] = json.loads(extra.read_text())
                self._send_json(200, payload)
            else:
                self._send_json(404, {"error": "Metrics not found."})
        elif urlparse(self.path).path == "/replay":
            if not self._authorized():
                self._send_json(401, {"error": "Unauthorized."})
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
        else:
            self._send_json(404, {"error": "Endpoint not found."})

    def do_POST(self):
        if self.path == "/forecast":
            if not self._authorized():
                self._send_json(401, {"error": "Unauthorized."})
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
                if isinstance(PIPELINE, ChampionEngine):
                    forecast = PIPELINE.predict(seq, host)
                else:
                    forecast = PIPELINE.predict(seq)
                    forecast["model"] = {"name": "LSTM-10 rollback",
                                         "version": "lstm-10-rollback",
                                         "degraded": False}
                _audit_forecast(seq, forecast)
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

    print(f"Initializing SentinelGraph Inference Engine...")
    # Champion by default; SENTINEL_MODEL=lstm is the tested rollback.
    if os.environ.get("SENTINEL_MODEL", "champion").lower() == "lstm":
        PIPELINE = ForecastEngine()
        print("Serving rollback LSTM-10 (SENTINEL_MODEL=lstm)")
    else:
        PIPELINE = ChampionEngine()
        print(f"Serving champion {PIPELINE.version}")
    server_address = (host, port)
    ThreadingHTTPServer.allow_reuse_address = True
    httpd = ThreadingHTTPServer(server_address, SentinelRequestHandler)
    print(f"SentinelGraph REST API Server listening on port {port}...")
    print(f"  Intelligence Platform: http://localhost:{port}/app/")
    print(f"  Health Check:          http://localhost:{port}/health")
    print(f"  Forecast Endpoint:     POST http://localhost:{port}/forecast")
    print(f"  Metrics Endpoint:      http://localhost:{port}/metrics")
    httpd.serve_forever()


if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8080
    run_server(port=port)

