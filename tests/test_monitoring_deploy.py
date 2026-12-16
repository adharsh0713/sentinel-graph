import os
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.api.monitoring import OpsMetrics, validate_startup_config
from scripts.backup_restore import backup, restore, verify


class TestOpsMetrics(unittest.TestCase):
    def test_snapshot_signals_and_alerts(self):
        ops = OpsMetrics()
        for _ in range(30):
            ops.record_request("POST", "/forecast", 200, 120, "acme")
            ops.record_forecast({
                "forecast_horizons": {"30s_ahead": 0.9},
                "early_warning": {"status": "CRITICAL"},
                "model": {"degraded": True}})
        snap = ops.snapshot(model_version="v1",
                             shadow={"enabled": True, "model_id": "g",
                                     "counters": {"alert_agree": 2,
                                                  "alert_disagree": 18},
                                     "mean_abs_risk_delta_30s": 0.4})
        self.assertEqual(snap["requests_total"], 30)
        self.assertEqual(snap["requests_by_tenant"]["acme"], 30)
        self.assertEqual(snap["signals"]["degraded_rate"], 1.0)
        self.assertIn("degraded_rate>50%", snap["active_alert_rules"])
        self.assertIn("shadow_alert_agreement<80%",
                      snap["active_alert_rules"])
        self.assertEqual(
            snap["latency_by_endpoint"]["/forecast"]["buckets_ms"]["250"],
            30)


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


class TestOpsStatusRecording(unittest.TestCase):
    """Regression: non-JSON paths (redirect/SPA/assets) were recorded
    as the 500 default in /ops/metrics and could trip the 5xx alert."""

    def test_static_and_redirect_statuses_recorded(self):
        import src.api.server as server
        server.OPS = OpsMetrics()
        httpd = ThreadingHTTPServer(("127.0.0.1", 0),
                                    server.SentinelRequestHandler)
        thread = threading.Thread(target=httpd.serve_forever, daemon=True)
        thread.start()
        base = f"http://127.0.0.1:{httpd.server_address[1]}"
        opener = urllib.request.build_opener(_NoRedirect)
        try:
            for path in ("/", "/app/", "/health/live",
                         "/assets/definitely-missing.js"):
                try:
                    with opener.open(base + path, timeout=10) as res:
                        res.read()
                except urllib.error.HTTPError as exc:
                    exc.read()
            snap = server.OPS.snapshot(model_version="test")
        finally:
            httpd.shutdown()
        recorded = {(r["endpoint"], r["status"])
                    for r in snap["requests_by_endpoint_status"]}
        self.assertIn(("/", 302), recorded)
        self.assertIn(("/health/live", 200), recorded)
        self.assertIn(("/assets/{file}", 404), recorded)
        # /app/ is 200 with a frontend build, 404 JSON without; either
        # way it must not be recorded as 500.
        self.assertTrue({("/app/", 200), ("/app/", 404)} & recorded)
        self.assertEqual(snap["errors_5xx"], 0)


class TestStartupValidation(unittest.TestCase):
    def test_production_fail_closed(self):
        with mock.patch.dict(os.environ, {"SENTINEL_ENV": "production"},
                             clear=False):
            os.environ.pop("SENTINEL_BEHIND_TLS_PROXY", None)
            os.environ.pop("SENTINEL_API_TOKEN", None)
            problems = validate_startup_config(
                tenants_configured=False, tls_cert="", tls_key="",
                host="0.0.0.0")
            self.assertGreaterEqual(len(problems), 2)

    def test_production_ok_behind_proxy(self):
        with mock.patch.dict(os.environ,
                             {"SENTINEL_ENV": "production",
                              "SENTINEL_BEHIND_TLS_PROXY": "1"}):
            os.environ.pop("SENTINEL_API_TOKEN", None)
            self.assertEqual(validate_startup_config(
                tenants_configured=True, tls_cert="", tls_key="",
                host="127.0.0.1"), [])

    def test_demo_ok(self):
        with mock.patch.dict(os.environ, {"SENTINEL_ENV": "demo"}):
            self.assertEqual(validate_startup_config(
                tenants_configured=False, tls_cert="", tls_key="",
                host="127.0.0.1"), [])


class TestBackupRestore(unittest.TestCase):
    def test_round_trip_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "src"
            (root / "data").mkdir(parents=True)
            (root / "models" / "champion").mkdir(parents=True)
            (root / "logs").mkdir()
            (root / "data" / "tenants.json").write_text("{}")
            (root / "models" / "registry.json").write_text("{}")
            (root / "models" / "champion" / "manifest.json").write_text("{}")
            archive = backup(root=root, out=Path(tmp) / "b.tar.gz")
            self.assertTrue(verify(archive)["ok"])
            target = Path(tmp) / "dst"
            result = restore(archive, target=target)
            self.assertIn("data/tenants.json", result["restored"])
            with self.assertRaises(FileExistsError):
                restore(archive, target=target)


if __name__ == "__main__":
    unittest.main()
