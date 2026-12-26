"""Phase 4: tenancy, RBAC matrix, key lifecycle, TLS smoke."""
import json
import os
import ssl
import subprocess
import sys
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.api.auth import TenantStore  # noqa: E402


@pytest.fixture()
def store(tmp_path):
    s = TenantStore(tmp_path / "tenants.json")
    s.create_tenant("acme")
    s.create_tenant("globex")
    return s


def test_key_shown_once_hashed_at_rest(store, tmp_path):
    created = store.create_key("acme", "admin", "owner")
    raw = (tmp_path / "tenants.json").read_text()
    assert created["api_key"] not in raw
    assert created["api_key"].split(".")[1] not in raw
    principal = store.authenticate(f"Bearer {created['api_key']}")
    assert principal.tenant_id == "acme" and principal.role == "admin"


def test_revoked_and_wrong_keys_rejected(store):
    created = store.create_key("acme", "viewer")
    assert store.authenticate("Bearer sgk_deadbeef.wrong") is None
    store.revoke_key("acme", created["prefix"])
    assert store.authenticate(f"Bearer {created['api_key']}") is None


def test_role_ordering(store):
    viewer = store.authenticate(
        "Bearer " + store.create_key("acme", "viewer")["api_key"])
    operator = store.authenticate(
        "Bearer " + store.create_key("acme", "operator")["api_key"])
    assert viewer.can("viewer") and not viewer.can("operator")
    assert operator.can("operator") and not operator.can("admin")


def test_quota(store):
    store.create_tenant("tiny", daily_forecast_quota=2)
    assert store.consume_forecast_quota("tiny")
    assert store.consume_forecast_quota("tiny")
    assert not store.consume_forecast_quota("tiny")
    assert store.consume_forecast_quota("acme")  # other tenant unaffected


class _FakePipeline:
    device = "cpu"
    version = "test"

    def predict(self, seq, host=None):
        return {"forecast_horizons": {"30s": 0.1},
                "early_warning": {"status": "NORMAL"},
                "model": {"name": "fake", "degraded": host is None}}


@pytest.fixture()
def api(tmp_path, monkeypatch):
    tenants_file = tmp_path / "tenants.json"
    seed = TenantStore(tenants_file)
    seed.create_tenant("acme")
    seed.create_tenant("globex")
    keys = {}
    for tenant in ("acme", "globex"):
        for role in ("admin", "operator", "viewer"):
            keys[(tenant, role)] = seed.create_key(tenant, role)["api_key"]
    monkeypatch.setenv("SENTINEL_TENANTS_FILE", str(tenants_file))
    monkeypatch.delenv("SENTINEL_API_TOKEN", raising=False)
    import importlib
    import src.api.server as server
    importlib.reload(server)
    server.PIPELINE = _FakePipeline()
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), server.SentinelRequestHandler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}", keys, server
    httpd.shutdown()


def _call(base, method, path, key=None, body=None):
    req = urllib.request.Request(base + path, method=method)
    if key:
        req.add_header("Authorization", f"Bearer {key}")
    data = None
    if body is not None:
        data = json.dumps(body).encode()
        req.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(req, data=data, timeout=10) as res:
            return res.status, json.loads(res.read())
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read() or b"{}")


def test_rbac_matrix(api):
    base, keys, _ = api
    viewer, operator, admin = (keys[("acme", r)]
                               for r in ("viewer", "operator", "admin"))
    assert _call(base, "GET", "/auth/me")[0] == 401
    assert _call(base, "GET", "/auth/me", viewer)[1]["role"] == "viewer"
    # viewer: read + forecast ok, ingest/promote/admin forbidden
    assert _call(base, "GET", "/registry", viewer)[0] == 200
    seq = {"sequence": [[0.0] * 24 for _ in range(10)]}
    assert _call(base, "POST", "/forecast", viewer, seq)[0] == 200
    assert _call(base, "POST", "/live/start", viewer, {})[0] == 403
    assert _call(base, "POST", "/registry/promote", viewer,
                 {"model_id": "x"})[0] == 403
    assert _call(base, "POST", "/registry/rollback", viewer, {})[0] == 403
    assert _call(base, "GET", "/admin/tenants", viewer)[0] == 403
    # operator: ingest ok, tenant/key management + promote forbidden
    # Stage 5 fail-safe: internal_cidrs is explicit live config.
    assert _call(base, "POST", "/live/start", operator,
                 {"source": "flows"})[0] == 400
    assert _call(base, "POST", "/live/start", operator,
                 {"source": "flows",
                  "internal_cidrs": ["not-a-cidr"]})[0] == 400
    assert _call(base, "POST", "/live/start", operator,
                 {"source": "flows",
                  "internal_cidrs": ["10.0.0.0/8"]})[0] == 200
    assert _call(base, "POST", "/admin/tenants", operator,
                 {"tenant_id": "evil"})[0] == 403
    assert _call(base, "POST", "/admin/keys", operator,
                 {"tenant_id": "acme", "role": "admin"})[0] == 403
    assert _call(base, "POST", "/registry/promote", operator,
                 {"model_id": "x"})[0] == 403
    # admin: all surfaces reachable (promote gate may 409, not 403)
    assert _call(base, "GET", "/admin/tenants", admin)[0] == 200
    status, created = _call(base, "POST", "/admin/keys", admin,
                            {"tenant_id": "acme", "role": "viewer"})
    assert status == 201 and created["api_key"].startswith("sgk_")
    assert _call(base, "POST", "/registry/promote", admin,
                 {"model_id": "gru10-challenger"})[0] in (200, 409)


def test_cross_tenant_live_isolation(api):
    base, keys, _ = api
    acme_op, globex_viewer = keys[("acme", "operator")], keys[("globex", "viewer")]
    assert _call(base, "POST", "/live/start", acme_op,
                 {"source": "flows",
                  "internal_cidrs": ["10.0.0.0/8"]})[0] == 200
    status, body = _call(base, "GET", "/live/status", globex_viewer)
    assert status == 200 and body["active"] is False
    assert body["tenant_id"] == "globex"
    status, body = _call(base, "GET", "/live/status", keys[("acme", "viewer")])
    assert body["active"] is True and body["tenant_id"] == "acme"


def test_demo_mode_labelled(tmp_path, monkeypatch):
    monkeypatch.setenv("SENTINEL_TENANTS_FILE", str(tmp_path / "none.json"))
    monkeypatch.delenv("SENTINEL_API_TOKEN", raising=False)
    store = TenantStore(tmp_path / "none.json")
    principal = store.authenticate("")
    assert principal.mode == "demo" and principal.public()["demo_mode"]


def test_tls_smoke(tmp_path):
    cert_dir = tmp_path / "tls"
    subprocess.run(["bash", "scripts/gen_dev_cert.sh", str(cert_dir)],
                   check=True, capture_output=True,
                   cwd=Path(__file__).resolve().parent.parent)
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    ctx.minimum_version = ssl.TLSVersion.TLSv1_2
    ctx.load_cert_chain(cert_dir / "cert.pem", cert_dir / "key.pem")
    import src.api.server as server
    server.PIPELINE = _FakePipeline()
    server.TLS_ENABLED = True
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), server.SentinelRequestHandler)
    httpd.socket = ctx.wrap_socket(httpd.socket, server_side=True)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        client = ssl.create_default_context()
        client.check_hostname = False
        client.verify_mode = ssl.CERT_NONE
        url = f"https://127.0.0.1:{httpd.server_address[1]}/health"
        with urllib.request.urlopen(url, context=client, timeout=10) as res:
            assert res.status == 200
            assert "max-age=31536000" in res.headers["Strict-Transport-Security"]
            assert res.headers["X-Content-Type-Options"] == "nosniff"
    finally:
        httpd.shutdown()
        server.TLS_ENABLED = False
