"""Operational monitoring: in-process counters, latency, risk drift.

Deliberately dependency-free. Exposed via GET /ops/metrics (viewer+).
Alert rules are documented in docs/deployment.md; this module computes
the signals those rules consume. No raw traffic or secrets are recorded.
"""
from __future__ import annotations

import json
import math
import os
import sys
import threading
import time
from collections import Counter, defaultdict, deque

LATENCY_BUCKETS_MS = (10, 50, 100, 250, 500, 1000, 2500, 5000)
RISK_BUCKETS = (0.1, 0.25, 0.4, 0.55, 0.7, 0.85, 0.95)
# Training/test prevalence reference for drift signal (ADR-0019 test 0.386;
# alert-rate reference is threshold-dependent, documented in runbook).
REFERENCE_ALERT_RATE = 0.20


def log_json(event: str, **fields) -> None:
    """Structured JSON log line to stderr (journald/docker collect it)."""
    record = {"ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
              "event": event, **fields}
    print(json.dumps(record, default=str), file=sys.stderr, flush=True)


class OpsMetrics:
    def __init__(self, started_at: float | None = None):
        self._lock = threading.Lock()
        self.started_at = started_at or time.time()
        self.requests: Counter = Counter()          # (method, endpoint, status)
        self.requests_by_tenant: Counter = Counter()
        self.latency_count: Counter = Counter()     # endpoint -> n
        self.latency_sum_ms: defaultdict = defaultdict(float)
        self.latency_buckets: dict[str, Counter] = defaultdict(Counter)
        self.forecasts = 0
        self.forecast_alerts = 0
        self.forecast_degraded = 0
        self.risk_buckets: Counter = Counter()
        self.risk_recent: deque = deque(maxlen=1000)
        self.errors_5xx = 0

    def record_request(self, method: str, endpoint: str, status: int,
                       latency_ms: float, tenant_id: str = "anon") -> None:
        with self._lock:
            self.requests[(method, endpoint, int(status))] += 1
            self.requests_by_tenant[tenant_id] += 1
            self.latency_count[endpoint] += 1
            self.latency_sum_ms[endpoint] += latency_ms
            for bucket in LATENCY_BUCKETS_MS:
                if latency_ms <= bucket:
                    self.latency_buckets[endpoint][str(bucket)] += 1
                    break
            else:
                self.latency_buckets[endpoint]["+Inf"] += 1
            if status >= 500:
                self.errors_5xx += 1

    def record_forecast(self, forecast: dict) -> None:
        horizons = forecast.get("forecast_horizons") or {}
        risk = horizons.get("30s_ahead")
        alert = (forecast.get("early_warning", {}).get("status")
                 not in (None, "NORMAL"))
        degraded = bool((forecast.get("model") or {}).get("degraded"))
        with self._lock:
            self.forecasts += 1
            self.forecast_alerts += int(alert)
            self.forecast_degraded += int(degraded)
            if isinstance(risk, (int, float)) and math.isfinite(risk):
                self.risk_recent.append(float(risk))
                for bucket in RISK_BUCKETS:
                    if risk <= bucket:
                        self.risk_buckets[str(bucket)] += 1
                        break
                else:
                    self.risk_buckets["1.0"] += 1

    def snapshot(self, *, model_version=None, shadow=None,
                 live_sessions=None) -> dict:
        with self._lock:
            total = sum(self.requests.values())
            errors = sum(n for (_, _, s), n in self.requests.items()
                         if s >= 500)
            client_errors = sum(n for (_, _, s), n in self.requests.items()
                                if 400 <= s < 500)
            latency = {}
            for endpoint, n in self.latency_count.items():
                latency[endpoint] = {
                    "count": n,
                    "mean_ms": round(self.latency_sum_ms[endpoint] / n, 2)
                    if n else None,
                    "buckets_ms": dict(self.latency_buckets[endpoint]),
                }
            alert_rate = (self.forecast_alerts / self.forecasts
                          if self.forecasts else None)
            degraded_rate = (self.forecast_degraded / self.forecasts
                             if self.forecasts else None)
            mean_risk = (sum(self.risk_recent) / len(self.risk_recent)
                         if self.risk_recent else None)
            signals = {
                "error_rate_5xx": (errors / total) if total else None,
                "alert_rate": alert_rate,
                "alert_rate_reference": REFERENCE_ALERT_RATE,
                "alert_rate_drift": (abs(alert_rate - REFERENCE_ALERT_RATE)
                                     if alert_rate is not None else None),
                "degraded_rate": degraded_rate,
                "mean_risk_30s_recent": mean_risk,
            }
            alerts = []
            if total >= 20 and signals["error_rate_5xx"] > 0.05:
                alerts.append("error_rate_5xx>5%")
            if self.forecasts >= 20 and degraded_rate is not None \
                    and degraded_rate > 0.5:
                alerts.append("degraded_rate>50%")
            if self.forecasts >= 50 and signals["alert_rate_drift"] \
                    is not None and signals["alert_rate_drift"] > 0.25:
                alerts.append("alert_rate_drift>0.25_vs_reference")
            shadow_block = None
            if shadow is not None:
                counters = shadow.get("counters", {})
                agree = counters.get("alert_agree", 0)
                disagree = counters.get("alert_disagree", 0)
                denom = agree + disagree
                shadow_block = {
                    "enabled": shadow.get("enabled"),
                    "model_id": shadow.get("model_id"),
                    "counters": counters,
                    "alert_agreement_rate": (agree / denom) if denom else None,
                    "mean_abs_risk_delta_30s":
                        shadow.get("mean_abs_risk_delta_30s"),
                }
                if denom >= 20 and shadow_block["alert_agreement_rate"] < 0.8:
                    alerts.append("shadow_alert_agreement<80%")
            return {
                "uptime_s": round(time.time() - self.started_at, 1),
                "model_version": model_version,
                "requests_total": total,
                "requests_by_endpoint_status": [
                    {"method": m, "endpoint": e, "status": s, "count": n}
                    for (m, e, s), n in sorted(self.requests.items())],
                "requests_by_tenant": dict(self.requests_by_tenant),
                "errors_5xx": errors,
                "client_errors_4xx": client_errors,
                "latency_by_endpoint": latency,
                "forecasts": self.forecasts,
                "forecast_alerts": self.forecast_alerts,
                "forecast_degraded": self.forecast_degraded,
                "risk_30s_buckets": dict(self.risk_buckets),
                "signals": signals,
                "active_alert_rules": alerts,
                "shadow": shadow_block,
                "live_sessions": live_sessions or [],
            }


def validate_startup_config(*, tenants_configured: bool, tls_cert: str,
                            tls_key: str, host: str) -> list[str]:
    """Fail-closed production validation. Returns list of problems.

    SENTINEL_ENV=production requires tenancy auth and TLS (in-process or
    declared trusted proxy). Demo must be explicit in prod-like binds.
    """
    env = os.environ.get("SENTINEL_ENV", "demo").lower()
    problems: list[str] = []
    if env not in ("demo", "production"):
        problems.append(f"SENTINEL_ENV must be demo|production, got {env!r}")
        return problems
    if env == "production":
        if not tenants_configured:
            problems.append(
                "production requires tenant keys "
                "(scripts/manage_tenants.py); demo/legacy token refused")
        behind_proxy = os.environ.get(
            "SENTINEL_BEHIND_TLS_PROXY", "").lower() in ("1", "true", "yes")
        if bool(tls_cert) != bool(tls_key):
            problems.append("SENTINEL_TLS_CERT and SENTINEL_TLS_KEY "
                            "must be set together")
        elif not tls_cert and not behind_proxy:
            problems.append(
                "production requires TLS: set SENTINEL_TLS_CERT/KEY or "
                "SENTINEL_BEHIND_TLS_PROXY=1 behind a TLS reverse proxy")
        if os.environ.get("SENTINEL_API_TOKEN"):
            problems.append("legacy SENTINEL_API_TOKEN must be unset "
                            "in production (use tenant keys)")
    return problems
