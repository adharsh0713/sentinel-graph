"""Stage 5 live pipeline tests (synthetic traffic, fake model).

Covers: partial-flow aggregation, provisional emission, late events
without rewriting issued predictions (prediction/revision IDs),
corrections, capture interruption, missing heartbeat, stale sensor,
zero traffic under a fresh heartbeat, coverage masks (mixed),
missing != zero, invalid/explicit CIDR fail-safe, latency summary.
"""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.pipeline.live_ingestion import (  # noqa: E402
    FlowRecord, LiveStateBuilder, validate_cidrs)
from src.pipeline.live_pipeline import (  # noqa: E402
    LiveForecaster, SensorHealthTracker)

BASE = 1700000100.0  # 30 s aligned
CIDRS = ["172.31.0.0/16"]


class FakeModel:
    """Rollout-interface double: risk grows with aggregate volume."""

    def __init__(self, abstain=False):
        self.calls = []
        self._abstain = abstain

    def rollout(self, history, masks, trajectories=32, seed=0):
        self.calls.append((history.copy(), masks.copy()))
        volume = float(np.clip(history[:, 1].mean() / 100.0, 0, 0.9))
        risk = np.full(4, 0.05 + volume, np.float32)
        return SimpleNamespace(
            risk_mean=risk, onset_risk_mean=risk / 2,
            intensity_mean=risk / 3,
            abstain=np.full(4, self._abstain),
            degraded=bool((masks <= 0).any()),
            degraded_reason="host missing" if (masks <= 0).any() else "")


def make_forecaster(model=None, grace=0.0, lateness=0.0, **kw):
    builder = LiveStateBuilder(
        internal_cidrs=CIDRS, emit_grace_s=grace,
        allowed_lateness_s=lateness, host_stream_expected=True,
        retain_emitted_bins=40)
    return LiveForecaster(builder, model or FakeModel(),
                          internal_cidrs=CIDRS, **kw)


def packet(fc, ts, src="172.31.69.7", dst="8.8.8.8", sport=1234,
           dport=53, proto=17, frame=100, flags=0, seq=0, payload=58):
    return fc.ingest_packet(ts, src, dst, sport, dport, proto, frame,
                            flags, seq, payload)


def feed_bins(fc, n_bins, packets_per_bin=2, start_bin=0):
    records = []
    for b in range(start_bin, start_bin + n_bins):
        bin_start = BASE + b * 30
        fc.heartbeat("sensor", bin_start + 1)
        for i in range(packets_per_bin):
            records += packet(fc, bin_start + 1 + i, seq=i)
        fc.heartbeat("sensor", bin_start + 31)
        records += fc.tick(bin_start + 31)
    return records


# ------------------------------------------------------------- CIDR safety --
def test_invalid_or_empty_cidr_fails_safe():
    with pytest.raises(ValueError):
        validate_cidrs([])
    with pytest.raises(ValueError):
        validate_cidrs(["not-a-cidr"])
    with pytest.raises(ValueError):
        LiveStateBuilder(internal_cidrs=[])
    with pytest.raises(ValueError):
        LiveStateBuilder(internal_cidrs=["999.0.0.0/8"])
    with pytest.raises(ValueError):
        LiveStateBuilder(host_scope_cidrs=["bogus"])


def test_live_forecaster_requires_explicit_matching_cidrs():
    builder = LiveStateBuilder(internal_cidrs=CIDRS)
    with pytest.raises(ValueError):
        LiveForecaster(builder, FakeModel(), internal_cidrs=[])
    with pytest.raises(ValueError):
        LiveForecaster(builder, FakeModel(),
                       internal_cidrs=["10.0.0.0/8"])  # mismatch
    fc = LiveForecaster(builder, FakeModel(), internal_cidrs=CIDRS)
    assert fc.internal_cidrs == ("172.31.0.0/16",)


# ------------------------------------------------- provisional / partial --
def test_partial_flow_aggregation_and_provisional_emission():
    builder = LiveStateBuilder(internal_cidrs=CIDRS,
                               host_stream_expected=True)
    builder.ingest_packet(BASE + 1, "172.31.69.7", "8.8.8.8", 1234,
                          53, 17, 100, 0, 0, 58)
    builder.ingest_packet(BASE + 2, "172.31.69.7", "8.8.8.8", 1234,
                          53, 17, 100, 0, 1, 58)
    # Flow is still open (no FIN/RST/timeout): provisional state must
    # already aggregate its partial values.
    prov = builder.provisional_state(now=BASE + 15)
    assert prov.provisional is True
    assert prov.completeness == pytest.approx(0.5)
    assert prov.revision == 1
    assert prov.aggregate[1] == 2          # total_packets_sum partial
    assert prov.mask == 1.0
    # Re-emission is a new revision, idempotent values, no novelty
    # consumed twice.
    prov2 = builder.provisional_state(now=BASE + 20)
    assert prov2.revision == 2
    assert prov2.aggregate[1] == 2
    np.testing.assert_allclose(prov.host, prov2.host)
    builder.flush()
    final = builder.pop_states()[0]
    assert final.provisional is False
    assert final.aggregate[1] == 2         # not double-counted
    # Novelty counted once at final emission.
    from src.pipeline.host_packet_features import FEATURES as HF
    assert final.host[HF.index("log_new_src_hosts")] == \
        pytest.approx(np.log1p(1))


def test_provisional_forecast_labelled():
    fc = make_forecaster()
    feed_bins(fc, 9)
    bin_start = BASE + 9 * 30
    fc.heartbeat("sensor", bin_start + 1)
    packet(fc, bin_start + 1)
    records = fc.tick(bin_start + 15, provisional=True)
    assert records
    rec = records[-1]
    assert rec.provisional is True
    assert rec.completeness == pytest.approx(0.5)
    assert rec.risk_by_horizon["30s"] is not None
    assert rec.remaining_lead_s["30s"] > 0


# ------------------------------------------------------- late / revisions --
def test_late_event_issues_revision_without_rewriting_issued():
    fc = make_forecaster()
    records = feed_bins(fc, 10)
    issued = [r for r in records if not r.abstained]
    assert issued
    original = issued[-1]
    original_risk = dict(original.risk_by_horizon)
    # Late flow for the last window bin (already emitted + forecast).
    late = FlowRecord(start_ts=BASE + 9 * 30 + 5, duration_us=1e6,
                      fwd_packets=500, bwd_packets=0, fwd_bytes=50000,
                      bwd_bytes=0, src="172.31.69.9", dst="8.8.4.4",
                      sport=2222, dport=443, proto=6)
    revisions = fc.ingest_flow(late)
    assert revisions
    rev = revisions[-1]
    assert rev.prediction_id != original.prediction_id
    assert rev.revision_id > original.revision_id
    assert rev.supersedes == original.prediction_id
    assert rev.revision_reason.startswith("late_event_correction:flow")
    # The issued record in the ledger is byte-identical.
    stored = [r for r in fc.ledger.all()
              if r.prediction_id == original.prediction_id][0]
    assert stored.risk_by_horizon == original_risk
    assert stored.revision_id == original.revision_id
    # Mutating a returned copy cannot rewrite the ledger.
    rev.risk_by_horizon["30s"] = 0.999
    stored_rev = fc.ledger.latest_for_window(rev.window_end_bin)
    assert stored_rev.risk_by_horizon["30s"] != 0.999


def test_late_packet_correction_approximate_labelled():
    fc = make_forecaster()
    feed_bins(fc, 10)
    revisions = packet(fc, BASE + 9 * 30 + 3, src="172.31.69.20",
                       sport=3333, seq=99)
    assert revisions
    assert "approximate_packet" in revisions[-1].revision_reason


def test_late_event_without_retention_is_explicitly_unapplied():
    builder = LiveStateBuilder(internal_cidrs=CIDRS, emit_grace_s=0,
                               allowed_lateness_s=0,
                               host_stream_expected=True,
                               retain_emitted_bins=0)
    fc = LiveForecaster(builder, FakeModel(), internal_cidrs=CIDRS)
    feed_bins(fc, 10)
    before = len(fc.ledger)
    fc.ingest_flow(FlowRecord(start_ts=BASE + 5, fwd_packets=10,
                              fwd_bytes=1000))
    assert len(fc.unapplied_late_events) == 1
    assert fc.unapplied_late_events[0].correction_available is False
    assert len(fc.ledger) == before   # no fake revision issued


# ------------------------------------------- heartbeat / stale / zero / gap --
def test_missing_heartbeat_abstains_never_fabricates():
    fc = make_forecaster()
    records = feed_bins(fc, 10)   # heartbeats inside feed_bins
    assert any(not r.abstained for r in records)
    # Sensor dies: no heartbeat, time advances past several bins.
    records = fc.tick(BASE + 10 * 30 + 200)
    assert records
    rec = records[-1]
    assert rec.abstained
    assert "sensor_stale" in rec.abstain_reasons
    assert "aggregate_missing" in rec.abstain_reasons
    assert rec.risk_by_horizon["30s"] is None   # not fabricated
    health = rec.sensor_health["sensors"]["sensor"]
    assert health["state"] == "stale"
    assert health["capture_drops"] == "unavailable"


def test_never_seen_heartbeat_is_missing_not_zero_traffic():
    tracker = SensorHealthTracker(["sensor"])
    status = tracker.status(BASE)
    assert status["sensors"]["sensor"]["state"] == "missing"
    assert status["sensors"]["sensor"]["last_heartbeat_age_s"] is None
    assert status["coverage"] == 0.0
    fc = make_forecaster()
    # Traffic without any heartbeat: forecasts abstain.
    records = []
    for b in range(10):
        for i in range(2):
            records += packet(fc, BASE + b * 30 + 1 + i, seq=i)
        records += fc.tick(BASE + (b + 1) * 30 + 1)
    assert records
    assert all(r.abstained for r in records)
    assert "sensor_heartbeat_missing" in records[-1].abstain_reasons


def test_zero_traffic_under_fresh_heartbeat_is_observed_zero():
    fc = make_forecaster()
    fc.builder.start_at(BASE)
    records = []
    for b in range(12):
        now = BASE + (b + 1) * 30 + 1
        fc.heartbeat("sensor", now, capture_drops=0,
                     clock_offset_s=0.01)
        records += fc.tick(now)
    issued = [r for r in records if not r.abstained]
    assert issued, "zero traffic with liveness proof must forecast"
    rec = issued[-1]
    assert rec.host_coverage == 1.0       # covered-empty, mask 1
    assert rec.degraded is False
    assert rec.sensor_health["sensors"]["sensor"]["capture_drops"] == 0


def test_capture_interruption_then_recovery():
    fc = make_forecaster()
    feed_bins(fc, 10)
    # Interruption: heartbeat stops, bins go missing, abstention.
    down = fc.tick(BASE + 10 * 30 + 150)
    assert down and down[-1].abstained
    # Recovery: heartbeat + traffic resume; once the window is again
    # 10 contiguous observed bins, forecasts issue normally. Missing
    # bins remain in history until they age out (missing != zero).
    records = feed_bins(fc, 12, start_bin=16)
    assert any(not r.abstained for r in records)


# ------------------------------------------------------- coverage / masks --
def test_mixed_coverage_masks_preserved_and_degraded_labelled():
    model = FakeModel()
    builder = LiveStateBuilder(
        internal_cidrs=CIDRS, emit_grace_s=0, allowed_lateness_s=0,
        host_stream_expected=False, retain_emitted_bins=40)
    fc = LiveForecaster(builder, model, internal_cidrs=CIDRS)
    # 5 flow-only bins (no endpoints -> host missing, mask 0), then
    # 5 packet bins (host observed, mask 1).
    records = []
    for b in range(5):
        fc.heartbeat("sensor", BASE + b * 30 + 1)
        records += fc.ingest_flow(FlowRecord(
            start_ts=BASE + b * 30 + 1, duration_us=1e6,
            fwd_packets=10, bwd_packets=5, fwd_bytes=1000,
            bwd_bytes=500))
        fc.heartbeat("sensor", BASE + (b + 1) * 30 + 1)
        records += fc.tick(BASE + (b + 1) * 30 + 1)
    records += feed_bins(fc, 5, start_bin=5)
    issued = [r for r in records if not r.abstained]
    assert issued
    rec = issued[-1]
    assert rec.host_coverage == pytest.approx(0.5)
    assert rec.degraded is True
    assert "mask 0" in rec.degraded_reason
    # The model saw per-state masks, not all-or-nothing collapse.
    _, masks = model.calls[-1]
    assert masks.tolist() == [0.0] * 5 + [1.0] * 5


def test_risk_uncertainty_abstention_reason():
    fc = make_forecaster(model=FakeModel(abstain=True))
    records = feed_bins(fc, 10)
    rec = records[-1]
    assert rec.abstained
    assert "risk_uncertainty_width" in rec.abstain_reasons


# ------------------------------------------------------------------ latency --
def test_latency_and_remaining_lead_measured():
    # Default emit lag 185 s: final-state forecasts are issued after
    # the 30 s horizon target has passed; lead must say so honestly.
    builder = LiveStateBuilder(internal_cidrs=CIDRS,
                               host_stream_expected=True,
                               retain_emitted_bins=40)
    fc = LiveForecaster(builder, FakeModel(), internal_cidrs=CIDRS)
    records = []
    for b in range(20):
        bin_start = BASE + b * 30
        fc.heartbeat("sensor", bin_start + 1)
        packet(fc, bin_start + 1)
        now = bin_start + 31
        fc.heartbeat("sensor", now)
        records += fc.tick(now)
    issued = [r for r in records if not r.abstained]
    assert issued
    summary = fc.latency_summary()
    lat = summary["window_close_to_forecast_seconds"]
    assert lat["n"] == len(issued)
    assert lat["p50"] is not None and lat["p95"] >= lat["p50"]
    assert lat["p99"] >= lat["p95"]
    assert summary["emit_lag_s"] == 185.0
    lead30 = summary["remaining_lead_seconds_at_issuance"]["30s"]
    assert lead30["p50"] < 0      # honest negative lead at 185 s lag
    assert all(r.latency_s is not None and r.latency_s >= 0
               for r in issued)
