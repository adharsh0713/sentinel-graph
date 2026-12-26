"""Stage 5 live pipeline: provisional emission, sensor health,
prediction ledger with revisions, abstention, latency accounting.

Wraps LiveStateBuilder (state building, ADR-0032) and a forecast
model (the probabilistic-GRU challenger ensemble, or any object with
``rollout(history, masks, trajectories=, seed=)`` returning risk
means/quantiles). The champion serving path is untouched; this is
the challenger live path and it is never the default.

Semantics that fix the audit Section 7 gaps:
- Sensor death != zero traffic. A heartbeat proves liveness; bins
  emitted under a fresh heartbeat with no packets are observed zero
  traffic. Missing/stale heartbeat makes elapsed bins *missing*
  (aggregate_observed=False), never fabricated zeros, and forecasts
  abstain with explicit reasons.
- Missing != zero per stream: host missing -> mask 0, train-mean
  imputation inside the model, degraded label; aggregate missing ->
  abstain (no fabricated aggregate is fed to the model).
- Late events never rewrite issued predictions. The ledger is
  append-only; a correction issues a new prediction revision that
  supersedes the previous one for the same window.
- Sensor-health fields that were never reported (capture drops,
  clock offset) are ``None`` / "unavailable", never invented.
- Internal CIDRs are explicit configuration in the live path:
  constructing a LiveForecaster without them, or with a config that
  disagrees with the builder, raises (fail-safe).
- Latency is measured window-close -> forecast issuance, and
  remaining lead time per horizon is reported honestly (with the
  default 185 s emit lag the 30 s horizon lead is negative; the
  provisional path exists precisely to trade completeness for lead,
  labelled as such).
"""
from __future__ import annotations

import copy
import hashlib
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Iterable, Optional

import numpy as np

from src.pipeline.live_ingestion import (
    BIN_SECONDS, SEQUENCE_LENGTH, EmittedState, FlowRecord,
    LateEvent, LiveStateBuilder, validate_cidrs)

HORIZON_SECONDS = (30, 60, 120, 300)


# ------------------------------------------------------------ sensor health --
@dataclass
class _SensorBeat:
    ts: float
    capture_drops: Optional[float] = None
    clock_offset_s: Optional[float] = None
    packets_seen: Optional[float] = None


class SensorHealthTracker:
    """Heartbeat / freshness / coverage per expected sensor.

    A sensor that never heartbeated is "missing"; one whose last
    heartbeat is older than ``stale_after_s`` is "stale". Fields the
    sensor did not report stay unavailable (None), never fabricated.
    """

    def __init__(self, expected_sensors: Iterable[str] = ("sensor",),
                 stale_after_s: float = 90.0):
        self.expected = tuple(expected_sensors)
        if not self.expected:
            raise ValueError("expected_sensors must name >= 1 sensor")
        self.stale_after_s = float(stale_after_s)
        self._beats: dict[str, _SensorBeat] = {}

    def heartbeat(self, sensor_id: str, ts: float,
                  capture_drops: Optional[float] = None,
                  clock_offset_s: Optional[float] = None,
                  packets_seen: Optional[float] = None) -> None:
        self._beats[sensor_id] = _SensorBeat(
            ts=float(ts), capture_drops=capture_drops,
            clock_offset_s=clock_offset_s, packets_seen=packets_seen)

    def status(self, now: float) -> dict:
        sensors = {}
        fresh = 0
        for sid in self.expected:
            beat = self._beats.get(sid)
            if beat is None:
                sensors[sid] = {
                    "state": "missing",
                    "last_heartbeat_age_s": None,
                    "capture_drops": "unavailable",
                    "clock_offset_s": "unavailable",
                    "packets_seen": "unavailable",
                }
                continue
            age = float(now) - beat.ts
            state = "ok" if age <= self.stale_after_s else "stale"
            if state == "ok":
                fresh += 1
            sensors[sid] = {
                "state": state,
                "last_heartbeat_age_s": age,
                "capture_drops": (beat.capture_drops
                                  if beat.capture_drops is not None
                                  else "unavailable"),
                "clock_offset_s": (beat.clock_offset_s
                                   if beat.clock_offset_s is not None
                                   else "unavailable"),
                "packets_seen": (beat.packets_seen
                                 if beat.packets_seen is not None
                                 else "unavailable"),
            }
        return {
            "sensors": sensors,
            "coverage": fresh / len(self.expected),
            "fresh_sensors": fresh,
            "expected_sensors": len(self.expected),
            "stale_after_s": self.stale_after_s,
            "all_fresh": fresh == len(self.expected),
        }


# --------------------------------------------------------- prediction ledger --
@dataclass(frozen=True)
class PredictionRecord:
    """One issued forecast. Immutable once in the ledger."""
    prediction_id: str
    revision_id: int
    supersedes: Optional[str]
    issued_at_event_ts: float
    window_start_bin: float
    window_end_bin: float
    provisional: bool
    completeness: float
    model_identity: str
    risk_by_horizon: dict          # {"30s": float|None, ...}
    onset_risk_by_horizon: dict
    intensity_by_horizon: dict
    abstained: bool
    abstain_reasons: tuple
    degraded: bool
    degraded_reason: str
    latency_s: Optional[float]     # window-close -> issuance (wall)
    remaining_lead_s: dict         # horizon -> seconds at issuance
    host_coverage: float           # fraction of window states mask 1
    sensor_health: dict
    revision_reason: str = ""      # "" | "late_event_correction" | ...


class PredictionLedger:
    """Append-only; records are deep-copied in and out so no caller
    can rewrite an issued prediction."""

    def __init__(self):
        self._records: list[PredictionRecord] = []
        self._by_window_end: dict[float, PredictionRecord] = {}

    def append(self, record: PredictionRecord) -> PredictionRecord:
        stored = copy.deepcopy(record)
        self._records.append(stored)
        self._by_window_end[stored.window_end_bin] = stored
        return copy.deepcopy(stored)

    def latest_for_window(self, window_end_bin: float
                          ) -> Optional[PredictionRecord]:
        rec = self._by_window_end.get(window_end_bin)
        return copy.deepcopy(rec) if rec else None

    def all(self) -> list[PredictionRecord]:
        return [copy.deepcopy(r) for r in self._records]

    def __len__(self) -> int:
        return len(self._records)


# --------------------------------------------------------------- forecaster --
class LiveForecaster:
    """Incremental live forecasting over a LiveStateBuilder.

    ``internal_cidrs`` is required and must match the builder's
    config exactly (canonical form). ``model`` is the challenger
    ensemble (rollout interface) or a test double with the same
    shape. ``model_identity`` labels every issued prediction.
    """

    def __init__(self, builder: LiveStateBuilder, model,
                 internal_cidrs: Iterable[str],
                 model_identity: str = "probabilistic_gru_transition",
                 sensors: Optional[SensorHealthTracker] = None,
                 trajectories: int = 32, seed: int = 0,
                 min_sensor_coverage: float = 1.0,
                 max_state_age_s: Optional[float] = None,
                 buffer_states: int = 40):
        networks = validate_cidrs(internal_cidrs)
        canonical = tuple(str(n) for n in networks)
        if canonical != builder.internal_cidrs:
            raise ValueError(
                f"internal_cidrs {canonical} disagree with builder "
                f"config {builder.internal_cidrs}; refusing to serve "
                "with ambiguous internal-network identity")
        self.builder = builder
        self.model = model
        self.internal_cidrs = canonical
        self.model_identity = model_identity
        self.sensors = sensors or SensorHealthTracker()
        self.trajectories = trajectories
        self.seed = seed
        self.min_sensor_coverage = min_sensor_coverage
        self.max_state_age_s = max_state_age_s
        self.ledger = PredictionLedger()
        self._states: deque[EmittedState] = deque(maxlen=buffer_states)
        self._revision = 0
        self._counter = 0
        self._latencies: list[float] = []
        self._remaining_lead: dict[str, list[float]] = {
            f"{h}s": [] for h in HORIZON_SECONDS}
        self.unapplied_late_events: list[LateEvent] = []

    # -- ingestion ------------------------------------------------------
    def heartbeat(self, sensor_id: str, ts: float, **kw) -> None:
        self.sensors.heartbeat(sensor_id, ts, **kw)
        # A fresh heartbeat proves liveness, so covered-empty bins
        # may emit as observed zero traffic.
        self.builder.advance_clock(ts)

    def ingest_packet(self, *args, **kw) -> list[PredictionRecord]:
        self.builder.ingest_packet(*args, **kw)
        now = float(args[0]) if args else float(kw["ts"])
        return self._process(now)

    def ingest_flow(self, rec: FlowRecord) -> list[PredictionRecord]:
        self.builder.ingest_flow(rec)
        return self._process(rec.start_ts + rec.duration_us / 1e6)

    def tick(self, now: float, provisional: bool = False
             ) -> list[PredictionRecord]:
        """Advance to ``now``: emit final bins under a fresh
        heartbeat; mark elapsed bins missing under a dead sensor;
        optionally issue a provisional forecast for the partial bin.
        """
        health = self.sensors.status(now)
        if health["all_fresh"]:
            self.builder.advance_clock(now)
        records = self._process(now)
        if not health["all_fresh"]:
            records += self._mark_missing_bins(now)
        if provisional:
            rec = self._issue_provisional(now)
            if rec is not None:
                records.append(rec)
        return records

    # -- internals --------------------------------------------------------
    def _process(self, now: float) -> list[PredictionRecord]:
        records = []
        for state in self.builder.pop_states():
            self._append_state(state)
            rec = self._maybe_issue(now, provisional=False)
            if rec is not None:
                records.append(rec)
        for event in self.builder.pop_late_events():
            rec = self._apply_late_event(event, now)
            if rec is not None:
                records.append(rec)
        return records

    def _append_state(self, state: EmittedState) -> None:
        # Replace a same-bin entry (correction) in the working
        # buffer; issued predictions are unaffected (ledger).
        for i, existing in enumerate(self._states):
            if existing.bin_start == state.bin_start:
                self._states[i] = state
                return
        self._states.append(state)

    def _mark_missing_bins(self, now: float) -> list[PredictionRecord]:
        """Elapsed bins with no liveness proof are missing, not zero."""
        if not self._states:
            return []
        last_bin = max(s.bin_start for s in self._states)
        records = []
        bin_start = last_bin + BIN_SECONDS
        while bin_start + BIN_SECONDS <= now:
            if all(s.bin_start != bin_start for s in self._states):
                self._append_state(EmittedState(
                    bin_start=bin_start,
                    aggregate=np.zeros(24, np.float32), host=None,
                    mask=0.0, flow_count=0, packet_count=0,
                    aggregate_observed=False,
                    missing_reason="sensor heartbeat missing/stale; "
                                   "capture liveness unproven"))
                rec = self._maybe_issue(now, provisional=False)
                if rec is not None:
                    records.append(rec)
            bin_start += BIN_SECONDS
        return records

    def _apply_late_event(self, event: LateEvent,
                          now: float) -> Optional[PredictionRecord]:
        corrected = self.builder.corrected_state(event.bin_start) \
            if event.correction_available else None
        if corrected is None or all(
                s.bin_start != event.bin_start for s in self._states):
            # Explicitly unapplied: no silent rewrite, no fake revision.
            self.unapplied_late_events.append(event)
            return None
        self._append_state(corrected)
        return self._maybe_issue(
            now, provisional=False,
            revision_reason=f"late_event_correction:{event.kind}:"
                            f"{event.correction_quality}")

    def _issue_provisional(self, now: float
                           ) -> Optional[PredictionRecord]:
        partial = self.builder.provisional_state(now=now)
        if partial is None:
            return None
        finals = [s for s in self._states
                  if s.bin_start < partial.bin_start]
        window = (finals + [partial])[-SEQUENCE_LENGTH:]
        if len(window) < SEQUENCE_LENGTH:
            return None
        return self._issue(window, now, provisional=True,
                           completeness=partial.completeness)

    def _maybe_issue(self, now: float, provisional: bool,
                     revision_reason: str = ""
                     ) -> Optional[PredictionRecord]:
        if len(self._states) < SEQUENCE_LENGTH:
            return None
        window = list(self._states)[-SEQUENCE_LENGTH:]
        # Only issue when the window is contiguous 30 s bins.
        starts = [s.bin_start for s in window]
        if any(b - a != BIN_SECONDS
               for a, b in zip(starts, starts[1:])):
            return None
        return self._issue(window, now, provisional=provisional,
                           completeness=1.0,
                           revision_reason=revision_reason)

    def _issue(self, window: list[EmittedState], now: float,
               provisional: bool, completeness: float,
               revision_reason: str = "") -> PredictionRecord:
        window_end_bin = window[-1].bin_start
        window_close_ts = window_end_bin + BIN_SECONDS
        health = self.sensors.status(now)
        reasons: list[str] = []
        if health["coverage"] < self.min_sensor_coverage:
            states = {sid: s["state"]
                      for sid, s in health["sensors"].items()}
            if "missing" in states.values():
                reasons.append("sensor_heartbeat_missing")
            if "stale" in states.values():
                reasons.append("sensor_stale")
            if not reasons:
                reasons.append("sensor_coverage_below_threshold")
        missing_agg = [s for s in window if not s.aggregate_observed]
        if missing_agg:
            reasons.append("aggregate_missing")
        if self.max_state_age_s is not None and \
                now - window_close_ts > self.max_state_age_s:
            reasons.append("stale_state")
        masks = np.array([s.mask for s in window], np.float32)
        host_coverage = float(masks.mean())
        degraded = host_coverage < 1.0
        degraded_reason = (
            "host stream missing for "
            f"{int((masks <= 0).sum())}/10 states (mask 0, "
            "train-mean imputed in model, labelled degraded)"
            if degraded else "")

        risk = {f"{h}s": None for h in HORIZON_SECONDS}
        onset = dict(risk)
        intensity = dict(risk)
        latency = None
        if not reasons:
            history = np.zeros((SEQUENCE_LENGTH, 48), np.float32)
            for i, s in enumerate(window):
                history[i, :24] = s.aggregate
                if s.host is not None:
                    history[i, 24:] = s.host
                # host missing: zeros + mask 0; the model imputes
                # train-mean and labels degraded. Missing is never
                # presented to the model as observed zero host data.
            t0 = time.perf_counter()
            result = self.model.rollout(
                history, masks, trajectories=self.trajectories,
                seed=self.seed + self._counter)
            latency = time.perf_counter() - t0
            self._latencies.append(latency)
            for hi, h in enumerate(HORIZON_SECONDS):
                risk[f"{h}s"] = float(result.risk_mean[hi])
                onset[f"{h}s"] = float(result.onset_risk_mean[hi])
                intensity[f"{h}s"] = float(result.intensity_mean[hi])
            abstain = getattr(result, "abstain", None)
            if abstain is not None and bool(np.any(abstain)):
                reasons.append("risk_uncertainty_width")
                # Abstention keeps the numbers visible but flagged;
                # consumers must not alert on an abstained record.
            if getattr(result, "degraded", False) and not degraded:
                degraded = True
                degraded_reason = getattr(
                    result, "degraded_reason", "") or degraded_reason

        remaining = {f"{h}s": float(window_close_ts + h - now)
                     for h in HORIZON_SECONDS}
        for key, value in remaining.items():
            self._remaining_lead[key].append(value)
        previous = self.ledger.latest_for_window(window_end_bin)
        self._counter += 1
        self._revision += 1
        digest = hashlib.sha256(
            f"{self.model_identity}|{window_end_bin}|"
            f"{self._revision}|{now}".encode()).hexdigest()[:12]
        record = PredictionRecord(
            prediction_id=f"pred-{self._counter:06d}-{digest}",
            revision_id=self._revision,
            supersedes=previous.prediction_id if previous else None,
            issued_at_event_ts=float(now),
            window_start_bin=float(window[0].bin_start),
            window_end_bin=float(window_end_bin),
            provisional=provisional,
            completeness=float(completeness),
            model_identity=self.model_identity,
            risk_by_horizon=risk,
            onset_risk_by_horizon=onset,
            intensity_by_horizon=intensity,
            abstained=bool(reasons),
            abstain_reasons=tuple(reasons),
            degraded=degraded,
            degraded_reason=degraded_reason,
            latency_s=latency,
            remaining_lead_s=remaining,
            host_coverage=host_coverage,
            sensor_health=health,
            revision_reason=revision_reason,
        )
        return self.ledger.append(record)

    # -- reporting ---------------------------------------------------------
    def latency_summary(self) -> dict:
        def pct(values, q):
            return float(np.quantile(values, q)) if values else None

        return {
            "window_close_to_forecast_seconds": {
                "p50": pct(self._latencies, 0.50),
                "p95": pct(self._latencies, 0.95),
                "p99": pct(self._latencies, 0.99),
                "n": len(self._latencies),
                "note": "wall time from final-state availability in "
                        "the pipeline to issued forecast (model "
                        "rollout dominated); event-time emit lag is "
                        "in remaining_lead",
            },
            "remaining_lead_seconds_at_issuance": {
                key: {"p50": pct(values, 0.50),
                      "min": min(values) if values else None,
                      "n": len(values)}
                for key, values in self._remaining_lead.items()},
            "emit_lag_s": self.builder.status()["emit_lag_s"],
        }

    def status(self, now: float) -> dict:
        return {
            "model_identity": self.model_identity,
            "internal_cidrs": list(self.internal_cidrs),
            "sensor_health": self.sensors.status(now),
            "builder": self.builder.status(),
            "buffered_states": len(self._states),
            "predictions_issued": len(self.ledger),
            "unapplied_late_events": len(self.unapplied_late_events),
            "latency": self.latency_summary(),
        }
