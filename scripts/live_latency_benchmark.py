"""Stage 5 live latency benchmark.

Synthetic packet traffic through the real live pipeline
(LiveStateBuilder + LiveForecaster + probgru-ens5-v1 ensemble,
M=32/member): measures end-to-end window-close -> forecast latency
(p50/p95/p99) and remaining lead time per horizon, for both the
default final-state path (185 s emit lag) and the provisional path
(partial bin, labelled). Hardware and traffic are stated in the
report; numbers are this machine, this traffic, nothing more.

Writes reports/live_latency.json. Foreground only. Champion
untouched; challenger explicit selection only.
"""
from __future__ import annotations

import json
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.pipeline.live_ingestion import LiveStateBuilder  # noqa: E402
from src.pipeline.live_pipeline import LiveForecaster  # noqa: E402
from src.pipeline.probabilistic_gru import (  # noqa: E402
    ProbabilisticGRUEnsemble)

BASE = 1700000100.0
CIDRS = ["172.31.0.0/16"]
PACKETS_PER_BIN = 60
HOSTS = 12
BINS = 40


def cpu_model() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except Exception:
        pass
    return platform.processor() or "unknown"


def run_path(ensemble, provisional: bool) -> dict:
    builder = LiveStateBuilder(
        internal_cidrs=CIDRS, host_stream_expected=True,
        retain_emitted_bins=40)
    fc = LiveForecaster(builder, ensemble, internal_cidrs=CIDRS,
                        trajectories=32, seed=0)
    builder.start_at(BASE)
    rng = np.random.default_rng(42)
    records = []
    ingest_t0 = time.perf_counter()
    packets = 0
    for b in range(BINS):
        bin_start = BASE + b * 30
        fc.heartbeat("sensor", bin_start + 1, capture_drops=0,
                     clock_offset_s=0.0)
        for i in range(PACKETS_PER_BIN):
            host = int(rng.integers(0, HOSTS))
            ts = bin_start + float(rng.uniform(0, 29))
            records += fc.ingest_packet(
                ts, f"172.31.69.{10 + host}", "8.8.8.8",
                1024 + host, 443, 6, 800, 0x18, i, 746)
            packets += 1
        now = bin_start + 31
        fc.heartbeat("sensor", now, capture_drops=0,
                     clock_offset_s=0.0)
        if provisional:
            records += fc.tick(bin_start + 45, provisional=True)
        else:
            records += fc.tick(now)
    ingest_s = time.perf_counter() - ingest_t0
    issued = [r for r in records if not r.abstained
              and r.provisional == provisional]
    return {
        "path": "provisional_partial_bin" if provisional
                else "final_state_default_emit_lag",
        "forecasts_issued": len(issued),
        "packets_ingested": packets,
        "ingest_wall_seconds": ingest_s,
        "latency": fc.latency_summary(),
        "completeness_mean": float(np.mean(
            [r.completeness for r in issued])) if issued else None,
    }


def main() -> int:
    torch.set_num_threads(2)
    ensemble = ProbabilisticGRUEnsemble.load(
        ROOT / "models/probabilistic_gru")
    report = {
        "stage": 5,
        "kind": "live_latency_benchmark_synthetic_traffic",
        "model_identity": "probabilistic_gru_transition",
        "model_version": ensemble.version,
        "trajectories_per_member": 32,
        "members": len(ensemble.members),
        "hardware": {"cpu": cpu_model(),
                     "machine": platform.machine(),
                     "platform": platform.platform(),
                     "torch_threads": torch.get_num_threads(),
                     "python": platform.python_version(),
                     "torch": torch.__version__},
        "traffic": {"kind": "synthetic packets, in-process ingestion",
                    "bins": BINS, "bin_seconds": 30,
                    "packets_per_bin": PACKETS_PER_BIN,
                    "internal_hosts": HOSTS,
                    "internal_cidrs": CIDRS,
                    "heartbeat": "every bin, capture_drops=0 reported"},
        "paths": [run_path(ensemble, provisional=False),
                  run_path(ensemble, provisional=True)],
        "notes": [
            "Window-close -> forecast latency is wall time from "
            "final/provisional state availability to issued forecast.",
            "Remaining lead is event-time: horizon target minus "
            "issuance event time. With the default 185 s emit lag "
            "the 30/60/120 s leads are negative on the final-state "
            "path; the provisional path trades completeness for lead "
            "and is labelled provisional in every record.",
            "Synthetic traffic on this hardware only; not a "
            "production latency claim.",
        ],
        "git_revision": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
    }
    out = ROOT / "reports/live_latency.json"
    out.write_text(json.dumps(report, indent=2))
    print(f"wrote {out}")
    for path in report["paths"]:
        lat = path["latency"]["window_close_to_forecast_seconds"]
        lead = path["latency"]["remaining_lead_seconds_at_issuance"]
        print(f"{path['path']}: n={path['forecasts_issued']} "
              f"latency p50={lat['p50']:.3f}s p95={lat['p95']:.3f}s "
              f"p99={lat['p99']:.3f}s lead30 p50="
              f"{lead['30s']['p50']:.0f}s lead300 p50="
              f"{lead['300s']['p50']:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
