"""Live-ingestion parity proof (ADR-0032, criteria predeclared there).

Replays Thursday-15-02-2018 through LiveStateBuilder three ways vs the
offline artifacts:
1. CIC CSV adapter (flow records) vs states parquet aggregate.
2. Packet replay (subset pcaps, merged time-ordered, flow dedup) host
   features vs offline host feature cache; aggregate vs states parquet.
Forecast risk deltas from champion ensemble on rolling windows (every
10th), live features vs offline features.
Writes reports/live_parity.json.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.pipeline.champion import ChampionEngine  # noqa: E402
from src.pipeline.host_packet_features import FEATURES as HOST_FEATURES  # noqa: E402
from src.pipeline.live_ingestion import (  # noqa: E402
    LiveStateBuilder, cic_csv_records, merge_sorted_packets)
from src.pipeline.m2_inference import FEATURES as AGG_FEATURES  # noqa: E402

DAY = "Thursday-15-02-2018"


def feature_stats(live: np.ndarray, offline: np.ndarray, names) -> dict:
    out = {}
    for j, name in enumerate(names):
        a, b = live[:, j].astype(float), offline[:, j].astype(float)
        ok = np.isfinite(a) & np.isfinite(b)
        a, b = a[ok], b[ok]
        r = float(np.corrcoef(a, b)[0, 1]) if a.std() > 0 and b.std() > 0 \
            else (1.0 if np.allclose(a, b) else 0.0)
        mae = float(np.abs(a - b).mean())
        rel = mae / max(float(np.abs(b).mean()), 1e-9)
        out[name] = {"r": r, "mae": mae, "rel_mae": rel,
                     "offline_mean": float(b.mean()),
                     "live_mean": float(a.mean())}
    return out


def align(states, offline_epochs):
    live = {int(s.bin_start): s for s in states}
    idx = [i for i, e in enumerate(offline_epochs) if int(e) in live]
    return idx, [live[int(offline_epochs[i])] for i in idx]


def champion_risks(engine, agg, host):
    """Mean ensemble risk per horizon for rolling windows, every 10th."""
    risks = []
    for end in range(10, len(agg) + 1, 10):
        full = np.concatenate(
            [agg[end - 10:end], host[end - 10:end],
             np.ones((10, 1), np.float32)], axis=1)
        z = torch.tensor(np.nan_to_num(
            (full - engine.mean) / engine.std)[None], dtype=torch.float32)
        with torch.no_grad():
            probs = np.mean([torch.sigmoid(m(z)[0])[0].numpy()
                             for m in engine.members], axis=0)
        risks.append(probs)
    return np.array(risks)


def risk_delta(engine, live_agg, live_host, off_agg, off_host):
    a = champion_risks(engine, live_agg, live_host)
    b = champion_risks(engine, off_agg, off_host)
    d = np.abs(a - b)
    return {"windows": int(len(d)),
            "median_abs_delta": float(np.median(d)),
            "p95_abs_delta": float(np.percentile(d, 95)),
            "max_abs_delta": float(d.max()),
            "per_horizon_median": [float(np.median(d[:, i]))
                                   for i in range(d.shape[1])]}


def main() -> None:
    states = pd.read_parquet(
        ROOT / "data/states_unified" / f"{DAY}_TrafficForML_CICFlowMeter.parquet")
    off_agg = np.nan_to_num(states[AGG_FEATURES].to_numpy(np.float32))
    off_host = np.load(ROOT / "data/host_packet_features" / f"{DAY}_v2.npy")
    offline_epochs = ((states["timestamp"] + pd.Timedelta(hours=4))
                      .astype("int64") / 1e9).to_numpy()
    engine = ChampionEngine()
    report: dict = {"day": DAY, "criteria_adr": "0032"}

    # 1. Flow-record path (exactness expected). Grace huge: replay is
    #    file-ordered, not watermark-ordered; flush emits in bin order.
    builder = LiveStateBuilder(emit_grace_s=1e9, allowed_lateness_s=1e9)
    for rec in cic_csv_records(
            ROOT / "data/raw/CIC-IDS2018" / f"{DAY}_TrafficForML_CICFlowMeter.csv"):
        builder.ingest_flow(rec)
    builder.flush()
    idx, live_states = align(builder.pop_states(), offline_epochs)
    live_agg = np.stack([s.aggregate for s in live_states])
    stats = feature_stats(live_agg, off_agg[idx], AGG_FEATURES)
    report["flow_path"] = {
        "states_aligned": len(idx), "offline_states": len(states),
        "features": stats,
        "min_r": min(v["r"] for v in stats.values()),
        "max_rel_mae": max(v["rel_mae"] for v in stats.values()),
        "counters": builder.status()["counters"],
        "risk_delta": risk_delta(engine, live_agg, off_host[idx],
                                 off_agg[idx], off_host[idx]),
    }
    print("flow path done", report["flow_path"]["min_r"],
          report["flow_path"]["max_rel_mae"], flush=True)

    # 2. Packet path (subset pcaps merged time-ordered; flow dedup on,
    #    host counts capture-observed as offline).
    builder = LiveStateBuilder(dedup_packets=True,
                               host_stream_expected=True)
    paths = sorted((ROOT / "data/pcap_hosts" / DAY).glob("*.pcap"))
    for pkt in merge_sorted_packets(paths):
        builder.ingest_packet(*pkt)
    builder.flush()
    idx, live_states = align(builder.pop_states(), offline_epochs)
    live_agg = np.stack([s.aggregate for s in live_states])
    live_host = np.stack([s.host for s in live_states])
    agg_stats = feature_stats(live_agg, off_agg[idx], AGG_FEATURES)
    host_stats = feature_stats(live_host, off_host[idx], HOST_FEATURES)
    agg_r = sorted(v["r"] for v in agg_stats.values())
    report["packet_path"] = {
        "states_aligned": len(idx), "offline_states": len(states),
        "pcap_files": len(paths),
        "aggregate_features": agg_stats,
        "aggregate_median_r": float(np.median(agg_r)),
        "aggregate_features_r_ge_0.80": int(sum(r >= 0.80 for r in agg_r)),
        "host_features": host_stats,
        "host_min_r": min(v["r"] for v in host_stats.values()),
        "counters": builder.status()["counters"],
        "risk_delta_full_live": risk_delta(
            engine, live_agg, live_host, off_agg[idx], off_host[idx]),
        "risk_delta_host_only": risk_delta(
            engine, off_agg[idx], live_host, off_agg[idx], off_host[idx]),
        "risk_delta_aggregate_only": risk_delta(
            engine, live_agg, off_host[idx], off_agg[idx], off_host[idx]),
    }
    print("packet path done", report["packet_path"]["aggregate_median_r"],
          report["packet_path"]["host_min_r"], flush=True)

    # 3. Combined deployment arm: aggregate from flow records (full
    #    coverage) + host from subset packets. This is the scoped-host
    #    deployment configuration; coverage_ratio denominator is the
    #    full aggregate, as in training.
    builder = LiveStateBuilder(emit_grace_s=1e9, allowed_lateness_s=1e9,
                               aggregate_from_packets=False,
                               host_stream_expected=True)
    for pkt in merge_sorted_packets(paths):
        builder.ingest_packet(*pkt)
    for rec in cic_csv_records(
            ROOT / "data/raw/CIC-IDS2018" / f"{DAY}_TrafficForML_CICFlowMeter.csv"):
        builder.ingest_flow(rec)
    builder.flush()
    idx, live_states = align(builder.pop_states(), offline_epochs)
    live_agg = np.stack([s.aggregate for s in live_states])
    live_host = np.stack([s.host for s in live_states])
    host_stats = feature_stats(live_host, off_host[idx], HOST_FEATURES)
    agg_stats = feature_stats(live_agg, off_agg[idx], AGG_FEATURES)
    report["combined_path"] = {
        "states_aligned": len(idx),
        "host_features": host_stats,
        "host_min_r": min(v["r"] for v in host_stats.values()),
        "aggregate_min_r": min(v["r"] for v in agg_stats.values()),
        "aggregate_max_rel_mae": max(v["rel_mae"]
                                     for v in agg_stats.values()),
        "counters": builder.status()["counters"],
        "risk_delta": risk_delta(engine, live_agg, live_host,
                                 off_agg[idx], off_host[idx]),
    }
    print("combined path done", report["combined_path"]["host_min_r"],
          flush=True)

    # Verdicts vs predeclared criteria.
    fp, pp = report["flow_path"], report["packet_path"]
    report["verdicts"] = {
        "flow_aggregate_exact": bool(fp["min_r"] >= 0.999
                                     and fp["max_rel_mae"] <= 0.001),
        "flow_risk": bool(fp["risk_delta"]["median_abs_delta"] <= 0.001
                          and fp["risk_delta"]["p95_abs_delta"] <= 0.01),
        "packet_host": bool(pp["host_min_r"] >= 0.99),
        "packet_host_risk": bool(
            pp["risk_delta_host_only"]["median_abs_delta"] <= 0.01
            and pp["risk_delta_host_only"]["p95_abs_delta"] <= 0.05),
        "packet_aggregate": bool(pp["aggregate_median_r"] >= 0.90
                                 and pp["aggregate_features_r_ge_0.80"] >= 18),
        "combined_host": bool(
            report["combined_path"]["host_min_r"] >= 0.99),
        "combined_risk": bool(
            report["combined_path"]["risk_delta"]["median_abs_delta"] <= 0.01
            and report["combined_path"]["risk_delta"]["p95_abs_delta"] <= 0.05),
        "packet_aggregate_risk": bool(
            pp["risk_delta_aggregate_only"]["median_abs_delta"] <= 0.05
            and pp["risk_delta_aggregate_only"]["p95_abs_delta"] <= 0.15),
    }
    out = ROOT / "reports/live_parity.json"
    out.write_text(json.dumps(report, indent=2))
    print(json.dumps(report["verdicts"], indent=2))
    print("wrote", out)


if __name__ == "__main__":
    main()
