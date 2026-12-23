"""Offline SentinelGraph CLI: PCAP or CSV in, forecast timeline out.

Fully offline: no network, no server. Inputs:
  .pcap/.pcapng   packet capture, parsed into 30 s states (aggregate+host)
  CIC flow CSV    CICFlowMeter export with a Timestamp column
  sequence CSV    24 aggregate-feature columns, one 30 s state per row
                  (the samples/ format; aggregate-only, labelled degraded)

Output: JSON (default) or text summary with the risk timeline, flagged
windows, ordinal stage progression (ADR-0062 proxy, not a MITRE
assignment), MITRE candidate + abstention, and top driving features
(gradient-times-input attribution, not SHAP).

Example:
  PYTHONPATH=. .venv/bin/python scripts/sentinel_cli.py samples/dashboard_attack_true_positive.csv
  PYTHONPATH=. .venv/bin/python scripts/sentinel_cli.py capture.pcap --format text
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.pipeline.champion import ChampionEngine
from src.pipeline.live_ingestion import (LiveStateBuilder, cic_csv_records,
                                         iter_pcap_packets)
from src.pipeline.stage_monotonicity import STAGE_NAMES, stage_of


def states_from_pcap(path: Path):
    builder = LiveStateBuilder()
    for pkt in iter_pcap_packets(path):
        builder.ingest_packet(*pkt)
    builder.flush()
    return builder.pop_states()


def states_from_flow_csv(path: Path):
    builder = LiveStateBuilder()
    for rec in cic_csv_records(path):
        builder.ingest_flow(rec)
    builder.flush()
    return builder.pop_states()


def states_from_sequence_csv(path: Path):
    import csv
    with path.open(newline="") as fh:
        rows = list(csv.reader(fh))
    header, data = rows[0], rows[1:]
    if len(header) != 24:
        raise ValueError(f"sequence CSV needs 24 columns, got {len(header)}")
    agg = np.asarray([[float(v) for v in r] for r in data], np.float32)
    from src.pipeline.live_ingestion import EmittedState
    return [EmittedState(bin_start=float(i * 30), aggregate=agg[i],
                         host=None, mask=0.0, flow_count=0, packet_count=0)
            for i in range(len(agg))]


def load_states(path: Path):
    suffix = path.suffix.lower()
    if suffix in (".pcap", ".pcapng", ".cap"):
        return states_from_pcap(path), "pcap"
    if suffix == ".csv":
        head = path.read_text(errors="ignore")[:4096].lower()
        if "timestamp" in head:
            return states_from_flow_csv(path), "cic_flow_csv"
        return states_from_sequence_csv(path), "sequence_csv"
    raise ValueError(f"unsupported input type: {path.suffix}")


def analyse(path: Path, stride: int = 1, max_windows: int = 500,
            engine=None) -> dict:
    states, kind = load_states(path)
    if len(states) < 10:
        raise ValueError(
            f"need at least 10 states (300 s) for one window, got {len(states)}")
    engine = engine or ChampionEngine()
    timeline = []
    starts = list(range(0, len(states) - 9, max(stride, 1)))[:max_windows]
    for s in starts:
        window = states[s:s + 10]
        agg = np.stack([w.aggregate for w in window])
        host = (np.stack([w.host for w in window])
                if all(w.host is not None for w in window) else None)
        pred = engine.predict(agg, host)
        risks = [pred["forecast_horizons"][k] for k in
                 ("30s_ahead", "60s_ahead", "120s_ahead", "300s_ahead")]
        stages = [int(v) for v in stage_of(risks)]
        timeline.append({
            "window_start_epoch": window[0].bin_start,
            "risk_by_horizon": dict(zip(
                ("30s", "60s", "120s", "300s"), risks)),
            "alert_status": pred["early_warning"]["status"],
            "flagged": pred["early_warning"]["status"] != "NORMAL",
            "stage_progression": [STAGE_NAMES[v] for v in stages],
            "stage_monotonic": all(b >= a for a, b in zip(stages, stages[1:])),
            "degraded": pred["model"]["degraded"],
            "mitre": pred["mitre_attack"],
            "top_features": pred["top_attributions"][:5],
            "attribution_method": "gradient-times-input (not SHAP)",
        })
    return {
        "input": str(path), "input_kind": kind, "offline": True,
        "states": len(states), "windows_scored": len(timeline),
        "flagged_windows": sum(t["flagged"] for t in timeline),
        "model": "SentinelNet sentinelnet-ens5-v1 (champion, unchanged)",
        "caveats": ("Sustained-risk forecasting. Early warning not "
                    "demonstrated (onsets chance-level, ADR-0055). Stage "
                    "progression is an ordinal proxy (ADR-0062), not a "
                    "MITRE assignment; MITRE stays candidate + abstention."),
        "timeline": timeline,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("input", type=Path)
    ap.add_argument("--format", choices=("json", "text"), default="json")
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--max-windows", type=int, default=500)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    result = analyse(args.input, args.stride, args.max_windows)
    if args.format == "text":
        lines = [f"{result['input']} ({result['input_kind']}): "
                 f"{result['states']} states, {result['windows_scored']} "
                 f"windows, {result['flagged_windows']} flagged"]
        for t in result["timeline"]:
            r = t["risk_by_horizon"]
            lines.append(
                f"t={t['window_start_epoch']:.0f} risk30={r['30s']:.3f} "
                f"risk300={r['300s']:.3f} {t['alert_status']} "
                f"stage={' -> '.join(t['stage_progression'])} "
                f"top={t['top_features'][0]['feature'] if t['top_features'] else '-'}")
        lines.append(result["caveats"])
        text = "\n".join(lines)
    else:
        text = json.dumps(result, indent=2)
    if args.out:
        args.out.write_text(text)
        print(f"wrote {args.out}")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
