"""R1: calibration + lead-time evaluation of the champion model.

Calibration: Brier score, log loss, ECE (10 bins) per horizon on validation
and test; temperature scaling fitted on validation only, applied to test.
Lead time: for each attack onset in test days (last_attack=0 -> y_attack_h1=1),
how many 30s steps before the onset did the h1 risk first cross its
validation threshold, within a 20-step (10 min) lookback? Also counts alert
episodes with no onset following within 10 steps (false early warnings).

Writes reports/calibration_leadtime.json. No threshold tuning on test.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import minimize_scalar
from sklearn.metrics import brier_score_loss, log_loss

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.pipeline.m2_inference import ForecastEngine  # noqa: E402

HORIZONS = (1, 2, 4, 10)
VAL_DAYS = ["Thursday-22-02-2018", "Friday-23-02-2018"]
TEST_DAYS = ["Wednesday-28-02-2018", "Thursday-01-03-2018", "Friday-02-03-2018"]


def load_day(day: str) -> dict:
    path = ROOT / "data/sequences_unified" / f"{day}_TrafficForML_CICFlowMeter.npz"
    with np.load(path) as d:
        return {k: np.asarray(d[k]) for k in d}


def predict(engine: ForecastEngine, X: np.ndarray):
    xn = np.nan_to_num((X - engine.mean) / engine.std).astype(np.float32)
    logits_out = []
    with torch.no_grad():
        for i in range(0, len(xn), 512):
            logits, _ = engine.model(torch.tensor(xn[i:i + 512]))
            logits_out.append(logits.numpy())
    logits = np.concatenate(logits_out)
    return logits, 1 / (1 + np.exp(-logits))


def ece(y: np.ndarray, p: np.ndarray, bins: int = 10) -> float:
    edges = np.linspace(0, 1, bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (p > lo) & (p <= hi) if lo > 0 else (p >= lo) & (p <= hi)
        if mask.sum():
            total += mask.mean() * abs(y[mask].mean() - p[mask].mean())
    return float(total)


def calibration_block(y: np.ndarray, p: np.ndarray) -> dict:
    return {
        "brier": float(brier_score_loss(y, p)),
        "log_loss": float(log_loss(y, np.clip(p, 1e-7, 1 - 1e-7))),
        "ece_10bin": ece(y, p),
        "prevalence": float(y.mean()),
        "mean_predicted": float(p.mean()),
    }


def main() -> None:
    engine = ForecastEngine()
    splits = {}
    for name, days in (("validation", VAL_DAYS), ("test", TEST_DAYS)):
        per_day = {}
        all_logits, all_y = [], {h: [] for h in HORIZONS}
        for day in days:
            d = load_day(day)
            logits, probs = predict(engine, d["X"])
            per_day[day] = {"logits": logits, "probs": probs, "data": d}
            all_logits.append(logits)
            for h in HORIZONS:
                all_y[h].append(d[f"y_attack_h{h}"])
        splits[name] = {
            "per_day": per_day,
            "logits": np.concatenate(all_logits),
            "y": {h: np.concatenate(all_y[h]) for h in HORIZONS},
        }

    report: dict = {"horizons": {}, "lead_time": {}}
    # Temperature per horizon, fitted on validation logits only.
    for i, h in enumerate(HORIZONS):
        yv, lv = splits["validation"]["y"][h], splits["validation"]["logits"][:, i]
        yt, lt = splits["test"]["y"][h], splits["test"]["logits"][:, i]
        pv, pt = 1 / (1 + np.exp(-lv)), 1 / (1 + np.exp(-lt))

        def nll(log_t: float) -> float:
            p = 1 / (1 + np.exp(-lv / np.exp(log_t)))
            return float(log_loss(yv, np.clip(p, 1e-7, 1 - 1e-7)))

        fit = minimize_scalar(nll, bounds=(-2, 2), method="bounded")
        temperature = float(np.exp(fit.x))
        pt_scaled = 1 / (1 + np.exp(-lt / temperature))
        report["horizons"][f"{h * 30}s"] = {
            "temperature_fitted_on_validation": temperature,
            "validation": calibration_block(yv, pv),
            "test_raw": calibration_block(yt, pt),
            "test_temperature_scaled": calibration_block(yt, pt_scaled),
        }

    # Lead time on test days, h1 risk vs its validation threshold.
    thr = engine.thresholds[1]
    lead_steps: list[int] = []
    onset_detail = []
    false_episodes = 0
    alert_episodes = 0
    for day, bundle in splits["test"]["per_day"].items():
        d, probs = bundle["data"], bundle["probs"][:, 0]
        alert = probs >= thr
        onsets = np.where(d["y_onset_h1"] == 1)[0]
        for onset in onsets:
            first = None
            for back in range(0, 21):
                idx = onset - back
                if idx < 0:
                    break
                if alert[idx] and (idx == 0 or not alert[idx - 1] or back == 0):
                    first = back
                    break
            # walk back to episode start
            if alert[onset]:
                start = onset
                while start > 0 and alert[start - 1] and onset - start < 20:
                    start -= 1
                first = onset - start
            lead_steps.append(int(first) if first is not None else -1)
            onset_detail.append({"day": day, "sequence_index": int(onset),
                                 "lead_steps_30s": int(first) if first is not None else None})
        # alert episodes: contiguous alert runs; false if no attack target
        # within the run or 10 steps after it ends
        i = 0
        y = d["y_attack_h1"]
        while i < len(alert):
            if alert[i]:
                j = i
                while j + 1 < len(alert) and alert[j + 1]:
                    j += 1
                alert_episodes += 1
                window = y[i:min(len(y), j + 11)]
                if window.sum() == 0:
                    false_episodes += 1
                i = j + 1
            else:
                i += 1
    caught = [s for s in lead_steps if s >= 0]
    report["lead_time"] = {
        "threshold_h1": thr,
        "test_onsets": len(lead_steps),
        "onsets_with_alert_at_or_before": len(caught),
        "lead_steps_30s_each": lead_steps,
        "median_lead_seconds_caught": float(np.median(caught) * 30) if caught else None,
        "alert_episodes_test": alert_episodes,
        "false_alert_episodes_no_attack_within_5min": false_episodes,
        "onset_detail": onset_detail,
        "caveat": "Only 5 onsets in the test split; lead-time distribution is indicative, not statistical.",
    }

    out = ROOT / "reports/calibration_leadtime.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
