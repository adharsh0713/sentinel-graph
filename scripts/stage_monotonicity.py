"""ADR-0062: score champion horizon progression monotonicity on test days.

Aggregate-only degraded mode (host train-mean imputed, mask 0), labelled.
Writes reports/stage_monotonicity.json. No training, no promotion.
"""
import json
from pathlib import Path

import numpy as np
import torch

from src.pipeline.champion import ChampionEngine
from src.pipeline.stage_monotonicity import (STAGE_NAMES, STAGE_THRESHOLDS,
                                             monotonicity_report)

ROOT = Path(__file__).resolve().parents[1]
TEST_DAYS = ["Wednesday-28-02-2018", "Thursday-01-03-2018",
             "Friday-02-03-2018"]


def batch_risks(engine, X, batch=256):
    risks = []
    for i in range(0, len(X), batch):
        chunk = X[i:i + batch]
        host = np.tile(engine.host_mean, (len(chunk), 10, 1))
        mask = np.zeros((len(chunk), 10, 1), np.float32)
        full = np.concatenate([chunk, host, mask], axis=2).astype(np.float32)
        z = torch.tensor(np.nan_to_num((full - engine.mean) / engine.std),
                         dtype=torch.float32)
        with torch.no_grad():
            probs = [torch.sigmoid(m(z)[0]).numpy() for m in engine.members]
        risks.append(np.mean(probs, axis=0))
    return np.concatenate(risks)


def main():
    engine = ChampionEngine()
    per_day, all_risks, all_labels = {}, [], []
    for day in TEST_DAYS:
        path = next((ROOT / "data/sequences_unified").glob(day + "*.npz"))
        d = np.load(path)
        risks = batch_risks(engine, d["X"].astype(np.float32))
        labels = d["y_attack_h1"]
        per_day[day] = monotonicity_report(risks, labels)
        all_risks.append(risks)
        all_labels.append(labels)
        print(day, per_day[day]["all"])
    report = {
        "adr": "ADR-0062",
        "model": "sentinelnet-ens5-v1 aggregate-only degraded (host imputed, mask 0)",
        "stage_thresholds": list(STAGE_THRESHOLDS),
        "stage_names": list(STAGE_NAMES),
        "note": ("Consistency diagnostic of forecast progression. Not MITRE "
                 "assignment, not stage accuracy, not early warning."),
        "per_day": per_day,
        "pooled": monotonicity_report(np.concatenate(all_risks),
                                      np.concatenate(all_labels)),
    }
    out = ROOT / "reports/stage_monotonicity.json"
    out.write_text(json.dumps(report, indent=2))
    print("pooled", report["pooled"]["all"])
    print("wrote", out)


if __name__ == "__main__":
    main()
