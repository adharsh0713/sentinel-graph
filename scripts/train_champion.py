"""Train + package the SentinelNet champion ensemble (ADR-0031).

Retrains the -onset-weight variant exactly as ADR-0026 phase C
(5 seeds, aggregate+host 30s x10, val FPR<=5% thresholds on the
ensemble), saves members + manifest under models/champion/.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.benchmark_challengers import FEATURES, choose_threshold  # noqa: E402
from scripts.programme_gru_host_own import (  # noqa: E402
    DAYS, SEEDS, evaluate, load_data, train_model)
from src.pipeline.host_packet_features import FEATURES as HOST_FEATURES  # noqa: E402
from src.pipeline.sentinelnet import SentinelNet  # noqa: E402

OUT = ROOT / "models/champion"
VERSION = "sentinelnet-ens5-v1"


def main() -> None:
    data = load_data(10, 30, augmented=True)
    train_d, val, test = data
    OUT.mkdir(parents=True, exist_ok=True)
    pvs, pts, members = [], [], []
    mean = std = None
    for seed in SEEDS:
        pv, pt, model, mean, std = train_model(
            lambda d: SentinelNet(d), data, seed, onset_weight=0.0,
            return_model=True)
        path = OUT / f"member_seed{seed}.pt"
        torch.save({"state_dict": model.state_dict(), "seed": seed,
                    "input_dim": 49, "agg_dim": 24}, path)
        members.append({"seed": seed, "file": path.name,
                        "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
        pvs.append(pv)
        pts.append(pt)
        print("seed", seed, "done", flush=True)
    pv_ens, pt_ens = np.mean(pvs, 0), np.mean(pts, 0)
    thresholds = {str(h * 30): float(choose_threshold(val["y"][:, i], pv_ens[:, i])[0])
                  for i, h in enumerate((1, 2, 4, 10))}
    result = evaluate(pv_ens, pt_ens, val, test)
    # Host imputation = train mean of host block (degraded mode).
    host_mean = train_d["X"][:, :, 24:48].reshape(-1, 24).mean(0)
    manifest = {
        "version": VERSION,
        "model": "SentinelNet dual-stream delta-attention, -onset-weight, 5-seed ensemble",
        "adr": ["0026", "0031"],
        "members": members,
        "thresholds_by_horizon_seconds": thresholds,
        "threshold_rule": "per-horizon validation FPR<=5% on ensemble scores",
        "feature_contract": {
            "aggregate": list(FEATURES),
            "host": list(HOST_FEATURES),
            "coverage_mask": "host_coverage_mask (1=host stream observed, 0=imputed)",
            "sequence": "10 states x 30s, horizons 30/60/120/300s",
            "degraded_mode": "aggregate-only request: host block train-mean imputed, mask=0, labelled degraded",
        },
        "feature_mean": mean.tolist(),
        "feature_std": std.tolist(),
        "host_imputation_mean": host_mean.tolist(),
        "training": {"split": "chronological 5/2/3", "days": DAYS,
                     "seeds": list(SEEDS), "epochs": 20,
                     "loss": "class-weighted BCE + 2*L1 intensity, no onset weight"},
        "metrics_test": {k: result[k] for k in (
            "mean_test_f1", "mean_test_fpr", "mean_test_roc_auc",
            "mean_test_pr_auc", "mean_val_roc_auc", "mean_test_ece",
            "quiet_day_h1_f1_mean", "alert_episodes_test_h1",
            "false_alert_episodes_h1", "per_day_h1_f1", "onsets")},
        "caveats": [
            "Onsets 0/5: sustained-risk forecasting, not early warning",
            "Quiet-day signal partial (host subset coverage)",
            "Cross-dataset operating point does not transfer (ADR-0029)",
            "ECE ~0.14; raw probabilities, per-regime calibration (ADR-0028)",
        ],
        "rollback": "SENTINEL_MODEL=lstm serves retained models/multi_horizon/model.pt",
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest["metrics_test"], indent=2))
    print("thresholds", thresholds)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
