"""Remaining programme phases 1-2 (ADR-0027/0028).

Phase 1: predeclared coverage-feature retest (GRU+host, SentinelNet).
Phase 2: calibration regime work on cached ensemble scores.
Locked protocol, val FPR<=5% thresholds, no test tuning, no promotion.
Ensemble scores (train/val/test) cached under data/programme_cache/.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.programme_gru_host_own import (  # noqa: E402
    HOST_GROUPS, SEEDS, decision_row, evaluate, load_data, make_factory,
    strip_private, summarise, train_model, write_report)
from src.pipeline.host_packet_features import FEATURES as HOST_FEATURES  # noqa: E402

CACHE = ROOT / "data/programme_cache"
DROP = HOST_GROUPS["packet_shape_coverage"]
KEEP = [f for f in HOST_FEATURES if f not in DROP]

ARMS = {
    "gru_host_full": ({"kind": "gru", "hidden": 64, "dropout": 0.2}, None),
    "gru_host_minus_cov": ({"kind": "gru", "hidden": 64, "dropout": 0.2}, KEEP),
    "sentinelnet_full": ({"kind": "sentinelnet", "kwargs": {}}, None),
    "sentinelnet_minus_cov": ({"kind": "sentinelnet", "kwargs": {}}, KEEP),
}


def _run(args):
    spec, data, seed = args
    torch.set_num_threads(1)
    pv, pt, model, mean, std = train_model(
        make_factory(spec), data, seed, onset_weight=0.0, return_model=True)
    X = data[0]["X"]
    xn = np.nan_to_num((X - mean) / std).astype(np.float32)
    with torch.no_grad():
        ptr = np.concatenate([
            torch.sigmoid(model(torch.tensor(xn[i:i + 1024]))[0]).numpy()
            for i in range(0, len(xn), 1024)])
    return ptr, pv, pt


def run_arm(name, spec, keep):
    cache = CACHE / f"remaining_{name}.npz"
    data = load_data(10, 30, augmented=True, host_groups=keep)
    if cache.exists():
        z = np.load(cache)
        ptrs, pvs, pts = z["ptr"], z["pv"], z["pt"]
        print(name, "scores from cache", flush=True)
    else:
        import multiprocessing as mp
        with mp.get_context("fork").Pool(4) as pool:
            results = pool.map(_run, [(spec, data, s) for s in SEEDS])
        ptrs = np.stack([r[0] for r in results])
        pvs = np.stack([r[1] for r in results])
        pts = np.stack([r[2] for r in results])
        np.savez_compressed(cache, ptr=ptrs, pv=pvs, pt=pts)
    runs = [evaluate(pvs[i], pts[i], data[1], data[2]) for i in range(len(SEEDS))]
    ensemble = evaluate(pvs.mean(0), pts.mean(0), data[1], data[2])
    print(name, "ENS F1", round(ensemble["mean_test_f1"], 4),
          "quiet", round(ensemble["quiet_day_h1_f1_mean"], 4),
          "ECE", round(ensemble["mean_test_ece"], 4),
          "episodes", ensemble["alert_episodes_test_h1"],
          "valROC", round(ensemble["mean_val_roc_auc"], 4), flush=True)
    return {"seeds": list(SEEDS), **summarise(runs), "ensemble": ensemble}, data


def phase1():
    report = {"protocol": (
        "ADR-0027 predeclared retest. Dropped group mean-imputed. "
        "Criteria declared in ADR-0027 before evaluation.")}
    results = {}
    for name, (spec, keep) in ARMS.items():
        results[name], _ = run_arm(name, spec, keep)
        report[name] = results[name]
    verdict = {}
    for family in ("gru_host", "sentinelnet"):
        full = results[f"{family}_full"]["ensemble"]
        minus = results[f"{family}_minus_cov"]["ensemble"]
        verdict[family] = {
            "f1_delta": minus["mean_test_f1"] - full["mean_test_f1"],
            "quiet_delta": minus["quiet_day_h1_f1_mean"] - full["quiet_day_h1_f1_mean"],
            "ece_delta": minus["mean_test_ece"] - full["mean_test_ece"],
            "episodes_ratio": minus["alert_episodes_test_h1"] / max(1, full["alert_episodes_test_h1"]),
            "val_roc_delta": minus["mean_val_roc_auc"] - full["mean_val_roc_auc"],
        }
    checks = {
        "f1_gain_one_family": max(v["f1_delta"] for v in verdict.values()) >= 0.02,
        "f1_no_family_worse_than_-0.01": min(v["f1_delta"] for v in verdict.values()) >= -0.01,
        "quiet_drop_le_0.03": min(v["quiet_delta"] for v in verdict.values()) >= -0.03,
        "ece_increase_le_0.03": max(v["ece_delta"] for v in verdict.values()) <= 0.03,
        "episodes_increase_le_25pct": max(v["episodes_ratio"] for v in verdict.values()) <= 1.25,
        "val_roc_drop_le_0.02": min(v["val_roc_delta"] for v in verdict.values()) >= -0.02,
    }
    report["verdict"] = {"deltas": verdict, "criteria": checks,
                         "adopt_minus_group": all(checks.values())}
    report["decision_rows"] = [decision_row(k, v) for k, v in results.items()]
    write_report("coverage_feature_retest.json", report)
    print(json.dumps(report["verdict"], indent=2))


if __name__ == "__main__":
    phase1()
