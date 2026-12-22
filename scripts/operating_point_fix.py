"""Operating-point fix evaluation (ADR-0052 predeclared).

Fixed threshold 0.5 all horizons/models, equal blend weights,
episode merging gap<=3 windows (raw also reported). Cached member
scores only; no retraining, no test-chosen quantities. Old-protocol
(val FPR<=5%) numbers reported alongside via prog.evaluate.
No promotion.
"""
from __future__ import annotations

import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import (average_precision_score, f1_score,
                             roc_auc_score)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import scripts.programme_gru_host_own as prog  # noqa: E402

THRESHOLD = 0.5
MERGE_GAP = 3


def merged_episodes(alert: np.ndarray, y: np.ndarray,
                    gap: int = MERGE_GAP) -> tuple[int, int]:
    """Alert runs separated by <=gap non-alert windows = one episode.

    False = no attack target in merged span or 10 steps after.
    """
    runs = []
    i = 0
    while i < len(alert):
        if alert[i]:
            j = i
            while j + 1 < len(alert) and alert[j + 1]:
                j += 1
            runs.append([i, j])
            i = j + 1
        else:
            i += 1
    merged: list[list[int]] = []
    for r in runs:
        if merged and r[0] - merged[-1][1] - 1 <= gap:
            merged[-1][1] = r[1]
        else:
            merged.append(list(r))
    false_ep = sum(1 for a, b in merged
                   if y[a:min(len(y), b + 11)].sum() == 0)
    return len(merged), int(false_ep)


def evaluate_fixed(pv, pt, val, test, threshold=THRESHOLD):
    horizons = {}
    for i, sec in enumerate(prog.HORIZON_SECONDS):
        y, p = test["y"][:, i], pt[:, i]
        pred = p >= threshold
        horizons[f"{sec}s"] = {
            "threshold": threshold,
            "test_f1": float(f1_score(y, pred, zero_division=0)),
            "test_precision": float(y[pred].mean()) if pred.any() else 0.0,
            "test_recall": float(pred[y == 1].mean()),
            "test_fpr": float(pred[y == 0].mean()),
            "test_roc_auc": float(roc_auc_score(y, p)),
            "test_pr_auc": float(average_precision_score(y, p)),
            "per_day_f1": {d: float(f1_score(
                test["y"][test["days"] == d, i],
                pt[test["days"] == d, i] >= threshold, zero_division=0))
                for d in prog.DAYS["test"]},
        }
    episodes = false_ep = merged = merged_false = caught = total = 0
    for day in prog.DAYS["test"]:
        mask = test["days"] == day
        alert = pt[mask, 0] >= threshold
        ep, fep = prog.alert_episodes(alert, test["y"][mask, 0])
        mep, mfep = merged_episodes(alert, test["y"][mask, 0])
        episodes += ep; false_ep += fep
        merged += mep; merged_false += mfep
        onsets = np.where(test["onset"][mask] == 1)[0]
        total += len(onsets)
        caught += int(alert[onsets].sum()) if len(onsets) else 0
    return {
        "horizons": horizons,
        "mean_test_f1": float(np.mean(
            [v["test_f1"] for v in horizons.values()])),
        "mean_test_roc_auc": float(np.mean(
            [v["test_roc_auc"] for v in horizons.values()])),
        "mean_test_pr_auc": float(np.mean(
            [v["test_pr_auc"] for v in horizons.values()])),
        "per_day_h1_f1": horizons["30s"]["per_day_f1"],
        "quiet_day_h1_f1_mean": float(np.mean(
            [horizons["30s"]["per_day_f1"][d]
             for d in prog.DAYS["test"][:2]])),
        "alert_episodes_raw_h1": int(episodes),
        "false_alert_episodes_raw_h1": int(false_ep),
        "alert_episodes_merged_h1": int(merged),
        "false_alert_episodes_merged_h1": int(merged_false),
        "onsets": {"total": int(total), "caught_at_or_before": int(caught)},
    }


def load_scores(val, test):
    cache = np.load(ROOT / "data/ensemble_blend_cache.npz")
    scores = {m: (cache[f"{m}_pv"], cache[f"{m}_pt"]) for m in
              ("gru_host_full_coverage", "sentinelnet_full_coverage",
               "world_model_v5")}
    per_seed = {}
    for label, cdir, prefix in (("world_model_v2", "world_model_v2_cache", "v2"),
                                ("world_model_v4", "world_model_v4_cache", "v4"),
                                ("world_model_v5", "world_model_v5_cache", "v5")):
        runs = [pickle.loads((ROOT / f"data/{cdir}/{prefix}_seed{s}.pkl")
                             .read_bytes()) for s in prog.SEEDS]
        per_seed[label] = [(r["pv"], r["pt"]) for r in runs]
        if label not in scores:
            scores[label] = (np.mean([r["pv"] for r in runs], 0),
                             np.mean([r["pt"] for r in runs], 0))
    for m, (pv, pt) in scores.items():
        assert pv.shape == val["y"].shape and pt.shape == test["y"].shape, m
    return scores, per_seed


def main() -> None:
    t0 = time.time()
    _, val, test = prog.load_data(10, 30, augmented=True)
    scores, per_seed = load_scores(val, test)
    arms = dict(scores)
    arms["blend_equal_v5"] = (
        np.mean([scores[m][0] for m in ("gru_host_full_coverage",
                 "sentinelnet_full_coverage", "world_model_v5")], 0),
        np.mean([scores[m][1] for m in ("gru_host_full_coverage",
                 "sentinelnet_full_coverage", "world_model_v5")], 0))
    arms["blend_equal_v2_exploratory"] = (
        np.mean([scores[m][0] for m in ("gru_host_full_coverage",
                 "sentinelnet_full_coverage", "world_model_v2")], 0),
        np.mean([scores[m][1] for m in ("gru_host_full_coverage",
                 "sentinelnet_full_coverage", "world_model_v2")], 0))

    results = {}
    for name, (pv, pt) in arms.items():
        fixed = evaluate_fixed(pv, pt, val, test)
        old = prog.evaluate(pv, pt, val, test)
        results[name] = {
            "fixed_threshold_0p5": fixed,
            "old_protocol_val_fpr5": {
                "mean_test_f1": old["mean_test_f1"],
                "alert_episodes_test_h1": old["alert_episodes_test_h1"],
                "false_alert_episodes_h1": old["false_alert_episodes_h1"],
                "onsets": old["onsets"],
                "quiet_day_h1_f1_mean": old["quiet_day_h1_f1_mean"],
                "mean_test_ece": old["mean_test_ece"],
                "mean_val_roc_auc": old["mean_val_roc_auc"],
            },
        }
        print(name, "fixed F1", round(fixed["mean_test_f1"], 4),
              "mergedEp", fixed["alert_episodes_merged_h1"],
              "rawEp", fixed["alert_episodes_raw_h1"],
              "onsets", fixed["onsets"]["caught_at_or_before"], "/",
              fixed["onsets"]["total"],
              "| old F1", round(old["mean_test_f1"], 4),
              "oldEp", old["alert_episodes_test_h1"], flush=True)

    seed_spread = {}
    for label, runs in per_seed.items():
        f1s = [evaluate_fixed(pv, pt, val, test)["mean_test_f1"]
               for pv, pt in runs]
        seed_spread[label] = {"per_seed_f1": [round(f, 4) for f in f1s],
                              "mean": float(np.mean(f1s)),
                              "sd": float(np.std(f1s))}
        print(label, "per-seed fixed F1", seed_spread[label], flush=True)

    blend = results["blend_equal_v5"]["fixed_threshold_0p5"]
    v5 = results["world_model_v5"]["fixed_threshold_0p5"]
    bars = {
        "primary_blend_f1_ge_0p757": blend["mean_test_f1"] >= 0.757,
        "primary_blend_merged_episodes_le_42":
            blend["alert_episodes_merged_h1"] <= 42,
        "primary_blend_onsets_ge_1":
            blend["onsets"]["caught_at_or_before"] >= 1,
        "v5_f1_ge_0p707": v5["mean_test_f1"] >= 0.707,
        "v5_merged_episodes_le_61": v5["alert_episodes_merged_h1"] <= 61,
    }
    print("bars", bars, flush=True)
    report = {
        "protocol": ("ADR-0052 predeclared. Fixed threshold 0.5 all "
                     "horizons/models, equal blend weights, episode "
                     "merging gap<=3 windows (raw reported). Cached "
                     "ensemble scores, no retraining, no test-chosen "
                     "quantities. Old val-FPR<=5% protocol alongside. "
                     "No promotion."),
        "threshold": THRESHOLD, "merge_gap_windows": MERGE_GAP,
        "results": results, "per_seed_spread": seed_spread,
        "bars": bars,
        "decision_rows": [
            {"model": f"{name} fixed-thr 0.5 (ADR-0052)",
             "f1": r["fixed_threshold_0p5"]["mean_test_f1"],
             "roc": r["fixed_threshold_0p5"]["mean_test_roc_auc"],
             "val_roc": r["old_protocol_val_fpr5"]["mean_val_roc_auc"],
             "quiet": r["fixed_threshold_0p5"]["quiet_day_h1_f1_mean"],
             "onsets": (f"{r['fixed_threshold_0p5']['onsets']['caught_at_or_before']}"
                        f"/{r['fixed_threshold_0p5']['onsets']['total']}"),
             "ece": r["old_protocol_val_fpr5"]["mean_test_ece"],
             "episodes":
                 r["fixed_threshold_0p5"]["alert_episodes_merged_h1"]}
            for name, r in results.items()],
        "runtime_seconds": round(time.time() - t0, 1),
    }
    out = ROOT / "reports/operating_point_fix.json"
    out.write_text(json.dumps(report, indent=2))
    print("wrote", out, flush=True)


if __name__ == "__main__":
    main()
