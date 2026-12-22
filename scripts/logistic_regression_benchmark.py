"""Logistic regression benchmark (ADR-0054 section 4, predeclared).

One figure under the current protocol, replacing the historical
"0.012 to 0.48" range (aggregate-only / pre-correction figures):
chronological 5/2/3 day split, corrected 30s grid, aggregate+host
features at full coverage (24 aggregate + 24 host + coverage mask
= 49 channels; uncovered train days Tue-20/Wed-21 host block
train-mean imputed + mask, exactly as the full-coverage
GRU/SentinelNet arms), horizons 30/60/120/300s.

Representation choice, stated a priori: the 10-state history is
flattened (10 x 49 = 490 features), so logistic regression sees the
same history window as the sequence models; a last-state-only input
would handicap it by construction. No hand-built summary features.
Standardisation is fitted on train windows only. One logistic
regression per horizon, recipe mirroring the earlier classical
benchmark (scripts/benchmark_batch2.py): L2, C=1.0 (sklearn
default, not tuned), class_weight="balanced" (mirrors the
class-weighted BCE of the sequence models), lbfgs, max_iter=1000.

Both threshold rules reported, neither chosen on test: fixed 0.5
(ADR-0052) and per-horizon validation FPR<=5% (old protocol, via
programme evaluate()). Overall F1/ROC/PR are means over the four
horizons (programme convention); per-day h1 F1/ROC/PR, quiet-day
h1 F1 (28 Feb + 1 Mar mean), alert episodes and onsets reported
under both rules. No promotion.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, f1_score,
                             roc_auc_score)
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import scripts.full_coverage_retrain as fc  # noqa: E402
import scripts.programme_gru_host_own as prog  # noqa: E402
from scripts.operating_point_fix import evaluate_fixed  # noqa: E402


def flatten_history(x: np.ndarray) -> np.ndarray:
    """(n, 10 states, 49 channels) -> (n, 490), state-major order."""
    return np.nan_to_num(x).reshape(len(x), -1).astype(np.float64)


def fit_predict(train: dict, val: dict, test: dict):
    """Per-horizon LR; scaler fitted on train only. Returns pv, pt."""
    f_train = flatten_history(train["X"])
    f_val = flatten_history(val["X"])
    f_test = flatten_history(test["X"])
    scaler = StandardScaler().fit(f_train)
    x_train, x_val, x_test = (scaler.transform(f)
                              for f in (f_train, f_val, f_test))
    pv = np.zeros_like(val["y"], dtype=float)
    pt = np.zeros_like(test["y"], dtype=float)
    for i in range(train["y"].shape[1]):
        # L2 penalty at untuned default strength C=1.0 (both are
        # sklearn defaults; explicit penalty=/C= are deprecated in
        # sklearn 1.10).
        clf = LogisticRegression(solver="lbfgs",
                                 class_weight="balanced", max_iter=1000,
                                 random_state=42)
        clf.fit(x_train, train["y"][:, i].astype(int))
        pv[:, i] = clf.predict_proba(x_val)[:, 1]
        pt[:, i] = clf.predict_proba(x_test)[:, 1]
    return pv, pt, scaler


def per_day_h1(pt: np.ndarray, test: dict, thresholds: dict) -> dict:
    """Per-day h1 F1 at each threshold rule; ROC/PR threshold-free."""
    out = {}
    for day in prog.DAYS["test"]:
        mask = test["days"] == day
        y, p = test["y"][mask, 0], pt[mask, 0]
        out[day] = {
            "windows": int(mask.sum()),
            "prevalence_h1": float(y.mean()),
            "roc_auc_h1": float(roc_auc_score(y, p)),
            "pr_auc_h1": float(average_precision_score(y, p)),
            "f1_h1_fixed_0p5": float(f1_score(y, p >= 0.5,
                                              zero_division=0)),
            "f1_h1_val_fpr5": float(f1_score(
                y, p >= thresholds[day], zero_division=0)),
        }
    return out


def main() -> None:
    t0 = time.time()
    # Full-coverage host features, same swap as fc.host_arms().
    original = prog.day_host_features
    prog.day_host_features = fc.full_host_features
    try:
        train, val, test = prog.load_data(10, 30, augmented=True)
    finally:
        prog.day_host_features = original
    assert train["X"].shape[1:] == (10, 49), train["X"].shape
    print("windows train/val/test", len(train["y"]), len(val["y"]),
          len(test["y"]), "features flattened", 10 * 49, flush=True)

    pv, pt, scaler = fit_predict(train, val, test)
    fixed = evaluate_fixed(pv, pt, val, test, threshold=0.5)
    old = prog.evaluate(pv, pt, val, test)
    old_thr_h1 = old["horizons"]["30s"]["threshold"]
    per_day = per_day_h1(pt, test,
                         {d: old_thr_h1 for d in prog.DAYS["test"]})

    report = {
        "protocol": (
            "ADR-0054 section 4. Chronological 5/2/3, corrected 30s "
            "grid, aggregate+host full coverage (24+24+mask=49 "
            "channels, uncovered train days host train-mean imputed "
            "+ mask as full-coverage arms), 10-state history "
            "flattened to 490 features, StandardScaler fitted on "
            "train only, one L2 logistic regression per horizon "
            "(C=1.0 default, class_weight=balanced, lbfgs, "
            "max_iter=1000; mirrors benchmark_batch2 classical "
            "recipe). Thresholds: fixed 0.5 and validation "
            "FPR<=5%, neither chosen on test. Overall = mean over "
            "horizons 30/60/120/300s. No promotion."),
        "representation": "flattened 10-state history (490 features)",
        "windows": {"train": int(len(train["y"])),
                    "val": int(len(val["y"])),
                    "test": int(len(test["y"]))},
        "scaler_fit_on": "train windows only",
        "fixed_threshold_0p5": fixed,
        "old_protocol_val_fpr5": old,
        "per_day_h1": per_day,
        "decision_rows": [
            {"model": "Logistic regression agg+host full, fixed-thr 0.5 "
                      "(ADR-0054)",
             "f1": fixed["mean_test_f1"],
             "roc": fixed["mean_test_roc_auc"],
             "pr": fixed["mean_test_pr_auc"],
             "val_roc": old["mean_val_roc_auc"],
             "quiet": fixed["quiet_day_h1_f1_mean"],
             "onsets": (f"{fixed['onsets']['caught_at_or_before']}/"
                        f"{fixed['onsets']['total']}"),
             "ece": old["mean_test_ece"],
             "episodes": fixed["alert_episodes_merged_h1"]},
            {"model": "Logistic regression agg+host full, val FPR<=5% "
                      "(ADR-0054)",
             "f1": old["mean_test_f1"],
             "roc": old["mean_test_roc_auc"],
             "pr": old["mean_test_pr_auc"],
             "val_roc": old["mean_val_roc_auc"],
             "quiet": old["quiet_day_h1_f1_mean"],
             "onsets": (f"{old['onsets']['caught_at_or_before']}/"
                        f"{old['onsets']['total']}"),
             "ece": old["mean_test_ece"],
             "episodes": old["alert_episodes_test_h1"]},
        ],
        "runtime_seconds": round(time.time() - t0, 1),
    }
    out = ROOT / "reports/logistic_regression_benchmark.json"
    out.write_text(json.dumps(report, indent=2))
    for label, res, ep_key in (
            ("fixed 0.5", fixed, "alert_episodes_merged_h1"),
            ("val FPR<=5%", old, "alert_episodes_test_h1")):
        print(label, "mean F1", round(res["mean_test_f1"], 4),
              "ROC", round(res["mean_test_roc_auc"], 4),
              "PR", round(res["mean_test_pr_auc"], 4),
              "quiet", round(res["quiet_day_h1_f1_mean"], 4),
              "episodes", res[ep_key],
              "onsets", res["onsets"], flush=True)
    print("per-day h1", json.dumps(per_day, indent=2), flush=True)
    print("wrote", out, flush=True)


if __name__ == "__main__":
    main()
