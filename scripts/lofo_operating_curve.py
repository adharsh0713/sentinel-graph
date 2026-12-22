"""Decisive V6-shrunk LOFO operating-curve run (ADR-0058).

Uses existing LOFO shrunk scores (3 seeds/fold, ensemble) from
data/lofo_v6_cache; thresholds are train-only alarm-rate
quantiles pooled across horizons (ADR-0056 convention).
Operating curves per fold at 1/5/10% alarm rate, per-fold
onset AUC, DDoS ROC bootstrap CI. Also re-reports the spent
test result (V6 final base) as an operating curve with
day-level bootstrap CI. Reporting only; no test tuning.
Determinism verified by two identical short training runs.
No DANN, no promotion.
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import scripts.lofo_detached_v6 as lofo  # noqa: E402
import scripts.programme_gru_host_own as prog  # noqa: E402
from scripts.world_model_v3 import day_arrays as day_arrays49  # noqa: E402

CACHE = ROOT / "data/lofo_v6_cache"
RATES = (1, 5, 10)
SEEDS = (42, 1, 7)


def alarm_threshold(train_scores: np.ndarray, rate_pct: int) -> float:
    return float(np.quantile(train_scores.ravel(), 1 - rate_pct / 100))


def onset_auc(scores_h1: np.ndarray, onset: np.ndarray):
    if onset.sum() == 0 or onset.sum() == len(onset):
        return None
    return float(roc_auc_score(onset, scores_h1))


def curve_row(y_h1, p_h1, onset, thr):
    alert = p_h1 >= thr
    n_on = int(onset.sum())
    return {
        "threshold": float(thr),
        "f1_h1": float(f1_score(y_h1, alert, zero_division=0)),
        "alarm_rate_h1": float(alert.mean()),
        "onsets_caught": int((alert & (onset == 1)).sum()),
        "onsets_total": n_on,
        "onset_recall": (float((alert & (onset == 1)).sum() / n_on)
                         if n_on else None),
    }


def roc_bootstrap_ci(y, p, days=None, n_boot=10000, seed=42):
    rng = np.random.default_rng(seed)
    y, p = np.asarray(y), np.asarray(p)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        if len(np.unique(y[idx])) < 2:
            continue
        vals.append(roc_auc_score(y[idx], p[idx]))
    out = {"window_bootstrap_95ci": [float(np.quantile(vals, 0.025)),
                                     float(np.quantile(vals, 0.975))],
           "n_boot": len(vals)}
    if days is not None:
        uniq = sorted(set(days.tolist()))
        dvals = []
        for _ in range(n_boot):
            pick = rng.choice(uniq, size=len(uniq), replace=True)
            idx = np.concatenate([np.where(days == d)[0] for d in pick])
            if len(np.unique(y[idx])) < 2:
                continue
            dvals.append(roc_auc_score(y[idx], p[idx]))
        out["day_bootstrap_95ci"] = [float(np.quantile(dvals, 0.025)),
                                     float(np.quantile(dvals, 0.975))]
        out["days"] = uniq
    return out


def load_shrunk_fold(fold):
    runs = [dict(np.load(CACHE / f"v6_shrunk_{fold}_seed{s}.npz",
                         allow_pickle=True)) for s in SEEDS]
    return {
        "p_train": np.mean([r["train_scores"] for r in runs], 0),
        "p_held": np.mean([r["held_scores"] for r in runs], 0),
        "y_held": runs[0]["held_y"],
        "days": runs[0]["held_days"],
        "onset": runs[0]["held_onset"],
    }


def determinism_check():
    """Two identical short V6-shrunk trainings -> identical scores."""
    arrays = day_arrays49()
    train_days = [d for f, ds in lofo.FAMILIES.items() if f != "ddos"
                  for d in ds]
    tr = lofo.windows(arrays, train_days)
    mean, std = lofo.norm_stats(tr["seq"])
    xtr = lofo.to_tensor(tr["seq"][:1024], mean, std)
    taus = lofo.train_taus(np.nan_to_num((tr["seq"] - mean) / std))
    hashes, metrics = [], []
    for _ in range(2):
        model, _ = lofo.train_v6(xtr, tr["y20"][:1024], tr["r20"][:1024],
                                 42, taus, epochs=2,
                                 eread_hidden=32, eread_dropout=0.3)
        scores = lofo.predict_scores(model, xtr, "v6")
        hashes.append(hashlib.sha256(scores.tobytes()).hexdigest())
        metrics.append(float(scores.mean()))
    return {"identical_scores": hashes[0] == hashes[1],
            "score_sha256": hashes, "mean_score": metrics,
            "setup": "v6 shrunk, 2 epochs, 1024 windows, seed 42, "
                     "CPU, torch deterministic algorithms, "
                     "seeded DataLoader generator, 1 thread",
            "remaining_nondeterminism": "none observed on CPU short "
            "run; full-length multi-worker LOFO retrains were not "
            "rerun (existing scores reused per ADR-0058); GPU not "
            "used. PYTHONHASHSEED set in-process does not affect "
            "already-started interpreter hash seed."}


def main():
    t0 = time.time()
    det = determinism_check()
    print("determinism", det["identical_scores"], det["mean_score"],
          flush=True)

    per_fold = {}
    for fold in lofo.FAMILIES:
        d = load_shrunk_fold(fold)
        y, p, onset = d["y_held"][:, 0], d["p_held"][:, 0], d["onset"]
        per_fold[fold] = {
            "n_held": int(len(y)),
            "positives_h1": int(y.sum()),
            "prevalence_h1": float(y.mean()),
            "roc_h1": float(roc_auc_score(y, p)),
            "onset_auc": onset_auc(p, onset),
            "onsets_total": int(onset.sum()),
            "operating_curve": {
                f"alarm_{r}pct": curve_row(
                    y, p, onset, alarm_threshold(d["p_train"], r))
                for r in RATES},
            # Supplementary diagnostic only: threshold at held-fold
            # score quantile (matched realised alarm rate). Not
            # train-only, not used in the predeclared verdict.
            "matched_alarm_diagnostic": {
                f"alarm_{r}pct": curve_row(
                    y, p, onset, float(np.quantile(p, 1 - r / 100)))
                for r in RATES},
        }
        if fold == "ddos":
            per_fold[fold]["roc_ci"] = roc_bootstrap_ci(y, p, d["days"])
        print(fold, "roc", round(per_fold[fold]["roc_h1"], 3),
              {r: round(per_fold[fold]["operating_curve"]
                        [f"alarm_{r}pct"]["f1_h1"], 3) for r in RATES},
              flush=True)

    mean_f1 = {f"alarm_{r}pct": float(np.mean(
        [per_fold[f]["operating_curve"][f"alarm_{r}pct"]["f1_h1"]
         for f in per_fold])) for r in RATES}
    ddos = per_fold["ddos"]
    ci = ddos["roc_ci"]["window_bootstrap_95ci"]
    passed = (mean_f1["alarm_5pct"] > 0.5
              and ddos["operating_curve"]["alarm_5pct"]["f1_h1"] > 0.5
              and ci[0] > 0.5)
    if passed:
        verdict = "PASS"
    elif ci[0] > 0.5:
        verdict = "FAIL_CALIBRATION_ONLY"
    else:
        verdict = "FAIL_ROC_CI_OVERLAPS_0.5_DANN_TRIGGERED"

    # Spent test re-report: V6 final base, train-only thresholds.
    arrays = day_arrays49()
    train_days = [d for ds in lofo.FAMILIES.values() for d in ds]
    te = lofo.windows(arrays, prog.DAYS["test"])
    p_train = np.mean([np.load(CACHE / f"final_base_seed{s}.npz")
                       ["train_scores"] for s in prog.SEEDS], 0)
    p_test = np.mean([np.load(CACHE / f"final_base_seed{s}.npz")
                      ["test_scores"] for s in prog.SEEDS], 0)
    y, p, onset = te["y"][:, 0], p_test[:, 0], te["onset"]
    rng = np.random.default_rng(42)
    test_curve = {}
    for r in RATES:
        thr = alarm_threshold(p_train, r)
        row = curve_row(y, p, onset, thr)
        boot = []
        for _ in range(10000):
            pick = rng.choice(prog.DAYS["test"], size=3, replace=True)
            idx = np.concatenate([np.where(te["days"] == d)[0]
                                  for d in pick])
            boot.append(f1_score(y[idx], p[idx] >= thr, zero_division=0))
        row["day_bootstrap_95ci_f1"] = [float(np.quantile(boot, 0.025)),
                                        float(np.quantile(boot, 0.975))]
        test_curve[f"alarm_{r}pct"] = row
    test_block = {"model": "world_model_v6_final_base_spent_test",
                  "roc_h1": float(roc_auc_score(y, p)),
                  "onset_auc": onset_auc(p, onset),
                  "onsets_total": int(onset.sum()),
                  "operating_curve": test_curve}

    report = {
        "adr": "0058 predeclared / 0059 results",
        "protocol": "V6-shrunk LOFO operating curves, train-only "
                    "alarm-rate thresholds; spent test re-reported "
                    "as operating curve; no DANN; no promotion",
        "decision_rows": [{
            "model": "world_model_v6_shrunk_lofo",
            "f1": mean_f1["alarm_5pct"],
            "roc": float(np.mean([per_fold[f]["roc_h1"]
                                  for f in per_fold])),
            "val_roc": 0.0,
            "quiet": per_fold["ddos"]["operating_curve"]
                     ["alarm_5pct"]["f1_h1"],
            "onsets": f"{sum(per_fold[f]['operating_curve']['alarm_5pct']['onsets_caught'] for f in per_fold)}/"
                      f"{sum(per_fold[f]['onsets_total'] for f in per_fold)}",
            "ece": 0.0, "episodes": 0,
            "verdict": verdict,
        }],
        "determinism": det,
        "lofo_v6_shrunk": {"per_fold": per_fold,
                           "mean_f1_h1": mean_f1,
                           "verdict": verdict,
                           "pass_criteria": {
                               "mean_f1_alarm5_gt_0.5":
                                   bool(mean_f1["alarm_5pct"] > 0.5),
                               "ddos_f1_alarm5_gt_0.5": bool(
                                   ddos["operating_curve"]
                                   ["alarm_5pct"]["f1_h1"] > 0.5),
                               "ddos_roc_ci_excludes_0.5":
                                   bool(ci[0] > 0.5)}},
        "test_operating_curve": test_block,
        "runtime_seconds": time.time() - t0,
    }
    out = ROOT / "reports/lofo_operating_curve.json"
    out.write_text(json.dumps(report, indent=1))
    print(json.dumps({"mean_f1": mean_f1, "verdict": verdict,
                      "ddos_roc": ddos["roc_h1"], "ddos_ci": ci,
                      "test_curve": {k: (round(v["f1_h1"], 3),
                                         v["onsets_caught"])
                                     for k, v in test_curve.items()}},
                     indent=1))
    print("wrote", out)


if __name__ == "__main__":
    main()
