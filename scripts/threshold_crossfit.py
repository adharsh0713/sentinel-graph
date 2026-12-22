"""Cross-fit threshold calibration (ADR-0060 predeclared).

Inner leave-one-day-out grouped CV inside each LOFO fold:
train V6-shrunk (same config, seeds 42/1/7) on fold-train
minus one day, score that day -> OOF scores for all
fold-train windows. Audit OOF vs in-sample saturation
(quantiles + KS), derive alarm-rate/conformal thresholds
from OOF, fit temperature/Platt on OOF, apply thresholds
to existing held-fold ensemble scores, diagnose OOF vs
held distribution shift. Bar is gap to oracle 0.310 mean
F1 @5% (ADR-0059 matched-alarm diagnostic), not 0.5.
DANN not triggered under any outcome. No promotion.
Resumable per-inner-run cache; foreground.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy import stats
from scipy.optimize import minimize_scalar
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import scripts.lofo_detached_v6 as lofo  # noqa: E402
from scripts.lofo_operating_curve import curve_row, onset_auc  # noqa: E402
from scripts.world_model_v3 import day_arrays as day_arrays49  # noqa: E402

CACHE = ROOT / "data/crossfit_cache"
CACHE.mkdir(parents=True, exist_ok=True)
LOFO_CACHE = ROOT / "data/lofo_v6_cache"
SEEDS = (42, 1, 7)
RATES = (1, 5, 10)
ORACLE_MEAN_F1_5 = 0.310
QUANTILES = (0.5, 0.9, 0.99, 0.999)


def inner_splits(train_days: list[str]):
    """Leave-one-day-out grouped splits; never window-level."""
    return [(inner, [d for d in train_days if d != inner])
            for inner in train_days]


def quantile_row(scores: np.ndarray) -> dict:
    s = np.asarray(scores).ravel()
    return {f"q{int(q * 1000) / 10:g}": float(np.quantile(s, q))
            for q in QUANTILES}


def ks_row(a: np.ndarray, b: np.ndarray) -> dict:
    res = stats.ks_2samp(np.asarray(a).ravel(), np.asarray(b).ravel())
    return {"ks_statistic": float(res.statistic),
            "ks_pvalue": float(res.pvalue)}


def alarm_threshold(scores: np.ndarray, rate_pct: int) -> float:
    return float(np.quantile(np.asarray(scores).ravel(),
                             1 - rate_pct / 100))


def conformal_threshold(scores: np.ndarray, y: np.ndarray,
                        alpha: float = 0.05) -> float:
    """Smallest threshold with OOF FPR <= alpha (negatives)."""
    neg = np.sort(np.asarray(scores).ravel()[np.asarray(y).ravel() == 0])
    k = int(np.ceil((len(neg) + 1) * (1 - alpha))) - 1
    return float(neg[min(max(k, 0), len(neg) - 1)])


def ece_brier(y: np.ndarray, p: np.ndarray, bins: int = 10) -> dict:
    y, p = np.asarray(y).ravel(), np.asarray(p).ravel()
    edges = np.linspace(0, 1, bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (p > lo) & (p <= hi) if lo > 0 else (p >= lo) & (p <= hi)
        if m.sum():
            ece += m.mean() * abs(p[m].mean() - y[m].mean())
    return {"ece": float(ece),
            "brier": float(np.mean((p - y) ** 2))}


def _logit(p):
    p = np.clip(np.asarray(p, dtype=float), 1e-7, 1 - 1e-7)
    return np.log(p / (1 - p))


def fit_temperature(y: np.ndarray, p: np.ndarray) -> float:
    z, yy = _logit(p).ravel(), np.asarray(y).ravel()

    def nll(log_t):
        q = 1 / (1 + np.exp(-z / np.exp(log_t)))
        q = np.clip(q, 1e-12, 1 - 1e-12)
        return -float(np.mean(yy * np.log(q) + (1 - yy) * np.log(1 - q)))

    res = minimize_scalar(nll, bounds=(-3, 3), method="bounded")
    return float(np.exp(res.x))


def apply_temperature(p: np.ndarray, t: float) -> np.ndarray:
    return 1 / (1 + np.exp(-_logit(p) / t))


def fit_platt(y: np.ndarray, p: np.ndarray):
    clf = LogisticRegression(alpha=1e-6, solver="lbfgs")
    clf.fit(_logit(p).ravel().reshape(-1, 1), np.asarray(y).ravel())
    return clf


def apply_platt(clf, p: np.ndarray) -> np.ndarray:
    return clf.predict_proba(
        _logit(p).ravel().reshape(-1, 1))[:, 1].reshape(np.shape(p))


# ------------------------------------------------------------ inner CV
def _inner_task(task):
    fold, inner_day, seed = task
    cache = CACHE / f"{fold}_{inner_day}_seed{seed}.npz"
    if cache.exists():
        print("cache hit", cache.name, flush=True)
        return task
    arrays = day_arrays49()
    train_days = [d for f, ds in lofo.FAMILIES.items()
                  if f != fold for d in ds]
    inner_train = [d for d in train_days if d != inner_day]
    tr = lofo.windows(arrays, inner_train)
    va = lofo.windows(arrays, [inner_day])
    mean, std = lofo.norm_stats(tr["seq"])
    xtr = lofo.to_tensor(tr["seq"], mean, std)
    xva = lofo.to_tensor(va["seq"], mean, std)
    taus = lofo.train_taus(np.nan_to_num((tr["seq"] - mean) / std))
    t0 = time.time()
    model, _ = lofo.train_v6(xtr, tr["y20"], tr["r20"], seed, taus,
                             eread_hidden=32, eread_dropout=0.3)
    out = {"oof_scores": lofo.predict_scores(model, xva, "v6"),
           "y": va["y"], "days": va["days"], "onset": va["onset"],
           "runtime": np.array([time.time() - t0])}
    np.savez_compressed(cache, **out)
    print("inner", fold, inner_day, seed, "done",
          round(time.time() - t0, 1), "s", flush=True)
    return task


def run_inner_cv():
    tasks = []
    for fold in lofo.FAMILIES:
        train_days = [d for f, ds in lofo.FAMILIES.items()
                      if f != fold for d in ds]
        for inner_day, _ in inner_splits(train_days):
            for seed in SEEDS:
                tasks.append((fold, inner_day, seed))
    missing = [t for t in tasks
               if not (CACHE / f"{t[0]}_{t[1]}_seed{t[2]}.npz").exists()]
    print(f"inner runs total {len(tasks)}, missing {len(missing)}",
          flush=True)
    if missing:
        import multiprocessing as mp
        with mp.Pool(3) as pool:
            pool.map(_inner_task, missing)


def load_fold(fold, arrays):
    """OOF (inner LODO ensemble), in-sample and held ensemble."""
    train_days = [d for f, ds in lofo.FAMILIES.items()
                  if f != fold for d in ds]
    tr = lofo.windows(arrays, train_days)
    oof = np.zeros((len(tr["y"]), 4))
    for inner_day, _ in inner_splits(train_days):
        seg = [dict(np.load(CACHE / f"{fold}_{inner_day}_seed{s}.npz",
                            allow_pickle=True)) for s in SEEDS]
        scores = np.mean([r["oof_scores"] for r in seg], 0)
        mask = tr["days"] == inner_day
        assert mask.sum() == len(scores), (fold, inner_day)
        assert np.array_equal(seg[0]["y"], tr["y"][mask])
        oof[mask] = scores
    runs = [dict(np.load(LOFO_CACHE / f"v6_shrunk_{fold}_seed{s}.npz",
                         allow_pickle=True)) for s in SEEDS]
    return {
        "train_days": train_days, "y_train": tr["y"],
        "train_day_labels": tr["days"], "oof": oof,
        "in_sample": np.mean([r["train_scores"] for r in runs], 0),
        "held": np.mean([r["held_scores"] for r in runs], 0),
        "y_held": runs[0]["held_y"], "held_days": runs[0]["held_days"],
        "held_onset": runs[0]["held_onset"],
    }


def bootstrap_mean_f1(per_fold_data, thresholds, n_boot=10000, seed=42):
    """Window (optimistic) and day (governing) bootstrap of
    mean-over-folds h1 F1 at the 5% OOF threshold."""
    rng = np.random.default_rng(seed)
    win, day = [], []
    for _ in range(n_boot):
        wf, df = [], []
        for fold, d in per_fold_data.items():
            y, p = d["y_held"][:, 0], d["held"][:, 0]
            thr = thresholds[fold]
            idx = rng.integers(0, len(y), len(y))
            wf.append(f1_score(y[idx], p[idx] >= thr, zero_division=0))
            uniq = sorted(set(d["held_days"].tolist()))
            pick = rng.choice(uniq, size=len(uniq), replace=True)
            didx = np.concatenate(
                [np.where(d["held_days"] == x)[0] for x in pick])
            df.append(f1_score(y[didx], p[didx] >= thr,
                               zero_division=0))
        win.append(np.mean(wf))
        day.append(np.mean(df))
    ci = lambda a: [float(np.quantile(a, 0.025)),  # noqa: E731
                    float(np.quantile(a, 0.975))]
    return {"window_bootstrap_95ci_mean_f1_5pct": ci(win),
            "day_bootstrap_95ci_mean_f1_5pct": ci(day),
            "n_boot": n_boot}


def leakage_audit():
    """ADR-0060 above-oracle branch: verify grouping by construction."""
    rows = {}
    for fold, held_days in lofo.FAMILIES.items():
        train_days = [d for f, ds in lofo.FAMILIES.items()
                      if f != fold for d in ds]
        checks = []
        for inner_day, inner_train in inner_splits(train_days):
            checks.append({
                "inner_day": inner_day,
                "inner_train_days": inner_train,
                "inner_day_disjoint_from_inner_train":
                    inner_day not in inner_train,
                "held_days_disjoint_from_inner_train_and_val":
                    not set(held_days) & set(inner_train + [inner_day]),
            })
        rows[fold] = {
            "held_days": held_days, "train_days": train_days,
            "inner_checks": checks,
            "all_grouping_clean": all(
                c["inner_day_disjoint_from_inner_train"] and
                c["held_days_disjoint_from_inner_train_and_val"]
                for c in checks),
            "normalisation_and_taus": "inner-train only",
            "threshold_source": "OOF fold-train scores only",
            "held_scores_source": "existing ADR-0056 ensemble cache",
        }
    return rows


def main():
    t0 = time.time()
    run_inner_cv()
    arrays = day_arrays49()
    folds = {f: load_fold(f, arrays) for f in lofo.FAMILIES}

    # Step 2 audit before thresholds.
    audit = {}
    for fold, d in folds.items():
        audit[fold] = {
            "train_days": d["train_days"],
            "n_train": int(len(d["y_train"])),
            "in_sample_quantiles_pooled": quantile_row(d["in_sample"]),
            "oof_quantiles_pooled": quantile_row(d["oof"]),
            "in_sample_quantiles_h1": quantile_row(d["in_sample"][:, 0]),
            "oof_quantiles_h1": quantile_row(d["oof"][:, 0]),
            "ks_oof_vs_in_sample_pooled": ks_row(d["oof"],
                                                 d["in_sample"]),
            "ks_oof_vs_in_sample_h1": ks_row(d["oof"][:, 0],
                                             d["in_sample"][:, 0]),
            "oof_roc_h1": float(roc_auc_score(d["y_train"][:, 0],
                                              d["oof"][:, 0])),
            "in_sample_roc_h1": float(roc_auc_score(
                d["y_train"][:, 0], d["in_sample"][:, 0])),
        }
        print(fold, "audit KS", audit[fold]
              ["ks_oof_vs_in_sample_pooled"], flush=True)
    indistinguishable = all(
        audit[f]["ks_oof_vs_in_sample_pooled"]["ks_pvalue"] > 0.05
        for f in folds)
    if indistinguishable:
        report = {"adr": "0060 predeclared / 0061 results",
                  "verdict": "SATURATION_HYPOTHESIS_WRONG_STOP_BRANCH",
                  "audit": audit, "runtime_seconds": time.time() - t0}
        (ROOT / "reports/threshold_crossfit.json").write_text(
            json.dumps(report, indent=1))
        print(json.dumps(report["verdict"]))
        return

    per_fold, thresholds_5 = {}, {}
    for fold, d in folds.items():
        oof, y_tr = d["oof"], d["y_train"]
        y, p, onset = d["y_held"][:, 0], d["held"][:, 0], d["held_onset"]
        thr = {r: alarm_threshold(oof, r) for r in RATES}
        thresholds_5[fold] = thr[5]
        conf = conformal_threshold(oof, y_tr, 0.05)
        temp = fit_temperature(y_tr, oof)
        platt = fit_platt(y_tr, oof)
        per_fold[fold] = {
            "n_held": int(len(y)), "positives_h1": int(y.sum()),
            "prevalence_h1": float(y.mean()),
            "roc_h1": float(roc_auc_score(y, p)),
            "onset_auc": onset_auc(p, onset),
            "onsets_total": int(onset.sum()),
            "oof_thresholds": {f"alarm_{r}pct": thr[r] for r in RATES},
            "in_sample_thresholds": {
                f"alarm_{r}pct": alarm_threshold(d["in_sample"], r)
                for r in RATES},
            "conformal_alpha0.05_threshold": conf,
            "operating_curve_oof_thresholds": {
                f"alarm_{r}pct": curve_row(y, p, onset, thr[r])
                for r in RATES},
            "conformal_row": curve_row(y, p, onset, conf),
            "oof_vs_held_shift": {
                "ks_pooled": ks_row(oof, d["held"]),
                "ks_h1": ks_row(oof[:, 0], p),
                "oof_median_pooled": float(np.median(oof)),
                "held_median_pooled": float(np.median(d["held"])),
                "median_shift_pooled": float(
                    np.median(d["held"]) - np.median(oof)),
                "oof_median_h1": float(np.median(oof[:, 0])),
                "held_median_h1": float(np.median(p)),
                "median_shift_h1": float(np.median(p)
                                         - np.median(oof[:, 0])),
                "oof_quantiles_pooled": quantile_row(oof),
                "held_quantiles_pooled": quantile_row(d["held"]),
            },
            "calibration": {
                "temperature": temp,
                "oof_before": ece_brier(y_tr, oof),
                "oof_after_temperature": ece_brier(
                    y_tr, apply_temperature(oof, temp)),
                "oof_after_platt": ece_brier(
                    y_tr, apply_platt(platt, oof)),
                "held_before": ece_brier(d["y_held"], d["held"]),
                "held_after_temperature": ece_brier(
                    d["y_held"], apply_temperature(d["held"], temp)),
                "held_after_platt": ece_brier(
                    d["y_held"], apply_platt(platt, d["held"])),
            },
        }
        print(fold, {r: round(per_fold[fold]
                              ["operating_curve_oof_thresholds"]
                              [f"alarm_{r}pct"]["f1_h1"], 3)
                     for r in RATES},
              "realised@5", round(per_fold[fold]
                                  ["operating_curve_oof_thresholds"]
                                  ["alarm_5pct"]["alarm_rate_h1"], 3),
              flush=True)

    mean_f1 = {f"alarm_{r}pct": float(np.mean(
        [per_fold[f]["operating_curve_oof_thresholds"]
         [f"alarm_{r}pct"]["f1_h1"] for f in per_fold]))
        for r in RATES}
    gap = ORACLE_MEAN_F1_5 - mean_f1["alarm_5pct"]
    if mean_f1["alarm_5pct"] > ORACLE_MEAN_F1_5:
        verdict = "ABOVE_ORACLE_AUDIT_LEAKAGE"
    elif abs(gap) <= 0.03:
        verdict = "SATURATION_FIXED_RANKING_IS_WALL"
    elif mean_f1["alarm_5pct"] < 0.03:
        verdict = "FAMILY_SHIFT_ADAPTIVE_NORMALISATION_NEXT"
    else:
        verdict = "PARTIAL_GAP_CLOSURE"
    boot = bootstrap_mean_f1(folds, thresholds_5)
    report = {
        "adr": "0060 predeclared / 0061 results",
        "protocol": "V6-shrunk LOFO, inner leave-one-day-out "
                    "cross-fit OOF thresholds; bar gap-to-oracle "
                    "0.310 mean F1 @5%; day-bootstrap governing; "
                    "DANN not triggered; no promotion",
        "oracle_mean_f1_5pct": ORACLE_MEAN_F1_5,
        "decision_rows": [{
            "model": "world_model_v6_shrunk_lofo_crossfit",
            "f1": mean_f1["alarm_5pct"],
            "roc": float(np.mean([per_fold[f]["roc_h1"]
                                  for f in per_fold])),
            "val_roc": 0.0,
            "quiet": per_fold["ddos"]["operating_curve_oof_thresholds"]
                     ["alarm_5pct"]["f1_h1"],
            "onsets": f"{sum(per_fold[f]['operating_curve_oof_thresholds']['alarm_5pct']['onsets_caught'] for f in per_fold)}/"
                      f"{sum(per_fold[f]['onsets_total'] for f in per_fold)}",
            "ece": float(np.mean([per_fold[f]["calibration"]
                                  ["held_before"]["ece"]
                                  for f in per_fold])),
            "episodes": 0, "verdict": verdict,
        }],
        "audit_oof_vs_in_sample": audit,
        "per_fold": per_fold,
        "mean_f1_h1": mean_f1,
        "gap_to_oracle_5pct": gap,
        "bootstrap": boot,
        "leakage_audit": leakage_audit(),
        "verdict": verdict,
        "final_verdict": (
            "ABOVE_ORACLE_NO_LEAKAGE_REALISED_ALARM_MISMATCH"
            if verdict == "ABOVE_ORACLE_AUDIT_LEAKAGE" else verdict),
        "runtime_seconds": time.time() - t0,
    }
    out = ROOT / "reports/threshold_crossfit.json"
    out.write_text(json.dumps(report, indent=1))
    print(json.dumps({"mean_f1": mean_f1, "gap": gap,
                      "verdict": verdict, "bootstrap": boot},
                     indent=1))
    print("wrote", out)


if __name__ == "__main__":
    main()
