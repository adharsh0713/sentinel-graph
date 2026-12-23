"""W5 calibration transfer: per-day adaptive threshold (ADR-0072).

Predeclared protocol, test sealed, LOFO only, no retraining.
Step 1: KS / median-shift diagnostic, OOF vs held-out scores
per fold (pooled, h1, per held day), computed and printed
before any adaptive evaluation.
Step 2: causal per-target-day adaptive quantile threshold
from a trailing unlabeled window (N in {120, 240, 480},
60-window warm-up abstention counted as no-alarm), plus a
split-conformal corrected-quantile variant whose within-day
exchangeability assumption is stated and expected violated.
Primary alpha 5%; 1/10% descriptive. Bar: ADR-0059
matched-alarm oracle per fold. Verdict per ADR-0072: one
single N within 0.03 of oracle F1 @5% on all folds, else
close as not transferable without local labels. No further
iteration. Labels score finished alarms only.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
from scipy import stats
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
LOFO_CACHE = ROOT / "data/lofo_v6_cache"
CROSSFIT_CACHE = ROOT / "data/crossfit_cache"
FAMILIES = {
    "brute_force": ["Wednesday-14-02-2018"],
    "dos": ["Thursday-15-02-2018", "Friday-16-02-2018"],
    "ddos": ["Tuesday-20-02-2018", "Wednesday-21-02-2018"],
}
SEEDS = (42, 1, 7)
WINDOW_LENGTHS = (120, 240, 480)
WARMUP = 60
ALPHAS = (0.01, 0.05, 0.10)
PRIMARY_ALPHA = 0.05
TOLERANCE = 0.03
N_BOOT = 10000
BOOT_SEED = 42


# ------------------------------------------------------------ core rule
def conformal_order_threshold(calibration: np.ndarray,
                              alpha: float) -> float:
    """k-th smallest, k = ceil((m+1)(1-alpha)), clipped to m.

    Split-conformal finite-sample correction. Valid coverage
    needs calibration + current score exchangeable within the
    day (ADR-0072: stated, expected violated, not claimed).
    """
    s = np.sort(np.asarray(calibration, dtype=float).ravel())
    if len(s) == 0:
        raise ValueError("empty calibration set")
    k = int(np.ceil((len(s) + 1) * (1 - alpha)))
    return float(s[min(max(k, 1), len(s)) - 1])


def adaptive_alarms_day(scores: np.ndarray, n_window: int,
                        alpha: float, warmup: int = WARMUP,
                        variant: str = "quantile") -> np.ndarray:
    """Causal alarms for one day's chronological h1 scores.

    First `warmup` windows abstain (False). Thereafter the
    threshold comes from the trailing min(n_window, t) prior
    scores of the same day only: unlabeled, current score
    excluded, no future information.
    """
    s = np.asarray(scores, dtype=float).ravel()
    alarms = np.zeros(len(s), dtype=bool)
    for t in range(warmup, len(s)):
        calib = s[max(0, t - n_window):t]
        if variant == "quantile":
            thr = float(np.quantile(calib, 1 - alpha))
        elif variant == "conformal":
            thr = conformal_order_threshold(calib, alpha)
        else:
            raise ValueError(variant)
        alarms[t] = s[t] >= thr
    return alarms


def adaptive_alarms(scores: np.ndarray, days: np.ndarray,
                    n_window: int, alpha: float,
                    warmup: int = WARMUP,
                    variant: str = "quantile") -> np.ndarray:
    """Per-day adaptive alarms; state resets at day boundaries."""
    s = np.asarray(scores, dtype=float).ravel()
    days = np.asarray(days).ravel()
    alarms = np.zeros(len(s), dtype=bool)
    for day in dict.fromkeys(days.tolist()):
        idx = np.where(days == day)[0]
        if not np.array_equal(idx, np.arange(idx[0], idx[-1] + 1)):
            raise ValueError(f"held day {day} not contiguous")
        alarms[idx] = adaptive_alarms_day(
            s[idx], n_window, alpha, warmup, variant)
    return alarms


# ------------------------------------------------------------ metrics
def f1_from_counts(tp: int, fp: int, fn: int) -> float:
    denom = 2 * tp + fp + fn
    return float(2 * tp / denom) if denom else 0.0


def confusion_counts(y: np.ndarray, alarms: np.ndarray):
    y = np.asarray(y).ravel().astype(bool)
    a = np.asarray(alarms).ravel().astype(bool)
    return (int((y & a).sum()), int((~y & a).sum()),
            int((y & ~a).sum()))


def metric_row(y, alarms, onset) -> dict:
    y = np.asarray(y).ravel()
    a = np.asarray(alarms).ravel().astype(bool)
    onset = np.asarray(onset).ravel().astype(bool)
    tp, fp, fn = confusion_counts(y, a)
    caught = int((onset & a).sum())
    total = int(onset.sum())
    return {
        "f1_h1": f1_from_counts(tp, fp, fn),
        "realised_alarm_rate": float(a.mean()) if len(a) else 0.0,
        "tp": tp, "fp": fp, "fn": fn,
        "onsets_caught": caught, "onsets_total": total,
        "onset_recall": float(caught / total) if total else None,
    }


def onset_auc(scores, onset):
    onset = np.asarray(onset).ravel()
    if onset.sum() == 0 or onset.sum() == len(onset):
        return None
    return float(roc_auc_score(onset, np.asarray(scores).ravel()))


def shift_row(reference: np.ndarray, held: np.ndarray) -> dict:
    ref = np.asarray(reference, dtype=float).ravel()
    h = np.asarray(held, dtype=float).ravel()
    ks = stats.ks_2samp(ref, h)
    return {
        "ks_statistic": float(ks.statistic),
        "ks_pvalue": float(ks.pvalue),
        "reference_median": float(np.median(ref)),
        "held_median": float(np.median(h)),
        "median_shift_held_minus_reference": float(
            np.median(h) - np.median(ref)),
        "reference_q90": float(np.quantile(ref, 0.9)),
        "held_q90": float(np.quantile(h, 0.9)),
        "q90_shift_held_minus_reference": float(
            np.quantile(h, 0.9) - np.quantile(ref, 0.9)),
        "n_reference": int(len(ref)), "n_held": int(len(h)),
    }


def day_cluster_bootstrap(per_day_counts: dict, n_boot=N_BOOT,
                          seed=BOOT_SEED) -> dict:
    """Day-clustered CI of F1 from fixed causal alarms.

    Resamples held days with replacement; a 1-day fold gives
    a degenerate CI at the point value (unresolved at day
    level, labelled as such by the caller).
    """
    days = sorted(per_day_counts)
    counts = np.array([per_day_counts[d] for d in days],
                      dtype=float)
    point = f1_from_counts(*[int(x) for x in counts.sum(0)])
    if len(days) == 1:
        return {"f1_h1": point, "day_bootstrap_95ci": [point, point],
                "n_days": 1, "degenerate_single_day": True,
                "n_boot": n_boot}
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, len(days), size=(n_boot, len(days)))
    sums = counts[picks].sum(axis=1)
    tp, fp, fn = sums[:, 0], sums[:, 1], sums[:, 2]
    denom = 2 * tp + fp + fn
    f1s = np.where(denom > 0, 2 * tp / np.maximum(denom, 1), 0.0)
    return {"f1_h1": point,
            "day_bootstrap_95ci": [float(np.quantile(f1s, 0.025)),
                                   float(np.quantile(f1s, 0.975))],
            "n_days": len(days), "degenerate_single_day": False,
            "n_boot": n_boot}


def per_day_counts(y, alarms, days) -> dict:
    return {day: confusion_counts(
                np.asarray(y)[np.asarray(days) == day],
                np.asarray(alarms)[np.asarray(days) == day])
            for day in dict.fromkeys(np.asarray(days).tolist())}


def verdict(adaptive_f1: dict, oracle_f1: dict,
            tolerance: float = TOLERANCE) -> dict:
    """ADR-0072: one single N within tolerance on ALL folds.

    adaptive_f1: {n_window: {fold: f1}} at primary alpha;
    oracle_f1: {fold: f1}. Smallest passing N is named.
    """
    passing = []
    gaps = {}
    for n in sorted(adaptive_f1):
        gaps[n] = {f: float(oracle_f1[f] - adaptive_f1[n][f])
                   for f in oracle_f1}
        if all(adaptive_f1[n][f] >= oracle_f1[f] - tolerance
               for f in oracle_f1):
            passing.append(n)
    return {
        "passing_window_lengths": passing,
        "named_window_length": passing[0] if passing else None,
        "oracle_minus_adaptive_gap_f1": {str(n): gaps[n]
                                         for n in gaps},
        "verdict": ("PASS_REQUIRES_LOCAL_UNLABELED_WINDOW"
                    if passing else
                    "FAIL_NOT_TRANSFERABLE_WITHOUT_LOCAL_LABELS"),
    }


# ------------------------------------------------------------ loading
def load_fold(fold: str) -> dict:
    runs = [dict(np.load(LOFO_CACHE / f"v6_shrunk_{fold}_seed{s}.npz",
                         allow_pickle=True)) for s in SEEDS]
    held = np.mean([r["held_scores"] for r in runs], 0)
    train_days = [d for f, ds in FAMILIES.items() if f != fold
                  for d in ds]
    oof_parts = []
    for inner_day in train_days:
        seg = [dict(np.load(
            CROSSFIT_CACHE / f"{fold}_{inner_day}_seed{s}.npz",
            allow_pickle=True)) for s in SEEDS]
        oof_parts.append(np.mean([r["oof_scores"] for r in seg], 0))
    return {
        "held_scores": held, "y_held": runs[0]["held_y"],
        "held_days": runs[0]["held_days"],
        "held_onset": runs[0]["held_onset"],
        "oof_scores": np.concatenate(oof_parts),
        "train_days": train_days,
    }


def main():
    t0 = time.time()
    folds = {f: load_fold(f) for f in FAMILIES}

    # ---- Step 1 FIRST: KS / median shift, OOF vs held.
    diagnostic = {}
    for fold, d in folds.items():
        per_day = {}
        for day in FAMILIES[fold]:
            mask = d["held_days"] == day
            per_day[day] = shift_row(d["oof_scores"][:, 0],
                                     d["held_scores"][mask, 0])
        diagnostic[fold] = {
            "train_days": d["train_days"],
            "held_days": FAMILIES[fold],
            "pooled_horizons": shift_row(d["oof_scores"],
                                         d["held_scores"]),
            "h1": shift_row(d["oof_scores"][:, 0],
                            d["held_scores"][:, 0]),
            "h1_per_held_day": per_day,
        }
        h1 = diagnostic[fold]["h1"]
        print(f"[diagnostic] {fold}: KS h1 {h1['ks_statistic']:.3f} "
              f"median shift {h1['median_shift_held_minus_reference']:+.3f} "
              f"q90 shift {h1['q90_shift_held_minus_reference']:+.3f}",
              flush=True)

    # ---- Step 2: oracle + adaptive grid.
    per_fold = {}
    adaptive_primary = {n: {} for n in WINDOW_LENGTHS}
    oracle_primary = {}
    mean_boot_counts = {n: {} for n in WINDOW_LENGTHS}
    for fold, d in folds.items():
        y = d["y_held"][:, 0]
        p = d["held_scores"][:, 0]
        onset, days = d["held_onset"], d["held_days"]
        oracle, adaptive = {}, {}
        for alpha in ALPHAS:
            thr = float(np.quantile(p, 1 - alpha))
            oracle[f"alpha_{alpha:g}"] = {
                "threshold": thr,
                **metric_row(y, p >= thr, onset)}
        oracle_primary[fold] = oracle[f"alpha_{PRIMARY_ALPHA:g}"]["f1_h1"]
        for n in WINDOW_LENGTHS:
            for variant in ("quantile", "conformal"):
                for alpha in ALPHAS:
                    alarms = adaptive_alarms(p, days, n, alpha,
                                             variant=variant)
                    row = metric_row(y, alarms, onset)
                    if alpha == PRIMARY_ALPHA:
                        row["day_cluster_bootstrap"] = \
                            day_cluster_bootstrap(
                                per_day_counts(y, alarms, days))
                    adaptive.setdefault(f"n{n}", {}).setdefault(
                        variant, {})[f"alpha_{alpha:g}"] = row
                    if variant == "quantile" and alpha == PRIMARY_ALPHA:
                        adaptive_primary[n][fold] = row["f1_h1"]
                        mean_boot_counts[n][fold] = per_day_counts(
                            y, alarms, days)
        per_fold[fold] = {
            "n_held": int(len(y)), "positives_h1": int(y.sum()),
            "prevalence_h1": float(y.mean()),
            "held_days": FAMILIES[fold],
            "roc_h1": float(roc_auc_score(y, p)),
            "onset_auc": onset_auc(p, onset),
            "onsets_total": int(onset.sum()),
            "matched_alarm_oracle": oracle,
            "adaptive": adaptive,
        }
        print(f"[adaptive] {fold}: oracle F1@5% "
              f"{oracle_primary[fold]:.3f}; " + "; ".join(
                  f"N={n} F1 {adaptive_primary[n][fold]:.3f} "
                  f"alarm {adaptive[f'n{n}']['quantile']['alpha_0.05']['realised_alarm_rate']:.3f}"
                  for n in WINDOW_LENGTHS), flush=True)

    # Mean-over-folds day CI at primary alpha, per N.
    mean_ci = {}
    for n in WINDOW_LENGTHS:
        rng = np.random.default_rng(BOOT_SEED)
        fold_days = {f: sorted(mean_boot_counts[n][f])
                     for f in FAMILIES}
        fold_counts = {f: np.array(
            [mean_boot_counts[n][f][d] for d in fold_days[f]],
            dtype=float) for f in FAMILIES}
        draws = []
        for _ in range(N_BOOT):
            f1s = []
            for f in FAMILIES:
                c = fold_counts[f]
                if len(c) == 1:
                    s = c.sum(0)
                else:
                    s = c[rng.integers(0, len(c), len(c))].sum(0)
                f1s.append(f1_from_counts(*[int(x) for x in s]))
            draws.append(np.mean(f1s))
        mean_ci[f"n{n}"] = {
            "mean_f1_h1_alpha_0.05": float(np.mean(
                [adaptive_primary[n][f] for f in FAMILIES])),
            "day_bootstrap_95ci_mean_f1": [
                float(np.quantile(draws, 0.025)),
                float(np.quantile(draws, 0.975))],
            "note": "days resampled independently per fold; "
                    "brute_force single day contributes its "
                    "point value (degenerate)",
        }

    v = verdict(adaptive_primary, oracle_primary)
    report = {
        "adr": "0072 predeclared / 0073 results",
        "protocol": "W5 per-day causal adaptive quantile "
                    "threshold, trailing unlabeled window "
                    "N in {120,240,480}, 60-window warm-up "
                    "abstention counted no-alarm, alpha "
                    "1/5/10% (5% primary), conformal variant "
                    "with within-day exchangeability stated "
                    "and expected violated; LOFO only, test "
                    "sealed, labels score alarms only; bar "
                    "matched-alarm oracle; day-clustered CI "
                    "governing",
        "step1_shift_diagnostic_oof_vs_held": diagnostic,
        "per_fold": per_fold,
        "mean_over_folds_primary_alpha": mean_ci,
        "oracle_mean_f1_alpha_0.05": float(np.mean(
            list(oracle_primary.values()))),
        "decision": v,
        "runtime_seconds": time.time() - t0,
    }
    out = ROOT / "reports/calibration_adaptive.json"
    out.write_text(json.dumps(report, indent=1))
    print(json.dumps({"decision": v, "mean_ci": mean_ci}, indent=1))
    print("wrote", out)


if __name__ == "__main__":
    main()
