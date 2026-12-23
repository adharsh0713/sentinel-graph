"""W4 cross-dataset generalisation (ADR-0070 predeclared; ADR-0071 results).

Leave-one-dataset-out both directions between CSE-CIC-IDS2018
(train+val days only, test sealed) and CIC-DDoS2019 (states reused
from data/external_ddos/, ADR-0069 parity PASS): zero-shot,
cross-fit alarm-rate thresholds (1/5/10%, ADR-0060 method),
few-day fine-tune curve k in {0,1,2,5} (CSE->EXT capped at k=1:
external has 2 days, k>=2 leaves no held eval day), operating
table + prevalence/score-KS shift, intensity sensitivity surface
for the prevalence-saturation identification bound.

Recipe identical to W3 (scripts/ddos_external.py): SentinelNet
49-dim, 3 seeds, 20 epochs, final weights; fine-tune lr 3e-4,
5 epochs, source normalisation kept. Decision surface:
day-clustered bootstrap CI. Score/weight cache in /tmp only
(resumable, not repo state).
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.stats import ks_2samp
from sklearn.metrics import f1_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.ddos_external import (  # noqa: E402
    AGG_FEATURES, SEEDS, TRAIN_DAYS, cse_arrays, day_metrics,
    load_external, make_model, predict, train_model, windows)

CSE_TRAIN = list(TRAIN_DAYS)
CSE_VAL = ["Thursday-22-02-2018", "Friday-23-02-2018"]
CSE_ALL = CSE_TRAIN + CSE_VAL  # test days sealed, never loaded
EXT_DAYS = ["2018-11-03", "2018-12-01"]
ALPHAS = (0.01, 0.05, 0.10)
INTENSITY_CUTS = (0.0, 0.1, 0.25, 0.5)  # >0 primary, then >=cut
CACHE = Path("/tmp/sentinel_w4_cache")
REPORT = ROOT / "reports/cross_dataset_w4.json"


# ------------------------------------------------------------ cache ----
def _cache_paths(name: str):
    return CACHE / f"{name}.npz", [CACHE / f"{name}_seed{s}.pt"
                                   for s in SEEDS]


def train_ensemble(name, train_w, eval_w_by_day, epochs=20, lr=1e-3,
                   init_from=None):
    """3-seed ensemble, resumable via /tmp cache.

    Returns per_day {day: {y,p,inten}} for eval_w_by_day. Weights +
    norm stats cached so missing eval days can be predicted and
    fine-tune arms can initialise without retraining the base.
    """
    CACHE.mkdir(parents=True, exist_ok=True)
    only = os.environ.get("W4_ONLY")
    if only and name not in only.split(",") and not (CACHE / f"{name}.npz").exists():
        return {d: {"y": eval_w_by_day[d]["y"][:, 0],
                    "p": np.zeros(len(eval_w_by_day[d]["y"])),
                    "inten": eval_w_by_day[d]["r"][:, 0]}
                for d in eval_w_by_day}
    npz_path, pt_paths = _cache_paths(name)
    cached = {}
    if npz_path.exists():
        z = np.load(npz_path)
        cached = {k[2:]: z[k] for k in z.files if k.startswith("p_")}
        mean, std = z["mean"], z["std"]
    else:
        mean = std = None
    missing = [d for d in eval_w_by_day if d not in cached]
    if missing and not all(p.exists() for p in pt_paths):
        probs = {d: [] for d in eval_w_by_day}
        for i, seed in enumerate(SEEDS):
            model = None
            if init_from is not None:
                _, base_pts = _cache_paths(init_from)
                base_z = np.load(_cache_paths(init_from)[0])
                mean, std = base_z["mean"], base_z["std"]
                model = make_model("sentinelnet",
                                   train_w["seq"].shape[2])
                model.load_state_dict(torch.load(base_pts[i]))
            model, mean, std = train_model(
                "sentinelnet", train_w, seed, epochs=epochs, lr=lr,
                model=model, mean=mean, std=std)
            torch.save(model.state_dict(), pt_paths[i])
            for d, w in eval_w_by_day.items():
                probs[d].append(predict(model, w, mean, std)[:, 0])
            print(f"  {name} seed {seed} done", flush=True)
        cached = {d: np.mean(probs[d], axis=0) for d in eval_w_by_day}
        np.savez(npz_path, mean=mean, std=std,
                 **{f"p_{d}": cached[d] for d in cached})
    elif missing:  # weights cached, predict only missing days
        probs = {d: [] for d in missing}
        for i in range(len(SEEDS)):
            model = make_model("sentinelnet",
                               eval_w_by_day[missing[0]]["seq"].shape[2])
            model.load_state_dict(torch.load(pt_paths[i]))
            model.eval()
            for d in missing:
                probs[d].append(
                    predict(model, eval_w_by_day[d], mean, std)[:, 0])
        cached.update({d: np.mean(probs[d], axis=0) for d in missing})
        np.savez(npz_path, mean=mean, std=std,
                 **{f"p_{d}": cached[d] for d in cached})
    else:
        print(f"  {name} cached", flush=True)
    return {d: {"y": eval_w_by_day[d]["y"][:, 0], "p": cached[d],
                "inten": eval_w_by_day[d]["r"][:, 0]}
            for d in eval_w_by_day}


def concat_windows(w_by_day, days):
    return {"seq": np.concatenate([w_by_day[d]["seq"] for d in days]),
            "y": np.concatenate([w_by_day[d]["y"] for d in days]),
            "r": np.concatenate([w_by_day[d]["r"] for d in days])}


# ---------------------------------------------------------- metrics ----
def _compositions(n, k):
    """All count vectors of n draws over k days (bootstrap support)."""
    if k == 1:
        yield (n,)
        return
    for c in range(n + 1):
        for rest in _compositions(n - c, k - 1):
            yield (c,) + rest


def boot_ci(per_day, metric_fn, draws=10_000, seed=0):
    """Day-clustered bootstrap CI for a pooled metric_fn(y, p).

    Exact enumeration of day-count compositions with multinomial
    weights: the same bootstrap distribution ADR-0070 predeclared
    (10,000 draws), without Monte Carlo error (<=1716 compositions
    for <=7 days). draws/seed kept for signature compatibility.
    """
    from math import factorial
    days = list(per_day)
    n = len(days)
    vals, weights = [], []
    for counts in _compositions(n, n):
        y = np.concatenate([np.tile(per_day[d]["y"], c)
                            for d, c in zip(days, counts) if c])
        p = np.concatenate([np.tile(per_day[d]["p"], c)
                            for d, c in zip(days, counts) if c])
        v = metric_fn(y, p)
        if v is None or not np.isfinite(v):
            continue
        w = factorial(n)
        for c in counts:
            w /= factorial(c)
        vals.append(v)
        weights.append(w / n ** n)
    if not vals:
        return {"mean": None, "ci95": [None, None], "draws_finite": 0}
    vals = np.array(vals)
    weights = np.array(weights)
    weights /= weights.sum()
    order = np.argsort(vals)
    cdf = np.cumsum(weights[order])

    def wquantile(q):
        return float(vals[order][np.searchsorted(cdf, q)])

    return {"mean": float((vals * weights).sum()),
            "ci95": [wquantile(0.025), wquantile(0.975)],
            "draws_finite": int(len(vals)),
            "method": "exact day-bootstrap composition enumeration"}


def _roc(y, p):
    return float(roc_auc_score(y, p)) if 0 < y.sum() < len(y) else None


def _f1_at(thr):
    return lambda y, p: float(f1_score(y, p >= thr, zero_division=0))


def crossfit_thresholds(oof_per_day, alphas=ALPHAS):
    """Alarm-rate thresholds from pooled OOF h1 scores (ADR-0060)."""
    p = np.concatenate([oof_per_day[d]["p"] for d in oof_per_day])
    return {str(a): float(np.quantile(p, 1 - a)) for a in alphas}


def apply_thresholds(target_per_day, thresholds):
    """Source thresholds on target scores + matched-alarm oracle."""
    days = list(target_per_day)
    y = np.concatenate([target_per_day[d]["y"] for d in days])
    p = np.concatenate([target_per_day[d]["p"] for d in days])
    out = {}
    for a_str, thr in thresholds.items():
        alpha = float(a_str)
        oracle_thr = float(np.quantile(p, 1 - alpha))
        neg = y == 0
        out[a_str] = {
            "threshold": thr,
            "realised_alarm_rate": float((p >= thr).mean()),
            "f1": float(f1_score(y, p >= thr, zero_division=0)),
            "f1_day_bootstrap": boot_ci(target_per_day, _f1_at(thr)),
            "fpr": float((p[neg] >= thr).mean()) if neg.any() else None,
            "per_day": {d: {
                "f1": float(f1_score(target_per_day[d]["y"],
                                     target_per_day[d]["p"] >= thr,
                                     zero_division=0)),
                "alarm_rate": float(
                    (target_per_day[d]["p"] >= thr).mean())}
                for d in days},
            "matched_alarm_oracle_non_deployable": {
                "threshold": oracle_thr,
                "f1": float(f1_score(y, p >= oracle_thr,
                                     zero_division=0)),
                "realised_alarm_rate": float((p >= oracle_thr).mean())},
        }
    return out


def intensity_surface(per_day, cuts=INTENSITY_CUTS):
    """ROC/F1@0.5 vs relabelled intensity cuts; null if single-class."""
    days = list(per_day)
    out = {}
    for cut in cuts:
        def relabel(d, cut=cut):
            inten = per_day[d]["inten"]
            y = (inten > 0) if cut == 0.0 else (inten >= cut)
            return {"y": y.astype(float), "p": per_day[d]["p"],
                    "inten": inten}
        rel = {d: relabel(d) for d in days}
        y = np.concatenate([rel[d]["y"] for d in days])
        p = np.concatenate([rel[d]["p"] for d in days])
        out[str(cut)] = {
            "label": "intensity>0" if cut == 0.0 else f"intensity>={cut}",
            "positives": int(y.sum()), "n": int(len(y)),
            "prevalence": float(y.mean()),
            "roc": _roc(y, p),
            "roc_day_bootstrap": boot_ci(rel, _roc),
            "f1_0.5": float(f1_score(y, p >= 0.5, zero_division=0)),
            "alarm_rate_0.5": float((p >= 0.5).mean()),
            "per_day_roc": {d: _roc(rel[d]["y"], rel[d]["p"])
                            for d in days},
            "per_day_positives": {d: int(rel[d]["y"].sum())
                                  for d in days},
        }
    return out


def score_shift(oof_per_day, target_per_day):
    """KS + quantile shift, source OOF vs target zero-shot scores."""
    src = np.concatenate([oof_per_day[d]["p"] for d in oof_per_day])
    tgt = np.concatenate([target_per_day[d]["p"]
                          for d in target_per_day])
    def row(a, b):
        return {"ks": float(ks_2samp(a, b).statistic),
                "median_shift_target_minus_source":
                    float(np.median(b) - np.median(a)),
                "q90_shift": float(np.quantile(b, 0.9)
                                   - np.quantile(a, 0.9)),
                "q95_shift": float(np.quantile(b, 0.95)
                                   - np.quantile(a, 0.95))}
    return {"pooled": row(src, tgt),
            "per_target_day": {d: row(src, target_per_day[d]["p"])
                               for d in target_per_day},
            "source_oof_quantiles": {
                str(q): float(np.quantile(src, q))
                for q in (0.5, 0.9, 0.95, 0.99)},
            "target_quantiles": {
                str(q): float(np.quantile(tgt, q))
                for q in (0.5, 0.9, 0.95, 0.99)}}


def feature_ks(src_arrays, src_days, tgt_arrays, tgt_days):
    """Aggregate-24 feature KS, pooled states source vs target."""
    src = np.concatenate([src_arrays[d]["X"][:, :24] for d in src_days])
    tgt = np.concatenate([tgt_arrays[d]["X"][:, :24] for d in tgt_days])
    ks = {}
    for j, name in enumerate(AGG_FEATURES):
        a = src[np.isfinite(src[:, j]), j]
        b = tgt[np.isfinite(tgt[:, j]), j]
        ks[name] = float(ks_2samp(a, b).statistic)
    vals = np.array(list(ks.values()))
    return {"per_feature": ks, "median_ks": float(np.median(vals)),
            "max_ks": float(vals.max()),
            "argmax_feature": max(ks, key=ks.get)}


def prevalence_table(arrays, days):
    out = {}
    for d in days:
        inten = arrays[d]["intensity"]
        out[d] = {"states": int(len(inten)),
                  "prevalence_intensity_gt_0": float((inten > 0).mean()),
                  "benign_states": int((inten == 0).sum()),
                  "prevalence_intensity_ge_0.5":
                      float((inten >= 0.5).mean()),
                  "max_intensity": float(inten.max())}
    return out


# --------------------------------------------------------- decision ----
def decide_zero_shot(roc_ci, f1_crossfit5_ci, realised_alarm5):
    ranking = roc_ci[0] is not None and roc_ci[0] > 0.5
    operating = (f1_crossfit5_ci[0] is not None
                 and f1_crossfit5_ci[0] > 0
                 and 0.005 <= realised_alarm5 <= 0.25)
    if ranking and operating:
        return "zero-shot supported"
    if ranking:
        return "ranking transfers, operating point does not"
    return "zero-shot not supported (bound)"


def decide_few_day(curve_rows):
    """curve_rows: k -> {roc_ci, f1_ci, delta_f1_ci} or infeasible."""
    for k in sorted(curve_rows):
        if k == 0:
            continue
        row = curve_rows[k]
        if row.get("infeasible"):
            continue
        if (row["roc_ci"][0] is not None and row["roc_ci"][0] > 0.5
                and row["f1_ci"][0] is not None and row["f1_ci"][0] > 0
                and row["delta_f1_ci"][0] is not None
                and row["delta_f1_ci"][0] > 0):
            return k
    return None


def evaluate_arm_fast(per_day):
    """W3 evaluate_arm structure, exact-enumeration day bootstrap.

    Same day-clustered bootstrap distribution as W3's 10,000-draw
    Monte Carlo (ADR-0070), computed exactly over day-count
    compositions; Monte Carlo assembly was SIGTERM-killed in the
    first W4 run, this is the diagnose-fix-rerun replacement.
    """
    from scipy.stats import spearmanr
    days = list(per_day)
    y = np.concatenate([per_day[d]["y"] for d in days])
    p = np.concatenate([per_day[d]["p"] for d in days])
    hi = {d: {"y": (per_day[d]["inten"] >= 0.5).astype(float),
              "p": per_day[d]["p"], "inten": per_day[d]["inten"]}
          for d in days}
    sens = {"per_day": {}, "day_bootstrap": {
        "roc": boot_ci(hi, _roc), "f1": boot_ci(hi, _f1_at(0.5))}}
    for d in days:
        sens["per_day"][d] = {
            **day_metrics(hi[d]["y"], hi[d]["p"]),
            "spearman_score_intensity": float(
                spearmanr(per_day[d]["p"],
                          per_day[d]["inten"]).statistic)}
    return {"per_day": {d: day_metrics(per_day[d]["y"], per_day[d]["p"])
                        for d in days},
            "pooled": day_metrics(y, p),
            "day_bootstrap": {"roc": boot_ci(per_day, _roc),
                              "f1": boot_ci(per_day, _f1_at(0.5))},
            "sensitivity_intensity_ge_0.5": sens}


def paired_delta_fast(a, b):
    """Paired day-bootstrap delta b-a, exact enumeration."""
    days = list(a)
    out = {}
    for name, fn in (("roc", _roc), ("f1", _f1_at(0.5))):
        from math import factorial
        vals, weights = [], []
        n = len(days)
        for counts in _compositions(n, n):
            y = np.concatenate([np.tile(a[d]["y"], c)
                                for d, c in zip(days, counts) if c])
            pa = np.concatenate([np.tile(a[d]["p"], c)
                                 for d, c in zip(days, counts) if c])
            pb = np.concatenate([np.tile(b[d]["p"], c)
                                 for d, c in zip(days, counts) if c])
            va, vb = fn(y, pa), fn(y, pb)
            if va is None or vb is None:
                continue
            w = factorial(n)
            for c in counts:
                w /= factorial(c)
            vals.append(vb - va)
            weights.append(w / n ** n)
        vals = np.array(vals)
        weights = np.array(weights)
        weights /= weights.sum()
        order = np.argsort(vals)
        cdf = np.cumsum(weights[order])
        out[name] = {
            "mean": float((vals * weights).sum()),
            "ci95": [float(vals[order][np.searchsorted(cdf, 0.025)]),
                     float(vals[order][np.searchsorted(cdf, 0.975)])],
            "method": "exact day-bootstrap composition enumeration"}
    return out


def curve_row(per_day, base_per_day=None):
    ev = evaluate_arm_fast(per_day)
    row = {"eval_days": list(per_day),
           "per_day": ev["per_day"], "pooled": ev["pooled"],
           "day_bootstrap": ev["day_bootstrap"],
           "intensity_surface": intensity_surface(per_day)}
    if base_per_day is not None:
        row["paired_delta_vs_k0"] = paired_delta_fast(
            base_per_day, per_day)
    return row


# -------------------------------------------------------------- main ----
def main(stage="all"):
    t0 = time.time()
    cse = cse_arrays(CSE_ALL)
    ext = load_external()
    cse_w = {d: windows(cse, [d]) for d in CSE_ALL}
    ext_w = {d: windows(ext, [d]) for d in EXT_DAYS}
    report = {"adr": "0070 predeclared; 0071 results",
              "generated": time.strftime("%Y-%m-%d %H:%M:%S"),
              "cse_days": {"train": CSE_TRAIN, "val": CSE_VAL,
                           "test": "sealed, not loaded"},
              "ext_days": EXT_DAYS,
              "prevalence": {"cse": prevalence_table(cse, CSE_ALL),
                             "ext": prevalence_table(ext, EXT_DAYS)}}

    # ---- source OOF (cross-fit) both datasets
    print("CSE OOF folds", flush=True)
    cse_oof = {}
    for held in CSE_TRAIN:
        tr = [d for d in CSE_TRAIN if d != held]
        cse_oof.update(train_ensemble(
            f"cse_oof_{held}", concat_windows(cse_w, tr),
            {held: cse_w[held]}))
    if stage == "cse_oof":
        return
    print("EXT OOF folds", flush=True)
    ext_oof = {}
    for i, held in enumerate(EXT_DAYS):
        tr = EXT_DAYS[1 - i]
        ext_oof.update(train_ensemble(
            f"ext_oof_{held}", ext_w[tr], {held: ext_w[held]}))

    # ---- zero-shot bases
    print("A k0 CSE->EXT", flush=True)
    a_k0 = train_ensemble("a_k0", concat_windows(cse_w, CSE_TRAIN),
                          ext_w)
    print("B k0 EXT->CSE", flush=True)
    b_k0_all = train_ensemble("b_k0", concat_windows(ext_w, EXT_DAYS),
                              cse_w)
    b_k0_val = {d: b_k0_all[d] for d in CSE_VAL}

    if stage == "bases":
        return
    # ---- fine-tune curves
    print("A k1 fine-tune", flush=True)
    a_k1 = {}
    for i, ft_day in enumerate(EXT_DAYS):
        ev_day = EXT_DAYS[1 - i]
        a_k1.update(train_ensemble(
            f"a_k1_ft{ft_day}", ext_w[ft_day], {ev_day: ext_w[ev_day]},
            epochs=5, lr=3e-4, init_from="a_k0"))
    print("B k1/k2/k5 fine-tune", flush=True)
    b_curve = {}
    for k in (1, 2, 5):
        b_curve[k] = train_ensemble(
            f"b_k{k}", concat_windows(cse_w, CSE_TRAIN[:k]),
            {d: cse_w[d] for d in CSE_VAL},
            epochs=5, lr=3e-4, init_from="b_k0")
    print("B local reference", flush=True)
    b_local = train_ensemble("b_local", concat_windows(cse_w, CSE_TRAIN),
                             {d: cse_w[d] for d in CSE_VAL})

    if stage == "ft" or os.environ.get("W4_ONLY"):
        return
    # ---- assemble
    def direction(oof, zero_shot, src_arrays, src_days,
                  tgt_arrays, tgt_days):
        thr = crossfit_thresholds(oof)
        return {
            "source_oof_in_domain": evaluate_arm_fast(oof),
            "zero_shot": evaluate_arm_fast(zero_shot),
            "crossfit_thresholds": thr,
            "crossfit_operating": apply_thresholds(zero_shot, thr),
            "intensity_surface_zero_shot": intensity_surface(zero_shot),
            "score_shift_oof_vs_zero_shot": score_shift(oof, zero_shot),
            "feature_ks_agg24": feature_ks(src_arrays, src_days,
                                           tgt_arrays, tgt_days),
        }

    dir_a = direction(cse_oof, a_k0, cse, CSE_TRAIN, ext, EXT_DAYS)
    dir_b = direction(ext_oof, b_k0_all, ext, EXT_DAYS, cse, CSE_ALL)

    a_rows = {0: curve_row(a_k0), 1: curve_row(a_k1, a_k0),
              2: {"infeasible": "external has 2 days; k=2 leaves no "
                                 "held-out external eval day"},
              5: {"infeasible": "only 2 external days exist"}}
    b_rows = {0: curve_row(b_k0_val)}
    for k in (1, 2, 5):
        b_rows[k] = curve_row(b_curve[k], b_k0_val)
    dir_a["fine_tune_curve"] = {str(k): v for k, v in a_rows.items()}
    dir_b["fine_tune_curve"] = {str(k): v for k, v in b_rows.items()}
    dir_b["local_reference_train5_eval_val"] = curve_row(b_local)
    dir_a["local_reference_oof_note"] = (
        "external OOF (train 1 day, eval other) is direction B "
        "source_oof_in_domain; W3 C2 analogue")

    def verdict(d, rows):
        zs = decide_zero_shot(
            d["zero_shot"]["day_bootstrap"]["roc"]["ci95"],
            d["crossfit_operating"]["0.05"]["f1_day_bootstrap"]["ci95"],
            d["crossfit_operating"]["0.05"]["realised_alarm_rate"])
        few = decide_few_day({
            k: ({"infeasible": True} if v.get("infeasible") else {
                "roc_ci": v["day_bootstrap"]["roc"]["ci95"],
                "f1_ci": v["day_bootstrap"]["f1"]["ci95"],
                "delta_f1_ci": v["paired_delta_vs_k0"]["f1"]["ci95"]})
            for k, v in rows.items() if k != 0})
        return {"zero_shot": zs, "few_day_smallest_k": few}

    dir_a["verdict"] = verdict(dir_a, a_rows)
    dir_b["verdict"] = verdict(dir_b, b_rows)
    report["direction_a_cse_to_ext"] = dir_a
    report["direction_b_ext_to_cse"] = dir_b
    report["runtime_seconds"] = round(time.time() - t0, 1)
    REPORT.write_text(json.dumps(report, indent=2))
    print(json.dumps({"A": dir_a["verdict"], "B": dir_b["verdict"],
                      "runtime_s": report["runtime_seconds"]}, indent=2))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "all")
