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




# ------------------------------------------------------------- phase 2 ----
def _cal_block(y, p):
    from sklearn.metrics import brier_score_loss, log_loss
    from scripts.programme_gru_host_own import ece as _ece
    return {"ece": _ece(y, p), "brier": float(brier_score_loss(y, p)),
            "log_loss": float(log_loss(y, np.clip(p, 1e-7, 1 - 1e-7))),
            "prevalence": float(y.mean()), "mean_predicted": float(p.mean()),
            "n": int(len(y))}


def _fit_recalibrator(kind, y, p):
    from scipy.optimize import minimize_scalar
    from sklearn.isotonic import IsotonicRegression
    from sklearn.linear_model import LogisticRegression
    eps = 1e-7
    logit = np.log(np.clip(p, eps, 1 - eps) / (1 - np.clip(p, eps, 1 - eps)))
    if kind == "temperature":
        def nll(log_t):
            q = 1 / (1 + np.exp(-logit / np.exp(log_t)))
            return float(-np.mean(y * np.log(np.clip(q, eps, 1)) +
                                  (1 - y) * np.log(np.clip(1 - q, eps, 1))))
        fit = minimize_scalar(nll, bounds=(-2, 2), method="bounded")
        t = float(np.exp(fit.x))
        return (lambda q, t=t: 1 / (1 + np.exp(
            -np.log(np.clip(q, eps, 1 - eps) / (1 - np.clip(q, eps, 1 - eps))) / t))), {"temperature": t}
    if kind == "platt":
        lr = LogisticRegression(C=1.0, solver="lbfgs").fit(logit.reshape(-1, 1), y)
        return (lambda q: lr.predict_proba(
            np.log(np.clip(q, eps, 1 - eps) / (1 - np.clip(q, eps, 1 - eps))).reshape(-1, 1))[:, 1]), \
            {"coef": float(lr.coef_[0][0]), "intercept": float(lr.intercept_[0])}
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0).fit(p, y)
    return (lambda q: iso.predict(q)), {"n_thresholds": int(len(iso.X_thresholds_))}


def phase2():
    from scripts.benchmark_challengers import choose_threshold, metrics
    from scripts.benchmark_multiseed import alert_episodes
    from scripts.programme_gru_host_own import DAYS, HORIZON_SECONDS
    data = load_data(10, 30, augmented=True)
    train, val, test = data
    report = {"protocol": "ADR-0028 predeclared. Cached ADR-0027 ensemble scores."}
    for arm in ("gru_host_full", "sentinelnet_full"):
        z = np.load(CACHE / f"remaining_{arm}.npz")
        ptr, pv, pt = z["ptr"].mean(0), z["pv"].mean(0), z["pt"].mean(0)
        entry = {"per_regime_raw": {}, "recalibrators": {}}
        regimes = {}
        for split_name, split, p in (("val", val, pv), ("test", test, pt)):
            for day in sorted(set(split["days"])):
                m = split["days"] == day
                regimes[f"{split_name}:{day}"] = (split["y"][m], p[m])
        quiet = np.isin(test["days"], DAYS["test"][:2])
        regimes["test:quiet"] = (test["y"][quiet], pt[quiet])
        regimes["test:loud"] = (test["y"][~quiet], pt[~quiet])
        for name, (y, p) in regimes.items():
            entry["per_regime_raw"][name] = {
                f"{s}s": _cal_block(y[:, i], p[:, i])
                for i, s in enumerate(HORIZON_SECONDS)}
            entry["per_regime_raw"][name]["mean_ece"] = float(np.mean(
                [entry["per_regime_raw"][name][f"{s}s"]["ece"] for s in HORIZON_SECONDS]))
        # raw reference operating point
        def operating(pv_, pt_):
            f1s, fprs, eps_ = [], [], 0
            for i in range(4):
                thr, _ = choose_threshold(val["y"][:, i], pv_[:, i])
                m = metrics(test["y"][:, i], pt_[:, i], thr)
                f1s.append(m["f1"]); fprs.append(m["fpr"])
                if i == 0:
                    for day in DAYS["test"]:
                        mask = test["days"] == day
                        ep, _ = alert_episodes(pt_[mask, 0] >= thr, test["y"][mask, 0])
                        eps_ += ep
            return {"mean_f1": float(np.mean(f1s)), "mean_fpr": float(np.mean(fprs)),
                    "episodes_h1": int(eps_)}
        entry["raw"] = {**operating(pv, pt),
                        "mean_test_ece": float(np.mean([_cal_block(test["y"][:, i], pt[:, i])["ece"] for i in range(4)])),
                        "mean_test_brier": float(np.mean([_cal_block(test["y"][:, i], pt[:, i])["brier"] for i in range(4)]))}
        for fit_name, (fy, fp) in {
                "val_only": (val["y"], pv),
                "train_val_pooled": (np.concatenate([train["y"], val["y"]]),
                                     np.concatenate([ptr, pv]))}.items():
            for kind in ("temperature", "platt", "isotonic"):
                pv2, pt2, params = np.zeros_like(pv), np.zeros_like(pt), {}
                for i in range(4):
                    fn, par = _fit_recalibrator(kind, fy[:, i], fp[:, i])
                    pv2[:, i], pt2[:, i] = fn(pv[:, i]), fn(pt[:, i])
                    params[f"{HORIZON_SECONDS[i]}s"] = par
                entry["recalibrators"][f"{kind}:{fit_name}"] = {
                    **operating(pv2, pt2), "params": params,
                    "mean_test_ece": float(np.mean([_cal_block(test["y"][:, i], pt2[:, i])["ece"] for i in range(4)])),
                    "mean_test_brier": float(np.mean([_cal_block(test["y"][:, i], pt2[:, i])["brier"] for i in range(4)])),
                    "per_regime_ece": {
                        "quiet": float(np.mean([_cal_block(test["y"][quiet, i], pt2[quiet, i])["ece"] for i in range(4)])),
                        "loud": float(np.mean([_cal_block(test["y"][~quiet, i], pt2[~quiet, i])["ece"] for i in range(4)]))}}
        report[arm] = entry
        print(arm, "raw ECE", round(entry["raw"]["mean_test_ece"], 4),
              "F1", round(entry["raw"]["mean_f1"], 4), flush=True)
        for k, v in entry["recalibrators"].items():
            print(" ", k, "ECE", round(v["mean_test_ece"], 4),
                  "Brier", round(v["mean_test_brier"], 4),
                  "F1", round(v["mean_f1"], 4), "ep", v["episodes_h1"], flush=True)
    # adoption check per ADR-0028
    verdict = {}
    for key in report["gru_host_full"]["recalibrators"]:
        ok = True
        for arm in ("gru_host_full", "sentinelnet_full"):
            raw, rec = report[arm]["raw"], report[arm]["recalibrators"][key]
            ok &= (raw["mean_test_ece"] - rec["mean_test_ece"] >= 0.03
                   and rec["mean_test_brier"] <= raw["mean_test_brier"]
                   and raw["mean_f1"] - rec["mean_f1"] <= 0.01)
        verdict[key] = bool(ok)
    report["adoption_criteria_met"] = verdict
    write_report("calibration_regime.json", report)
    print(json.dumps(verdict, indent=2))


if __name__ == "__main__":
    {"1": phase1, "2": phase2}[sys.argv[1] if len(sys.argv) > 1 else "1"]()
