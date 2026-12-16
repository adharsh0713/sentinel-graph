"""Threshold-rule investigation (ADR-0020): model failure vs threshold failure?

Two phases, deliberately separated so selection criteria are fixed before any
per-rule test outcome is computed:

  --phase val   Train/validation only. Writes reports/threshold_rules_val.json
                with the predeclared defensibility criteria, score
                distributions, thresholds per rule, validation metrics,
                bootstrap + leave-one-val-day-out stability.
  --phase test  Reads the val report, evaluates each frozen rule on test
                exactly once, plus an offline unsupervised-adaptation
                prototype (past scores only, no test labels in the loop).
                Writes reports/threshold_rules.json.

Models: shipped LSTM-10, GRU-10 challenger, LSTM-30 (best LSTM length in
reports/challenger_benchmark.json; retrained identically, seed 42, cached to
models/lstm30_challenger/model.pt if absent). No promotion, no test tuning.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.pipeline.data_pipeline import build_temporal_sequences, load_config  # noqa: E402

HORIZONS = (1, 2, 4, 10)
DAYS = {
    "train": ["Wednesday-14-02-2018", "Thursday-15-02-2018", "Friday-16-02-2018",
              "Tuesday-20-02-2018", "Wednesday-21-02-2018"],
    "val": ["Thursday-22-02-2018", "Friday-23-02-2018"],
    "test": ["Wednesday-28-02-2018", "Thursday-01-03-2018", "Friday-02-03-2018"],
}
FEATURES = load_config(ROOT / "config/pipeline.yaml")["features"]["names"]
MODELS = {"lstm10": ("lstm", 10, ROOT / "models/multi_horizon/model.pt"),
          "gru10": ("gru", 10, ROOT / "models/gru_challenger/model.pt"),
          "lstm30": ("lstm", 30, ROOT / "models/lstm30_challenger/model.pt")}
SCORE_CACHE = ROOT / "data/threshold_investigation_scores.npz"
def _shipped():
    out = {}
    for name in ("lstm10", "gru10"):
        ck = torch.load(MODELS[name][2], map_location="cpu", weights_only=True)
        out[name] = [float(ck["thresholds"][str(h)]) for h in HORIZONS]
    bench = json.loads((ROOT / "reports/challenger_benchmark.json").read_text())
    r = next(x for x in bench["results"] if x["model"] == "lstm" and x["sequence_length"] == 30)
    out["lstm30"] = [r["horizons"][f"{h*30}s"]["test"]["threshold"] for h in HORIZONS]
    return out
SHIPPED = _shipped()

# Predeclared BEFORE per-rule test evaluation (phase val writes these out).
CRITERIA = {
    "computable_from": "train/validation only (fixed 0.5 is a priori)",
    "val_fpr_pooled_max": 0.10,
    "val_fpr_each_day_max": 0.15,
    "lodo_threshold_range_max": 0.15,
    "bootstrap_90pct_interval_width_max": 0.20,
    "val_recall_min": 0.20,
    "val_alert_rate_range": [0.01, 0.50],
    "selection": ("Among rules passing all criteria for a model, prefer the "
                  "rule closest to the standing alert-budget policy "
                  "(FPR-capped) with highest mean validation F1; test "
                  "outcomes must not change the ranking."),
    "note": ("Criteria judge the RULE, not the model. A rule can pass while "
             "the model still fails per-day; both are reported."),
    "fallback_if_none_pass": ("No threshold rule is defensible for promotion "
                              "on validation evidence; test evaluation is "
                              "diagnostic only and must not retro-select a rule."),
}


class Forecaster(nn.Module):
    def __init__(self, kind: str, input_dim=24, hidden_dim=64):
        super().__init__()
        rnn = nn.LSTM if kind == "lstm" else nn.GRU
        self.encoder = rnn(input_dim, hidden_dim, num_layers=2,
                           batch_first=True, dropout=0.2)
        self.risk_heads = nn.ModuleList([nn.Linear(hidden_dim, 1) for _ in HORIZONS])
        self.intensity_heads = nn.ModuleList(
            [nn.Sequential(nn.Linear(hidden_dim, 1), nn.Sigmoid()) for _ in HORIZONS])

    def forward(self, x):
        out, _ = self.encoder(x)
        z = out[:, -1]
        return (torch.cat([h(z) for h in self.risk_heads], 1),
                torch.cat([h(z) for h in self.intensity_heads], 1))


def load_day(day: str, seq_len: int):
    states = pd.read_parquet(
        ROOT / "data/states_unified" / f"{day}_TrafficForML_CICFlowMeter.parquet")
    a = build_temporal_sequences(states, feature_names=FEATURES,
                                 sequence_length=seq_len,
                                 horizons_steps=list(HORIZONS))
    y = np.column_stack([a[f"y_attack_h{h}"] for h in HORIZONS]).astype(np.int8)
    inten = np.column_stack([a[f"y_intensity_h{h}"] for h in HORIZONS])
    return a["X"], y, inten, a["last_attack"], states


def load_split(split: str, seq_len: int):
    Xs, ys, day_ids, lasts = [], [], [], []
    for day in DAYS[split]:
        X, y, _, last, _ = load_day(day, seq_len)
        Xs.append(X); ys.append(y); lasts.append(last)
        day_ids += [day] * len(X)
    return np.concatenate(Xs), np.concatenate(ys), np.array(day_ids), np.concatenate(lasts)


def train_lstm30() -> None:
    """Identical protocol to scripts/benchmark_challengers.py run_config."""
    kind, seq_len, path = MODELS["lstm30"]
    torch.manual_seed(42); np.random.seed(42)
    data = {}
    for split in ("train", "val"):
        X, y, _, _ = load_split(split, seq_len)
        rs = []
        for day in DAYS[split]:
            _, _, inten, _, _ = load_day(day, seq_len)
            rs.append(inten)
        data[split] = (X, y.astype(np.float32), np.concatenate(rs).astype(np.float32))
    Xtr, ytr, rtr = data["train"]; Xv, yv, rv = data["val"]
    mean = Xtr.reshape(-1, 24).mean(0); std = Xtr.reshape(-1, 24).std(0)
    std[std < 1e-6] = 1.0
    tensor = lambda X: torch.tensor(np.nan_to_num((X - mean) / std), dtype=torch.float32)
    xt, xv = tensor(Xtr), tensor(Xv)
    pos = np.clip((1 - ytr.mean(0)) / np.maximum(ytr.mean(0), 1e-4), 1, 100)
    pw = torch.tensor(pos, dtype=torch.float32)
    model = Forecaster(kind)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    train_dl = DataLoader(TensorDataset(xt, torch.tensor(ytr), torch.tensor(rtr)),
                          batch_size=256, shuffle=True)
    val_dl = DataLoader(TensorDataset(xv, torch.tensor(yv), torch.tensor(rv)), batch_size=256)
    best, best_state = float("inf"), None
    for _ in range(20):
        model.train()
        for x, y, r in train_dl:
            opt.zero_grad()
            logits, inten = model(x)
            loss = (nn.functional.binary_cross_entropy_with_logits(logits, y, pos_weight=pw)
                    + 2 * nn.functional.l1_loss(inten, r))
            loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        model.eval(); losses = []
        with torch.no_grad():
            for x, y, r in val_dl:
                logits, inten = model(x)
                losses.append((nn.functional.binary_cross_entropy_with_logits(
                    logits, y, pos_weight=pw) + 2 * nn.functional.l1_loss(inten, r)).item())
        score = float(np.mean(losses))
        if score < best:
            best, best_state = score, {k: v.clone() for k, v in model.state_dict().items()}
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": best_state, "input_dim": 24, "hidden_dim": 64,
                "sequence_length": seq_len, "horizons": list(HORIZONS),
                "feature_mean": mean.tolist(), "feature_std": std.tolist(),
                "thresholds": {}, "seed": 42, "best_val_loss": best}, path)
    print("trained lstm30, best_val_loss", round(best, 4))


def get_scores() -> dict:
    """{(model, split): (scores[n,4], y[n,4], day_ids, last_attack)} cached."""
    if SCORE_CACHE.exists():
        z = np.load(SCORE_CACHE, allow_pickle=False)
        out = {}
        for model in MODELS:
            for split in DAYS:
                k = f"{model}|{split}"
                out[(model, split)] = (z[k + "|p"], z[k + "|y"],
                                       z[k + "|days"].astype(str), z[k + "|last"])
        return out
    if not MODELS["lstm30"][2].exists():
        train_lstm30()
    out, store = {}, {}
    for name, (kind, seq_len, path) in MODELS.items():
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        mean = np.asarray(ckpt["feature_mean"], np.float32)
        std = np.asarray(ckpt["feature_std"], np.float32)
        model = Forecaster(kind, 24, int(ckpt["hidden_dim"]))
        model.load_state_dict(ckpt["state_dict"]); model.eval()
        for split in DAYS:
            X, y, day_ids, last = load_split(split, seq_len)
            xn = np.nan_to_num((X - mean) / std).astype(np.float32)
            with torch.no_grad():
                p = torch.cat([torch.sigmoid(model(torch.tensor(xn[i:i + 512]))[0])
                               for i in range(0, len(xn), 512)]).numpy()
            out[(name, split)] = (p, y, day_ids, last)
            k = f"{name}|{split}"
            store[k + "|p"], store[k + "|y"] = p, y
            store[k + "|days"], store[k + "|last"] = day_ids, last
    np.savez_compressed(SCORE_CACHE, **store)
    return out


def conf(y, p, thr):
    pred = (p >= thr).astype(np.int8)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {"threshold": float(thr), "f1": float(f1_score(y, pred, zero_division=0)),
            "precision": float(precision_score(y, pred, zero_division=0)),
            "recall": float(recall_score(y, pred, zero_division=0)),
            "fpr": float(fp / max(1, fp + tn)), "alert_rate": float(pred.mean()),
            "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn)}


def ranking(y, p):
    if len(np.unique(y)) < 2:
        return {"roc_auc": None, "pr_auc": None, "prevalence": float(y.mean()), "n": int(len(y))}
    return {"roc_auc": float(roc_auc_score(y, p)),
            "pr_auc": float(average_precision_score(y, p)),
            "prevalence": float(y.mean()), "n": int(len(y))}


def thr_fpr_cap(y, p, cap):
    neg = np.sort(p[y == 0])
    if len(neg) == 0:
        return 1.0
    # smallest threshold with FPR <= cap (max recall under cap, as shipped rule)
    idx = int(np.floor((1 - cap) * len(neg)))
    return float(neg[min(idx, len(neg) - 1)])


def thr_grid(y, p, objective):
    grid = np.linspace(0.01, 0.99, 99)
    vals = []
    for thr in grid:
        pred = p >= thr
        tp = int((pred & (y == 1)).sum()); fp = int((pred & (y == 0)).sum())
        fn = int((~pred & (y == 1)).sum()); tn = int((~pred & (y == 0)).sum())
        if objective == "f1":
            vals.append(2 * tp / max(1, 2 * tp + fp + fn))
        else:  # youden
            vals.append(tp / max(1, tp + fn) - fp / max(1, fp + tn))
    return float(grid[int(np.argmax(vals))])


def rule_threshold(rule, ytr, ptr, yv, pv):
    if rule.startswith("fpr_cap_"):
        return thr_fpr_cap(yv, pv, int(rule.split("_")[-1]) / 100)
    if rule == "max_f1_val":
        return thr_grid(yv, pv, "f1")
    if rule == "youden_val":
        return thr_grid(yv, pv, "youden")
    if rule == "prevalence_matched_val":
        return float(np.quantile(pv, 1 - yv.mean()))
    if rule == "train_val_pooled_fpr5":
        return thr_fpr_cap(np.r_[ytr, yv], np.r_[ptr, pv], 0.05)
    if rule == "train_only_fpr5":
        return thr_fpr_cap(ytr, ptr, 0.05)
    if rule == "fixed_0.5":
        return 0.5
    if rule == "shipped_checkpoint":
        return SHIPPED[rule_threshold.model][rule_threshold.horizon]
    raise ValueError(rule)


RULES = ["shipped_checkpoint", "fpr_cap_1", "fpr_cap_2", "fpr_cap_5", "fpr_cap_10", "max_f1_val",
         "youden_val", "prevalence_matched_val", "train_val_pooled_fpr5",
         "train_only_fpr5", "fixed_0.5"]
SHARED_RULES = ["fpr_cap_5", "max_f1_val", "fixed_0.5"]  # one thr all horizons


def quantiles(p):
    return {f"q{int(q*100)}": float(np.quantile(p, q))
            for q in (0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99)}


def phase_val(scores) -> dict:
    report = {"criteria_predeclared": CRITERIA, "models": {}}
    rng = np.random.default_rng(42)
    for name in MODELS:
        ptr, ytr, dtr, _ = scores[(name, "train")]
        pv, yv, dv, _ = scores[(name, "val")]
        m = {"score_distributions_h1": {}, "ranking": {}, "rules": {}, "shared_rules": {}}
        for split, (p, y, days, _) in (("train", scores[(name, "train")]),
                                       ("val", scores[(name, "val")])):
            m["score_distributions_h1"][split] = {
                "all": quantiles(p[:, 0]),
                "benign": quantiles(p[y[:, 0] == 0, 0]),
                "attack": quantiles(p[y[:, 0] == 1, 0]) if (y[:, 0] == 1).any() else None}
            m["ranking"][split] = {f"{h*30}s": ranking(y[:, i], p[:, i])
                                   for i, h in enumerate(HORIZONS)}
            for day in DAYS[split]:
                sel = days == day
                m["ranking"][day] = {f"{h*30}s": ranking(y[sel, i], p[sel, i])
                                     for i, h in enumerate(HORIZONS)}
        for rule in RULES:
            horizons = {}
            for i, h in enumerate(HORIZONS):
                rule_threshold.model, rule_threshold.horizon = name, i
                thr = rule_threshold(rule, ytr[:, i], ptr[:, i], yv[:, i], pv[:, i])
                entry = {"val": conf(yv[:, i], pv[:, i], thr),
                         "val_per_day": {d: conf(yv[dv == d, i], pv[dv == d, i], thr)
                                         for d in DAYS["val"]}}
                # leave-one-val-day-out: threshold from one day, applied to other
                lodo_thr, lodo_cross = {}, {}
                for d in DAYS["val"]:
                    other = [x for x in DAYS["val"] if x != d][0]
                    rule_threshold.model, rule_threshold.horizon = name, i
                    t_d = rule_threshold(rule, ytr[:, i], ptr[:, i],
                                         yv[dv == d, i], pv[dv == d, i])
                    lodo_thr[d] = t_d
                    lodo_cross[f"{d}->{other}"] = conf(yv[dv == other, i],
                                                       pv[dv == other, i], t_d)
                entry["lodo_thresholds"] = lodo_thr
                entry["lodo_range"] = float(max(lodo_thr.values()) - min(lodo_thr.values()))
                entry["lodo_cross_day"] = lodo_cross
                # bootstrap over val windows (stratified by day)
                boots = []
                idx_by_day = [np.where(dv == d)[0] for d in DAYS["val"]]
                for _ in range(300):
                    idx = np.concatenate([rng.choice(ix, len(ix), replace=True)
                                          for ix in idx_by_day])
                    rule_threshold.model, rule_threshold.horizon = name, i
                    boots.append(rule_threshold(rule, ytr[:, i], ptr[:, i],
                                                yv[idx, i], pv[idx, i]))
                boots = np.array(boots)
                entry["bootstrap_thr"] = {
                    "median": float(np.median(boots)),
                    "p5": float(np.quantile(boots, 0.05)),
                    "p95": float(np.quantile(boots, 0.95)),
                    "width_90pct": float(np.quantile(boots, 0.95) - np.quantile(boots, 0.05))}
                horizons[f"{h*30}s"] = entry
            m["rules"][rule] = {
                "horizons": horizons,
                "mean_val_f1": float(np.mean([e["val"]["f1"] for e in horizons.values()])),
                "max_val_fpr": float(max(e["val"]["fpr"] for e in horizons.values())),
                "max_val_day_fpr": float(max(d["fpr"] for e in horizons.values()
                                             for d in e["val_per_day"].values())),
                "median_lodo_range": float(np.median([e["lodo_range"] for e in horizons.values()])),
                "median_bootstrap_width": float(np.median(
                    [e["bootstrap_thr"]["width_90pct"] for e in horizons.values()])),
                "min_val_recall": float(min(e["val"]["recall"] for e in horizons.values())),
                "alert_rate_range": [float(min(e["val"]["alert_rate"] for e in horizons.values())),
                                     float(max(e["val"]["alert_rate"] for e in horizons.values()))],
            }
            r = m["rules"][rule]
            r["passes_criteria"] = bool(
                r["max_val_fpr"] <= CRITERIA["val_fpr_pooled_max"]
                and r["max_val_day_fpr"] <= CRITERIA["val_fpr_each_day_max"]
                and r["median_lodo_range"] <= CRITERIA["lodo_threshold_range_max"]
                and r["median_bootstrap_width"] <= CRITERIA["bootstrap_90pct_interval_width_max"]
                and r["min_val_recall"] >= CRITERIA["val_recall_min"]
                and r["alert_rate_range"][0] >= CRITERIA["val_alert_rate_range"][0]
                and r["alert_rate_range"][1] <= CRITERIA["val_alert_rate_range"][1])
        for rule in SHARED_RULES:
            # pool horizons: one threshold from all val (window,horizon) pairs
            thr = rule_threshold(rule, ytr.ravel(), ptr.ravel(), yv.ravel(), pv.ravel())
            m["shared_rules"][rule] = {
                "shared_threshold": thr,
                "horizons": {f"{h*30}s": {"val": conf(yv[:, i], pv[:, i], thr)}
                             for i, h in enumerate(HORIZONS)},
                "mean_val_f1": float(np.mean([conf(yv[:, i], pv[:, i], thr)["f1"]
                                              for i in range(4)]))}
        report["models"][name] = m
        print(name, "val ranking h1", m["ranking"]["val"]["30s"],
              "per-day", {d: m["ranking"][d]["30s"] for d in DAYS["val"]})
        for rule in RULES:
            r = m["rules"][rule]
            print(f"  {rule:26s} meanValF1={r['mean_val_f1']:.3f} maxFPR={r['max_val_fpr']:.3f} "
                  f"dayFPR={r['max_val_day_fpr']:.3f} lodo={r['median_lodo_range']:.3f} "
                  f"bootW={r['median_bootstrap_width']:.3f} minRec={r['min_val_recall']:.3f} "
                  f"pass={r['passes_criteria']}")
    # why val ROC ~0.5: attack intensity / volume in val vs train/test states
    report["state_attack_profile"] = {}
    for split, days in DAYS.items():
        if split == "test":
            continue  # phase val must not touch test
        for day in days:
            states = pd.read_parquet(
                ROOT / "data/states_unified" / f"{day}_TrafficForML_CICFlowMeter.parquet")
            atk = states[states.is_attack_mean > 0]
            report["state_attack_profile"][day] = {
                "split": split, "states": int(len(states)),
                "attack_states": int(len(atk)),
                "attack_state_share": float(len(atk) / len(states)),
                "median_attack_intensity_in_attack_states":
                    float(atk.is_attack_mean.median()) if len(atk) else None,
                "median_attack_flows_in_attack_states":
                    float(atk.attack_flow_count.median()) if len(atk) else None,
                "median_total_flows_attack_states":
                    float(atk.flow_count.median()) if len(atk) else None,
                "median_total_flows_benign_states":
                    float(states[states.is_attack_mean == 0].flow_count.median())}
    out = ROOT / "reports/threshold_rules_val.json"
    out.write_text(json.dumps(report, indent=2))
    print("wrote", out)
    return report


def phase_test(scores) -> dict:
    val = json.loads((ROOT / "reports/threshold_rules_val.json").read_text())
    report = {"criteria_predeclared": val["criteria_predeclared"], "models": {}}
    for name in MODELS:
        pv, yv, dv, _ = scores[(name, "val")]
        pt, yt, dt, last = scores[(name, "test")]
        m = {"ranking_test": {f"{h*30}s": ranking(yt[:, i], pt[:, i])
                              for i, h in enumerate(HORIZONS)},
             "ranking_test_per_day": {}, "rules": {}, "shared_rules": {},
             "score_distributions_h1_test": {
                 "all": quantiles(pt[:, 0]), "benign": quantiles(pt[yt[:, 0] == 0, 0]),
                 "attack": quantiles(pt[yt[:, 0] == 1, 0])}}
        for day in DAYS["test"]:
            sel = dt == day
            m["ranking_test_per_day"][day] = {
                f"{h*30}s": ranking(yt[sel, i], pt[sel, i])
                for i, h in enumerate(HORIZONS)}
        for rule in RULES:
            horizons = {}
            for i, h in enumerate(HORIZONS):
                thr = val["models"][name]["rules"][rule]["horizons"][f"{h*30}s"]["val"]["threshold"]
                horizons[f"{h*30}s"] = {
                    "test": conf(yt[:, i], pt[:, i], thr),
                    "test_per_day_f1": {d: conf(yt[dt == d, i], pt[dt == d, i], thr)["f1"]
                                        for d in DAYS["test"]},
                    "test_per_day_fpr": {d: conf(yt[dt == d, i], pt[dt == d, i], thr)["fpr"]
                                         for d in DAYS["test"]}}
            m["rules"][rule] = {
                "passes_criteria_val": val["models"][name]["rules"][rule]["passes_criteria"],
                "mean_val_f1": val["models"][name]["rules"][rule]["mean_val_f1"],
                "horizons": horizons,
                "mean_test_f1": float(np.mean([e["test"]["f1"] for e in horizons.values()])),
                "mean_test_fpr": float(np.mean([e["test"]["fpr"] for e in horizons.values()])),
                "mean_test_recall": float(np.mean([e["test"]["recall"] for e in horizons.values()]))}
        for rule in SHARED_RULES:
            thr = val["models"][name]["shared_rules"][rule]["shared_threshold"]
            horizons = {f"{h*30}s": {"test": conf(yt[:, i], pt[:, i], thr)}
                        for i, h in enumerate(HORIZONS)}
            m["shared_rules"][rule] = {
                "shared_threshold": thr, "horizons": horizons,
                "mean_test_f1": float(np.mean([e["test"]["f1"] for e in horizons.values()]))}
        # Unsupervised adaptation prototype: threshold = quantile of previous
        # W scores within the same day (past only, no labels). Warmup uses
        # val fpr_cap_5 threshold. Offline only.
        adapt = {}
        for window, q in ((240, 0.90), (480, 0.95), (240, 0.95)):
            per_h = {}
            for i, h in enumerate(HORIZONS):
                warm = val["models"][name]["rules"]["fpr_cap_5"]["horizons"][f"{h*30}s"]["val"]["threshold"]
                pred = np.zeros(len(pt), dtype=np.int8)
                for day in DAYS["test"]:
                    idx = np.where(dt == day)[0]
                    s = pt[idx, i]
                    for j in range(len(idx)):
                        thr = warm if j < 30 else float(np.quantile(s[max(0, j - window):j], q))
                        pred[idx[j]] = int(s[j] >= thr)
                y = yt[:, i]
                tn = int(((pred == 0) & (y == 0)).sum()); fp = int(((pred == 1) & (y == 0)).sum())
                fn = int(((pred == 0) & (y == 1)).sum()); tp = int(((pred == 1) & (y == 1)).sum())
                per_h[f"{h*30}s"] = {
                    "f1": float(f1_score(y, pred, zero_division=0)),
                    "recall": float(tp / max(1, tp + fn)),
                    "fpr": float(fp / max(1, fp + tn)),
                    "alert_rate": float(pred.mean()),
                    "per_day_f1": {d: float(f1_score(yt[dt == d, i], pred[dt == d],
                                                     zero_division=0)) for d in DAYS["test"]}}
            adapt[f"W{window}_q{int(q*100)}"] = {
                "per_horizon": per_h,
                "mean_test_f1": float(np.mean([e["f1"] for e in per_h.values()]))}
        m["unsupervised_adaptation_offline_only"] = adapt
        report["models"][name] = m
        print(name, "test ranking h1", m["ranking_test"]["30s"],
              {d: m["ranking_test_per_day"][d]["30s"] for d in DAYS["test"]})
        for rule in RULES:
            r = m["rules"][rule]
            print(f"  {rule:26s} passVal={r['passes_criteria_val']} meanTestF1={r['mean_test_f1']:.3f} "
                  f"FPR={r['mean_test_fpr']:.3f} rec={r['mean_test_recall']:.3f} "
                  f"perDay30s={ {d[:12]: round(v,3) for d,v in r['horizons']['30s']['test_per_day_f1'].items()} }")
        for k, v in adapt.items():
            print(f"  adapt {k}: meanTestF1={v['mean_test_f1']:.3f}")
    # test state profile (evaluation context only, after rules frozen)
    report["state_attack_profile_test"] = {}
    for day in DAYS["test"]:
        states = pd.read_parquet(
            ROOT / "data/states_unified" / f"{day}_TrafficForML_CICFlowMeter.parquet")
        atk = states[states.is_attack_mean > 0]
        report["state_attack_profile_test"][day] = {
            "states": int(len(states)), "attack_states": int(len(atk)),
            "attack_state_share": float(len(atk) / len(states)),
            "median_attack_intensity_in_attack_states": float(atk.is_attack_mean.median()),
            "median_attack_flows_in_attack_states": float(atk.attack_flow_count.median()),
            "median_total_flows_attack_states": float(atk.flow_count.median()),
            "median_total_flows_benign_states":
                float(states[states.is_attack_mean == 0].flow_count.median())}
    out = ROOT / "reports/threshold_rules.json"
    out.write_text(json.dumps(report, indent=2))
    print("wrote", out)
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["val", "test"], required=True)
    args = ap.parse_args()
    scores = get_scores()
    if args.phase == "val":
        phase_val(scores)
    else:
        phase_test(scores)


if __name__ == "__main__":
    main()
