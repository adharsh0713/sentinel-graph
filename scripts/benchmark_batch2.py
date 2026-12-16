"""Challenger batch 2: seed-ensembles, classical models, TCN.

Owner-approved evidence-table batch after ADR-0021. No champion swap or
promotion. Corrected ordering, 5/2/3 day splits, horizons 30/60/120/300s,
per-horizon thresholds chosen on validation at FPR<=5% (same rule for every
score-producing model). Nothing tuned on test.

1. Seed-ensembles (mean probability): LSTM-30 x5 seeds, GRU-10 x5,
   combined LSTM-30+GRU-10 (aligned on common window-end timestamps).
2. Classical: XGBoost / RandomForest / LogisticRegression on flattened
   10x24 + per-feature delta summaries; separate model per horizon;
   class weighting documented per model; 3 seeds where stochastic.
3. TCN: dilated causal conv encoder, sequence lengths 10 and 30, 5 seeds,
   same heads/loss/threshold rule as the RNN challengers.

Outputs reports/challenger_batch2.json with a decision-matrix table.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss,
                             f1_score, roc_auc_score)
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.benchmark_challengers import (DAYS, FEATURES, Forecaster,  # noqa: E402
                                          HORIZONS, choose_threshold, metrics)
from scripts.benchmark_multiseed import alert_episodes, mean_sd  # noqa: E402
from src.pipeline.data_pipeline import build_temporal_sequences  # noqa: E402

SEEDS5 = (42, 1, 7, 123, 2024)
SEEDS3 = (42, 1, 7)
QUIET_DAYS = DAYS["test"][:2]  # 28 Feb + 1 Mar; 2 Mar is the loud botnet day


def load_split_ts(split: str, seq_len: int):
    Xs, ys, rs, onsets, day_ids, stamps = [], [], [], [], [], []
    for day in DAYS[split]:
        states = pd.read_parquet(
            ROOT / "data/states_unified" / f"{day}_TrafficForML_CICFlowMeter.parquet")
        a = build_temporal_sequences(states, feature_names=FEATURES,
                                     sequence_length=seq_len,
                                     horizons_steps=list(HORIZONS))
        Xs.append(a["X"])
        ys.append(np.column_stack([a[f"y_attack_h{h}"] for h in HORIZONS]))
        rs.append(np.column_stack([a[f"y_intensity_h{h}"] for h in HORIZONS]))
        onsets.append(a["y_onset_h1"])
        day_ids += [day] * len(a["X"])
        stamps.append(a["timestamps"].astype("datetime64[ns]").astype(np.int64))
    return {"X": np.concatenate(Xs), "y": np.concatenate(ys).astype(np.float32),
            "r": np.concatenate(rs).astype(np.float32),
            "onset": np.concatenate(onsets), "days": np.array(day_ids),
            "ts": np.concatenate(stamps)}


def ece(y: np.ndarray, p: np.ndarray, bins: int = 10) -> float:
    edges = np.linspace(0, 1, bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (p > lo) & (p <= hi) if lo > 0 else (p >= lo) & (p <= hi)
        if mask.sum():
            total += mask.mean() * abs(y[mask].mean() - p[mask].mean())
    return float(total)


def evaluate(pv, pt, val, test) -> dict:
    """Thresholds from validation scores (FPR<=5%); test metrics per horizon."""
    horizons = {}
    for i, h in enumerate(HORIZONS):
        thr, vfpr = choose_threshold(val["y"][:, i], pv[:, i])
        horizons[f"{h * 30}s"] = {
            "threshold": thr, "validation_threshold_fpr": vfpr,
            "validation_roc_auc": float(roc_auc_score(val["y"][:, i], pv[:, i])),
            "test": metrics(test["y"][:, i], pt[:, i], thr),
            "test_ece_10bin": ece(test["y"][:, i], pt[:, i]),
            "test_brier": float(brier_score_loss(test["y"][:, i], pt[:, i])),
            "per_day_f1": {day: float(f1_score(
                test["y"][test["days"] == day, i],
                (pt[test["days"] == day, i] >= thr).astype(int), zero_division=0))
                for day in DAYS["test"]},
        }
    thr1 = horizons["30s"]["threshold"]
    total_onsets = caught = episodes = false_episodes = 0
    for day in DAYS["test"]:
        mask = test["days"] == day
        alert = pt[mask, 0] >= thr1
        ep, fep = alert_episodes(alert, test["y"][mask, 0])
        episodes += ep
        false_episodes += fep
        onsets = np.where(test["onset"][mask] == 1)[0]
        total_onsets += len(onsets)
        caught += int(alert[onsets].sum()) if len(onsets) else 0
    return {
        "horizons": horizons,
        "mean_test_f1": float(np.mean([v["test"]["f1"] for v in horizons.values()])),
        "mean_test_fpr": float(np.mean([v["test"]["fpr"] for v in horizons.values()])),
        "mean_test_roc_auc": float(np.mean([v["test"]["roc_auc"] for v in horizons.values()])),
        "mean_test_pr_auc": float(np.mean([v["test"]["pr_auc"] for v in horizons.values()])),
        "mean_val_roc_auc": float(np.mean([v["validation_roc_auc"] for v in horizons.values()])),
        "mean_test_ece": float(np.mean([v["test_ece_10bin"] for v in horizons.values()])),
        "mean_test_brier": float(np.mean([v["test_brier"] for v in horizons.values()])),
        "per_day_h1_f1": horizons["30s"]["per_day_f1"],
        "quiet_day_h1_f1_mean": float(np.mean(
            [horizons["30s"]["per_day_f1"][d] for d in QUIET_DAYS])),
        "onsets": {"total": int(total_onsets), "caught_at_or_before": int(caught)},
        "alert_episodes_test_h1": int(episodes),
        "false_alert_episodes_h1": int(false_episodes),
        "test_windows": int(len(test["y"])),
    }


class TCNForecaster(nn.Module):
    """Dilated causal conv encoder (kernel 3, dilations 1/2/4/8, ch 64)."""

    def __init__(self, input_dim=24, channels=64):
        super().__init__()
        layers, in_ch = [], input_dim
        for dilation in (1, 2, 4, 8):
            pad = 2 * dilation
            layers += [nn.ConstantPad1d((pad, 0), 0.0),
                       nn.Conv1d(in_ch, channels, 3, dilation=dilation),
                       nn.ReLU(), nn.Dropout(0.2)]
            in_ch = channels
        self.encoder = nn.Sequential(*layers)
        self.risk_heads = nn.ModuleList([nn.Linear(channels, 1) for _ in HORIZONS])
        self.intensity_heads = nn.ModuleList(
            [nn.Sequential(nn.Linear(channels, 1), nn.Sigmoid()) for _ in HORIZONS])

    def forward(self, x):
        z = self.encoder(x.transpose(1, 2))[:, :, -1]
        return (torch.cat([h(z) for h in self.risk_heads], 1),
                torch.cat([h(z) for h in self.intensity_heads], 1))


def train_neural(factory, data, seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    train, val, test = data
    mean = train["X"].reshape(-1, 24).mean(0)
    std = train["X"].reshape(-1, 24).std(0)
    std[std < 1e-6] = 1.0
    tensor = lambda X: torch.tensor(np.nan_to_num((X - mean) / std), dtype=torch.float32)  # noqa: E731
    xt, xv, xe = tensor(train["X"]), tensor(val["X"]), tensor(test["X"])
    pos = np.clip((1 - train["y"].mean(0)) / np.maximum(train["y"].mean(0), 1e-4), 1, 100)
    pw = torch.tensor(pos, dtype=torch.float32)
    model = factory()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    train_dl = DataLoader(TensorDataset(xt, torch.tensor(train["y"]),
                                        torch.tensor(train["r"])),
                          batch_size=256, shuffle=True)
    val_dl = DataLoader(TensorDataset(xv, torch.tensor(val["y"]),
                                      torch.tensor(val["r"])), batch_size=256)
    best, best_state = float("inf"), None
    for _ in range(20):
        model.train()
        for x, y, r in train_dl:
            opt.zero_grad()
            logits, inten = model(x)
            loss = (nn.functional.binary_cross_entropy_with_logits(logits, y, pos_weight=pw)
                    + 2 * nn.functional.l1_loss(inten, r))
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        model.eval()
        losses = []
        with torch.no_grad():
            for x, y, r in val_dl:
                logits, inten = model(x)
                losses.append((nn.functional.binary_cross_entropy_with_logits(
                    logits, y, pos_weight=pw)
                    + 2 * nn.functional.l1_loss(inten, r)).item())
        score = float(np.mean(losses))
        if score < best:
            best = score
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        pv = torch.sigmoid(model(xv)[0]).numpy()
        start = time.perf_counter()
        pt = torch.sigmoid(model(xe)[0]).numpy()
        infer_ms = (time.perf_counter() - start) * 1000 / len(xe)
    params = sum(p.numel() for p in model.parameters())
    return pv, pt, {"params": int(params), "inference_ms_per_window": float(infer_ms),
                    "best_val_loss": best}


def classical_features(X: np.ndarray) -> np.ndarray:
    """Flattened 10x24 + per-feature last-first, mean, max, slope (24*14)."""
    n, steps, feats = X.shape
    t = np.arange(steps, dtype=np.float32)
    t_centered = t - t.mean()
    slope = np.einsum("t,ntf->nf", t_centered, X) / (t_centered ** 2).sum()
    return np.nan_to_num(np.concatenate(
        [X.reshape(n, steps * feats), X[:, -1] - X[:, 0],
         X.mean(1), X.max(1), slope], axis=1)).astype(np.float32)


def run_classical(name, data, seed):
    train, val, test = data
    Ftr, Fv, Ft = (classical_features(d["X"]) for d in data)
    pv = np.zeros_like(val["y"], dtype=float)
    pt = np.zeros_like(test["y"], dtype=float)
    start = time.perf_counter()
    for i in range(len(HORIZONS)):
        ytr = train["y"][:, i].astype(int)
        if name == "xgboost":
            neg, posn = (ytr == 0).sum(), max(1, (ytr == 1).sum())
            clf = XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.05,
                                subsample=0.9, colsample_bytree=0.8,
                                scale_pos_weight=float(neg / posn),
                                random_state=seed, n_jobs=4, eval_metric="logloss")
            clf.fit(Ftr, ytr)
        elif name == "random_forest":
            clf = RandomForestClassifier(n_estimators=300, class_weight="balanced",
                                         random_state=seed, n_jobs=4)
            clf.fit(Ftr, ytr)
        else:  # logistic
            scaler = StandardScaler().fit(Ftr)
            clf = LogisticRegression(max_iter=1000, class_weight="balanced",
                                     random_state=seed)
            clf.fit(scaler.transform(Ftr), ytr)
            pv[:, i] = clf.predict_proba(scaler.transform(Fv))[:, 1]
            pt[:, i] = clf.predict_proba(scaler.transform(Ft))[:, 1]
            continue
        pv[:, i] = clf.predict_proba(Fv)[:, 1]
        pt[:, i] = clf.predict_proba(Ft)[:, 1]
    elapsed = time.perf_counter() - start
    return pv, pt, {"feature_dim": int(Ftr.shape[1]),
                    "train_plus_infer_seconds_all_horizons": float(elapsed)}


def align(a_split, b_split):
    """Indices of common (day, window-end timestamp) in both splits."""
    key_a = {(d, t): i for i, (d, t) in enumerate(zip(a_split["days"], a_split["ts"]))}
    idx_a, idx_b = [], []
    for j, (d, t) in enumerate(zip(b_split["days"], b_split["ts"])):
        if (d, t) in key_a:
            idx_a.append(key_a[(d, t)])
            idx_b.append(j)
    return np.array(idx_a), np.array(idx_b)


def subset(split, idx):
    return {k: (v[idx] if isinstance(v, np.ndarray) else v) for k, v in split.items()}


def main() -> None:
    data10 = tuple(load_split_ts(s, 10) for s in ("train", "val", "test"))
    data30 = tuple(load_split_ts(s, 30) for s in ("train", "val", "test"))
    results: dict = {}

    # 1. Seed ensembles (retrain members, keep probabilities).
    members = {}
    for label, factory, data in (("lstm-30", lambda: Forecaster("lstm"), data30),
                                 ("gru-10", lambda: Forecaster("gru"), data10)):
        pvs, pts, meta = [], [], None
        for seed in SEEDS5:
            pv, pt, meta = train_neural(factory, data, seed)
            pvs.append(pv)
            pts.append(pt)
            print(label, "member seed", seed, "done", flush=True)
        members[label] = (np.mean(pvs, 0), np.mean(pts, 0), data, meta)
        results[f"ensemble-{label}-x5"] = {
            **evaluate(np.mean(pvs, 0), np.mean(pts, 0), data[1], data[2]),
            "history_steps": 30 if label == "lstm-30" else 10,
            "members": 5, "member_params": meta["params"],
            "member_inference_ms_per_window": meta["inference_ms_per_window"],
        }
    # Combined ensemble on common window-end timestamps.
    pv30, pt30, _, meta30 = members["lstm-30"]
    pv10, pt10, _, meta10 = members["gru-10"]
    va30, va10 = align(data30[1], data10[1])
    ta30, ta10 = align(data30[2], data10[2])
    assert np.allclose(data30[2]["y"][ta30], data10[2]["y"][ta10])
    results["ensemble-lstm30+gru10-x10"] = {
        **evaluate((pv30[va30] + pv10[va10]) / 2, (pt30[ta30] + pt10[ta10]) / 2,
                   subset(data30[1], va30), subset(data30[2], ta30)),
        "history_steps": 30, "members": 10,
        "member_params": meta30["params"] + meta10["params"],
        "note": "Evaluated on common window-end timestamps (len-30 window count).",
    }

    # 2. Classical models, 3 seeds.
    for name in ("xgboost", "random_forest", "logistic_regression"):
        runs = []
        for seed in SEEDS3:
            pv, pt, meta = run_classical(name, data10, seed)
            runs.append(evaluate(pv, pt, data10[1], data10[2]))
            print(name, "seed", seed, "meanF1", round(runs[-1]["mean_test_f1"], 4),
                  flush=True)
        results[name] = {
            "seeds": list(SEEDS3), "history_steps": 10, "meta": meta,
            "mean_test_f1": mean_sd([r["mean_test_f1"] for r in runs]),
            "mean_test_fpr": mean_sd([r["mean_test_fpr"] for r in runs]),
            "mean_test_roc_auc": mean_sd([r["mean_test_roc_auc"] for r in runs]),
            "mean_test_pr_auc": mean_sd([r["mean_test_pr_auc"] for r in runs]),
            "mean_val_roc_auc": mean_sd([r["mean_val_roc_auc"] for r in runs]),
            "mean_test_ece": mean_sd([r["mean_test_ece"] for r in runs]),
            "quiet_day_h1_f1_mean": mean_sd([r["quiet_day_h1_f1_mean"] for r in runs]),
            "per_day_h1_f1": {d: mean_sd([r["per_day_h1_f1"][d] for r in runs])
                              for d in DAYS["test"]},
            "onsets_caught": [r["onsets"]["caught_at_or_before"] for r in runs],
            "onsets_total": runs[0]["onsets"]["total"],
            "alert_episodes_test_h1": mean_sd([r["alert_episodes_test_h1"] for r in runs]),
            "runs": runs,
        }

    # 3. TCN 10/30, 5 seeds.
    for seq_len, data in ((10, data10), (30, data30)):
        runs, meta = [], None
        for seed in SEEDS5:
            pv, pt, meta = train_neural(TCNForecaster, data, seed)
            runs.append(evaluate(pv, pt, data[1], data[2]))
            print(f"tcn-{seq_len}", "seed", seed,
                  "meanF1", round(runs[-1]["mean_test_f1"], 4), flush=True)
        results[f"tcn-{seq_len}"] = {
            "seeds": list(SEEDS5), "history_steps": seq_len, "meta": meta,
            "mean_test_f1": mean_sd([r["mean_test_f1"] for r in runs]),
            "mean_test_fpr": mean_sd([r["mean_test_fpr"] for r in runs]),
            "mean_test_roc_auc": mean_sd([r["mean_test_roc_auc"] for r in runs]),
            "mean_test_pr_auc": mean_sd([r["mean_test_pr_auc"] for r in runs]),
            "mean_val_roc_auc": mean_sd([r["mean_val_roc_auc"] for r in runs]),
            "mean_test_ece": mean_sd([r["mean_test_ece"] for r in runs]),
            "quiet_day_h1_f1_mean": mean_sd([r["quiet_day_h1_f1_mean"] for r in runs]),
            "per_day_h1_f1": {d: mean_sd([r["per_day_h1_f1"][d] for r in runs])
                              for d in DAYS["test"]},
            "onsets_caught": [r["onsets"]["caught_at_or_before"] for r in runs],
            "onsets_total": runs[0]["onsets"]["total"],
            "alert_episodes_test_h1": mean_sd([r["alert_episodes_test_h1"] for r in runs]),
            "runs": runs,
        }

    # Decision matrix incl. ADR-0021 references.
    multiseed = json.loads((ROOT / "reports/multiseed_benchmark.json").read_text())
    matrix = []
    for name in ("gru-10", "lstm-30", "lstm-10"):
        s = multiseed["summary"][name]
        matrix.append({
            "model": f"{name} (ADR-0021)", "f1_mean": s["mean_test_f1"]["mean"],
            "f1_sd": s["mean_test_f1"]["sd"], "roc": s["mean_test_roc_auc"]["mean"],
            "pr": s["mean_test_pr_auc"]["mean"],
            "quiet_day_h1_f1": float(np.mean(
                [s["per_day_h1_f1"][d]["mean"] for d in QUIET_DAYS])),
            "onsets": f"{max(s['onsets_caught'])}/{s['onsets_total']} best seed",
            "ece": None, "history_steps": int(name.split("-")[1])})
    for name, r in results.items():
        if name.startswith("ensemble"):
            matrix.append({"model": name, "f1_mean": r["mean_test_f1"], "f1_sd": 0.0,
                           "roc": r["mean_test_roc_auc"], "pr": r["mean_test_pr_auc"],
                           "quiet_day_h1_f1": r["quiet_day_h1_f1_mean"],
                           "onsets": f"{r['onsets']['caught_at_or_before']}/{r['onsets']['total']}",
                           "ece": r["mean_test_ece"],
                           "history_steps": r["history_steps"]})
        else:
            matrix.append({"model": name, "f1_mean": r["mean_test_f1"]["mean"],
                           "f1_sd": r["mean_test_f1"]["sd"],
                           "roc": r["mean_test_roc_auc"]["mean"],
                           "pr": r["mean_test_pr_auc"]["mean"],
                           "quiet_day_h1_f1": r["quiet_day_h1_f1_mean"]["mean"],
                           "onsets": f"{max(r['onsets_caught'])}/{r['onsets_total']} best seed",
                           "ece": r["mean_test_ece"]["mean"],
                           "history_steps": r["history_steps"]})

    report = {
        "protocol": ("corrected ordering, 5/2/3 splits, horizons 30/60/120/300s, "
                     "per-horizon validation FPR<=5% thresholds for every model; "
                     "ensembles = mean probability over seeds 42/1/7/123/2024; "
                     "classical features flattened 10x24 + delta/mean/max/slope, "
                     "separate model per horizon, XGBoost scale_pos_weight=neg/pos, "
                     "RF/logistic class_weight=balanced, 3 seeds; TCN dilated causal "
                     "conv k3 d1/2/4/8 ch64, same heads/loss as RNNs, 5 seeds. "
                     "No test tuning, no promotion."),
        "results": results,
        "decision_matrix": matrix,
    }
    (ROOT / "reports/challenger_batch2.json").write_text(json.dumps(report, indent=2))
    print("wrote reports/challenger_batch2.json")
    for row in matrix:
        print(row["model"], f"F1 {row['f1_mean']:.3f}±{row['f1_sd']:.3f}",
              f"ROC {row['roc']:.3f}", f"PR {row['pr']:.3f}",
              f"quiet {row['quiet_day_h1_f1']:.3f}", "onsets", row["onsets"],
              "ECE", None if row["ece"] is None else round(row["ece"], 3))


if __name__ == "__main__":
    main()
