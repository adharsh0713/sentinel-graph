"""Multi-seed benchmark: LSTM-30 vs GRU-10 vs LSTM-10 (reference).

Owner-approved follow-up to ADR-0020: is LSTM-30's ranking advantage and
GRU-10's stability real, or single-seed noise? Identical corrected-ordering
data, 5/2/3 day splits, hyperparams and per-horizon validation FPR<=5%
threshold rule as scripts/benchmark_challengers.py; only the seed varies
(42 + 1, 7, 123, 2024). No test tuning, no promotion: record + recommend.

Outputs reports/multiseed_benchmark.json with per-seed metrics and
mean +/- sample sd, plus paired per-seed differences.
"""
from __future__ import annotations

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
from scripts.benchmark_challengers import (DAYS, FEATURES, Forecaster,  # noqa: E402
                                          HORIZONS, choose_threshold, metrics)
from src.pipeline.data_pipeline import build_temporal_sequences  # noqa: E402

SEEDS = (42, 1, 7, 123, 2024)
CONFIGS = (("lstm", 30), ("gru", 10), ("lstm", 10))


def load_split(split: str, seq_len: int):
    Xs, ys, rs, onsets, day_ids = [], [], [], [], []
    for day in DAYS[split]:
        states = pd.read_parquet(
            ROOT / "data/states_unified" / f"{day}_TrafficForML_CICFlowMeter.parquet")
        arrays = build_temporal_sequences(states, feature_names=FEATURES,
                                          sequence_length=seq_len,
                                          horizons_steps=list(HORIZONS))
        Xs.append(arrays["X"])
        ys.append(np.column_stack([arrays[f"y_attack_h{h}"] for h in HORIZONS]))
        rs.append(np.column_stack([arrays[f"y_intensity_h{h}"] for h in HORIZONS]))
        onsets.append(arrays["y_onset_h1"])
        day_ids += [day] * len(arrays["X"])
    return (np.concatenate(Xs), np.concatenate(ys).astype(np.float32),
            np.concatenate(rs).astype(np.float32), np.concatenate(onsets),
            np.array(day_ids))


def alert_episodes(alert: np.ndarray, y: np.ndarray) -> tuple[int, int]:
    """Contiguous alert runs; false = no attack target in run or 10 steps after."""
    episodes = false_episodes = 0
    i = 0
    while i < len(alert):
        if alert[i]:
            j = i
            while j + 1 < len(alert) and alert[j + 1]:
                j += 1
            episodes += 1
            if y[i:min(len(y), j + 11)].sum() == 0:
                false_episodes += 1
            i = j + 1
        else:
            i += 1
    return episodes, false_episodes


def run_config(kind: str, seq_len: int, seed: int, data) -> dict:
    torch.manual_seed(seed)
    np.random.seed(seed)
    (Xtr, ytr, rtr, _, _), (Xv, yv, rv, _, _), (Xt, yt, rt, onset_t, test_days) = data
    mean = Xtr.reshape(-1, 24).mean(0)
    std = Xtr.reshape(-1, 24).std(0)
    std[std < 1e-6] = 1.0
    tensor = lambda X: torch.tensor(np.nan_to_num((X - mean) / std), dtype=torch.float32)
    xt, xv, xe = tensor(Xtr), tensor(Xv), tensor(Xt)
    pos = np.clip((1 - ytr.mean(0)) / np.maximum(ytr.mean(0), 1e-4), 1, 100)
    pw = torch.tensor(pos, dtype=torch.float32)
    model = Forecaster(kind)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    train_dl = DataLoader(TensorDataset(xt, torch.tensor(ytr), torch.tensor(rtr)),
                          batch_size=256, shuffle=True)
    val_dl = DataLoader(TensorDataset(xv, torch.tensor(yv), torch.tensor(rv)), batch_size=256)
    best, best_state, best_epoch = float("inf"), None, -1
    for epoch in range(20):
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
                    logits, y, pos_weight=pw) + 2 * nn.functional.l1_loss(inten, r)).item())
        score = float(np.mean(losses))
        if score < best:
            best, best_epoch = score, epoch
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        pv = torch.sigmoid(model(xv)[0]).numpy()
        pt_logits, rpt = model(xe)
        pt = torch.sigmoid(pt_logits).numpy()
        rpt = rpt.numpy()

    horizons = {}
    for i, h in enumerate(HORIZONS):
        thr, vfpr = choose_threshold(yv[:, i], pv[:, i])
        horizons[f"{h * 30}s"] = {
            "threshold": thr,
            "validation_threshold_fpr": vfpr,
            "validation_roc_auc": float(roc_auc_score(yv[:, i], pv[:, i])),
            "validation_pr_auc": float(average_precision_score(yv[:, i], pv[:, i])),
            "test": metrics(yt[:, i], pt[:, i], thr),
            "intensity_mae": float(np.mean(np.abs(rt[:, i] - rpt[:, i]))),
            "per_day_f1": {day: float(f1_score(
                yt[test_days == day, i],
                (pt[test_days == day, i] >= thr).astype(int), zero_division=0))
                for day in DAYS["test"]},
        }

    # h1 onset + alert-episode analysis, per test day (same definitions as
    # scripts/evaluate_calibration_leadtime.py).
    thr1 = horizons["30s"]["threshold"]
    total_onsets = caught = episodes = false_episodes = 0
    lead_steps = []
    for day in DAYS["test"]:
        mask = test_days == day
        alert = pt[mask, 0] >= thr1
        y_day = yt[mask, 0]
        ep, fep = alert_episodes(alert, y_day)
        episodes += ep
        false_episodes += fep
        for onset in np.where(onset_t[mask] == 1)[0]:
            total_onsets += 1
            if alert[onset]:
                caught += 1
                start = onset
                while start > 0 and alert[start - 1] and onset - start < 20:
                    start -= 1
                lead_steps.append(int(onset - start))
            else:
                lead_steps.append(None)

    result = {
        "model": kind, "sequence_length": seq_len, "seed": seed,
        "best_val_loss": best, "best_epoch": best_epoch,
        "horizons": horizons,
        "mean_test_f1": float(np.mean([v["test"]["f1"] for v in horizons.values()])),
        "mean_test_fpr": float(np.mean([v["test"]["fpr"] for v in horizons.values()])),
        "mean_test_roc_auc": float(np.mean([v["test"]["roc_auc"] for v in horizons.values()])),
        "mean_test_pr_auc": float(np.mean([v["test"]["pr_auc"] for v in horizons.values()])),
        "mean_val_roc_auc": float(np.mean([v["validation_roc_auc"] for v in horizons.values()])),
        "per_day_h1_f1": horizons["30s"]["per_day_f1"],
        "onsets": {"total": total_onsets, "caught_at_or_before": caught,
                   "lead_steps_30s_each": lead_steps},
        "alert_episodes_test_h1": episodes,
        "false_alert_episodes_h1": false_episodes,
    }
    print(kind, seq_len, "seed", seed, "meanF1", round(result["mean_test_f1"], 4),
          "meanROC", round(result["mean_test_roc_auc"], 4),
          "valROC", round(result["mean_val_roc_auc"], 4),
          "onsets", f"{caught}/{total_onsets}", flush=True)
    return result


def mean_sd(values) -> dict:
    arr = np.asarray(values, dtype=float)
    return {"mean": float(arr.mean()),
            "sd": float(arr.std(ddof=1)) if len(arr) > 1 else 0.0,
            "min": float(arr.min()), "max": float(arr.max()),
            "per_seed": [float(v) for v in arr]}


def summarise(results: list[dict]) -> dict:
    summary = {}
    for kind, seq_len in CONFIGS:
        runs = [r for r in results if r["model"] == kind and r["sequence_length"] == seq_len]
        runs.sort(key=lambda r: SEEDS.index(r["seed"]))
        entry = {
            "seeds": [r["seed"] for r in runs],
            "mean_test_f1": mean_sd([r["mean_test_f1"] for r in runs]),
            "mean_test_fpr": mean_sd([r["mean_test_fpr"] for r in runs]),
            "mean_test_roc_auc": mean_sd([r["mean_test_roc_auc"] for r in runs]),
            "mean_test_pr_auc": mean_sd([r["mean_test_pr_auc"] for r in runs]),
            "mean_val_roc_auc": mean_sd([r["mean_val_roc_auc"] for r in runs]),
            "val_roc_auc_h1": mean_sd([r["horizons"]["30s"]["validation_roc_auc"] for r in runs]),
            "alert_episodes_test_h1": mean_sd([r["alert_episodes_test_h1"] for r in runs]),
            "false_alert_episodes_h1": mean_sd([r["false_alert_episodes_h1"] for r in runs]),
            "onsets_caught": [r["onsets"]["caught_at_or_before"] for r in runs],
            "onsets_total": runs[0]["onsets"]["total"],
            "horizons": {},
            "per_day_h1_f1": {},
        }
        for h in HORIZONS:
            key = f"{h * 30}s"
            entry["horizons"][key] = {
                "threshold": mean_sd([r["horizons"][key]["threshold"] for r in runs]),
                "test_f1": mean_sd([r["horizons"][key]["test"]["f1"] for r in runs]),
                "test_fpr": mean_sd([r["horizons"][key]["test"]["fpr"] for r in runs]),
                "test_roc_auc": mean_sd([r["horizons"][key]["test"]["roc_auc"] for r in runs]),
                "test_pr_auc": mean_sd([r["horizons"][key]["test"]["pr_auc"] for r in runs]),
                "validation_roc_auc": mean_sd(
                    [r["horizons"][key]["validation_roc_auc"] for r in runs]),
            }
        for day in DAYS["test"]:
            entry["per_day_h1_f1"][day] = mean_sd([r["per_day_h1_f1"][day] for r in runs])
        summary[f"{kind}-{seq_len}"] = entry
    return summary


def paired(results: list[dict]) -> dict:
    def series(kind, seq_len, field):
        runs = {r["seed"]: r for r in results
                if r["model"] == kind and r["sequence_length"] == seq_len}
        return np.array([runs[s][field] for s in SEEDS], dtype=float)

    out = {}
    for (a, b) in ((("lstm", 30), ("gru", 10)), (("gru", 10), ("lstm", 10)),
                   (("lstm", 30), ("lstm", 10))):
        label = f"{a[0]}-{a[1]}_minus_{b[0]}-{b[1]}"
        out[label] = {}
        for field in ("mean_test_f1", "mean_test_roc_auc", "mean_test_pr_auc",
                      "mean_val_roc_auc"):
            diff = series(*a, field) - series(*b, field)
            out[label][field] = {
                "per_seed_diff": [float(d) for d in diff],
                "mean_diff": float(diff.mean()),
                "sd_diff": float(diff.std(ddof=1)),
                "seeds_positive": int((diff > 0).sum()),
                "seeds_negative": int((diff < 0).sum()),
            }
    return out


def main() -> None:
    data_by_len = {seq_len: tuple(load_split(s, seq_len) for s in ("train", "val", "test"))
                   for seq_len in (10, 30)}
    results = []
    for kind, seq_len in CONFIGS:
        for seed in SEEDS:
            results.append(run_config(kind, seq_len, seed, data_by_len[seq_len]))
    report = {
        "protocol": ("corrected ordering, 5/2/3 day splits, horizons 30/60/120/300s, "
                     "train-only normalisation, class-weighted BCE + 2*L1 intensity, "
                     "20 epochs, batch 256, hidden 64, 2 layers, dropout 0.2, "
                     "per-horizon validation FPR<=5% thresholds; only seed varies"),
        "seeds": list(SEEDS),
        "configs": [f"{k}-{n}" for k, n in CONFIGS],
        "results": results,
        "summary": summarise(results),
        "paired_differences": paired(results),
        "note": ("No promotion without owner approval. Seed 42 reproduces the "
                 "single-seed challenger benchmark procedure. Test metrics are "
                 "evaluation only; nothing was tuned on test."),
    }
    (ROOT / "reports/multiseed_benchmark.json").write_text(json.dumps(report, indent=2))
    print("wrote reports/multiseed_benchmark.json")
    for name, entry in report["summary"].items():
        f1 = entry["mean_test_f1"]
        print(name, f"F1 {f1['mean']:.3f}±{f1['sd']:.3f}",
              f"ROC {entry['mean_test_roc_auc']['mean']:.3f}±{entry['mean_test_roc_auc']['sd']:.3f}",
              f"valROC {entry['mean_val_roc_auc']['mean']:.3f}±{entry['mean_val_roc_auc']['sd']:.3f}",
              "onsets", entry["onsets_caught"])


if __name__ == "__main__":
    main()
