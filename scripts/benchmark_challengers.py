"""Challenger benchmark: LSTM vs GRU x sequence lengths 5/10/20/30.

Same locked protocol as champion: 5/2/3 day splits, horizons 1/2/4/10 steps,
train-only normalisation, class-weighted BCE + 2*L1 intensity, 20 epochs,
seed 42, thresholds on validation at FPR<=5%, test metrics + per-day F1.
Sequences rebuilt from states parquet at each length.
Outputs reports/challenger_benchmark.json and GRU(10) checkpoint to
models/gru_challenger/model.pt. No promotion: record + recommend only.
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
from src.pipeline.data_pipeline import build_temporal_sequences, load_config  # noqa: E402

HORIZONS = (1, 2, 4, 10)
DAYS = {
    "train": ["Wednesday-14-02-2018", "Thursday-15-02-2018", "Friday-16-02-2018",
              "Tuesday-20-02-2018", "Wednesday-21-02-2018"],
    "val": ["Thursday-22-02-2018", "Friday-23-02-2018"],
    "test": ["Wednesday-28-02-2018", "Thursday-01-03-2018", "Friday-02-03-2018"],
}
FEATURES = load_config(ROOT / "config/pipeline.yaml")["features"]["names"]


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


def load_split(split: str, seq_len: int):
    Xs, ys, rs, day_ids = [], [], [], []
    for day in DAYS[split]:
        states = pd.read_parquet(
            ROOT / "data/states_unified" / f"{day}_TrafficForML_CICFlowMeter.parquet")
        arrays = build_temporal_sequences(states, feature_names=FEATURES,
                                          sequence_length=seq_len,
                                          horizons_steps=list(HORIZONS))
        Xs.append(arrays["X"])
        ys.append(np.column_stack([arrays[f"y_attack_h{h}"] for h in HORIZONS]))
        rs.append(np.column_stack([arrays[f"y_intensity_h{h}"] for h in HORIZONS]))
        day_ids += [day] * len(arrays["X"])
    return (np.concatenate(Xs), np.concatenate(ys).astype(np.float32),
            np.concatenate(rs).astype(np.float32), np.array(day_ids))


def choose_threshold(y, p, max_fpr=0.05):
    best = None
    for thr in np.unique(np.r_[0.0, p, 1.0]):
        pred = (p >= thr).astype(np.int8)
        tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
        fpr = fp / max(1, tn + fp)
        if fpr <= max_fpr:
            cand = (recall_score(y, pred, zero_division=0),
                    f1_score(y, pred, zero_division=0), float(thr), float(fpr))
            if best is None or cand[:2] > best[:2]:
                best = cand
    return best[2:] if best else (1.0, 0.0)


def metrics(y, p, thr):
    pred = (p >= thr).astype(np.int8)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {"threshold": float(thr),
            "precision": float(precision_score(y, pred, zero_division=0)),
            "recall": float(recall_score(y, pred, zero_division=0)),
            "f1": float(f1_score(y, pred, zero_division=0)),
            "fpr": float(fp / max(1, fp + tn)),
            "roc_auc": float(roc_auc_score(y, p)) if len(np.unique(y)) > 1 else None,
            "pr_auc": float(average_precision_score(y, p)) if len(np.unique(y)) > 1 else None}


def run_config(kind: str, seq_len: int, data) -> dict:
    torch.manual_seed(42); np.random.seed(42)
    (Xtr, ytr, rtr, _), (Xv, yv, rv, _), (Xt, yt, rt, test_days) = data
    mean = Xtr.reshape(-1, 24).mean(0); std = Xtr.reshape(-1, 24).std(0)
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
    best, best_state = float("inf"), None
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
        model.eval(); losses = []
        with torch.no_grad():
            for x, y, r in val_dl:
                logits, inten = model(x)
                losses.append((nn.functional.binary_cross_entropy_with_logits(
                    logits, y, pos_weight=pw) + 2 * nn.functional.l1_loss(inten, r)).item())
        score = float(np.mean(losses))
        if score < best:
            best, best_state = score, {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state); model.eval()
    with torch.no_grad():
        pv = torch.sigmoid(model(xv)[0]).numpy()
        pt, rpt = model(xe); pt = torch.sigmoid(pt).numpy(); rpt = rpt.numpy()
    horizons, thresholds = {}, {}
    for i, h in enumerate(HORIZONS):
        thr, vfpr = choose_threshold(yv[:, i], pv[:, i])
        thresholds[str(h)] = thr
        horizons[f"{h * 30}s"] = {
            "validation_threshold_fpr": vfpr,
            "test": metrics(yt[:, i], pt[:, i], thr),
            "intensity_mae": float(np.mean(np.abs(rt[:, i] - rpt[:, i]))),
            "per_day_f1": {day: float(f1_score(
                yt[test_days == day, i],
                (pt[test_days == day, i] >= thr).astype(int), zero_division=0))
                for day in DAYS["test"]},
        }
    result = {"model": kind, "sequence_length": seq_len,
              "history_minutes": seq_len * 0.5, "best_val_loss": best,
              "horizons": horizons,
              "mean_test_f1": float(np.mean([v["test"]["f1"] for v in horizons.values()]))}
    if kind == "gru" and seq_len == 10:
        out = ROOT / "models/gru_challenger"; out.mkdir(parents=True, exist_ok=True)
        torch.save({"state_dict": best_state, "input_dim": 24, "hidden_dim": 64,
                    "sequence_length": 10, "horizons": list(HORIZONS),
                    "feature_mean": mean.tolist(), "feature_std": std.tolist(),
                    "thresholds": thresholds, "seed": 42}, out / "model.pt")
    print(kind, seq_len, "meanF1", round(result["mean_test_f1"], 4),
          {k: round(v["test"]["f1"], 3) for k, v in horizons.items()}, flush=True)
    return result


def main() -> None:
    results = []
    for seq_len in (5, 10, 20, 30):
        data = tuple(load_split(s, seq_len) for s in ("train", "val", "test"))
        for kind in ("lstm", "gru"):
            results.append(run_config(kind, seq_len, data))
    champion = json.loads((ROOT / "reports/m2_multi_horizon_metrics.json").read_text())
    report = {
        "protocol": "5/2/3 day splits, horizons 30/60/120/300s, val FPR<=5% thresholds, 20 epochs, seed 42",
        "champion_lstm_len10_reference": {
            f"{int(k.split('_')[0]) * 30}s": v["test"]["f1"] for k, v in champion.items()},
        "results": results,
        "note": "No promotion without owner approval. LSTM len10 here is a retrain under identical protocol for comparability.",
    }
    (ROOT / "reports/challenger_benchmark.json").write_text(json.dumps(report, indent=2))
    print("wrote reports/challenger_benchmark.json")


if __name__ == "__main__":
    main()
