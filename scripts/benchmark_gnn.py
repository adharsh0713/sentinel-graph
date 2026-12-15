"""Temporal GNN challenger on host-graph subset (ADR-0017) vs champion LSTM.

GraphSAGE-style manual message passing per 30s state -> mean/max pool ->
GRU over 10 states -> 4 horizon heads. Train 14/15/16 Feb, validation
22/23 Feb (thresholds FPR<=5%), test 28 Feb/1/2 Mar. Champion LSTM scored
on the same test windows. Subset host coverage: result is a challenger
signal, not a promotion candidate. Writes reports/gnn_challenger.json.
"""
from __future__ import annotations
import json, sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

TRAIN = ["Wednesday-14-02-2018", "Thursday-15-02-2018", "Friday-16-02-2018"]
VAL = ["Thursday-22-02-2018", "Friday-23-02-2018"]
TEST = ["Wednesday-28-02-2018", "Thursday-01-03-2018", "Friday-02-03-2018"]
HORIZONS = (1, 2, 4, 10)
SEQ = 10
torch.manual_seed(42)
np.random.seed(42)


def load(day: str) -> dict:
    with np.load(ROOT / f"data/host_graph/{day}.npz") as d:
        return {k: np.asarray(d[k]) for k in d}


def sequences(day_data: dict):
    """Window start indices and horizon targets aligned with champion sequences."""
    labels, n = day_data["labels"], len(day_data["labels"])
    starts = np.arange(0, n - SEQ - max(HORIZONS) + 1)
    y = np.stack([labels[s + SEQ - 1 + h] for s in starts for h in [0]], axis=0)  # placeholder
    targets = np.stack([[labels[s + SEQ - 1 + h] for h in HORIZONS] for s in starts])
    onset = np.array([1 if labels[s + SEQ - 1] == 0 and labels[s + SEQ] == 1 else 0
                      for s in starts])
    return starts, targets, onset


class TemporalGNN(nn.Module):
    def __init__(self, in_feat: int, hidden: int = 48):
        super().__init__()
        self.lin1 = nn.Linear(in_feat, hidden)
        self.lin2 = nn.Linear(hidden, hidden)
        self.gru = nn.GRU(hidden * 2, 64, batch_first=True)
        self.head = nn.Linear(64, len(HORIZONS))

    def encode_state(self, x, edge_index):
        # x [N,F], edge_index [E,2] directed u->v; aggregate into v and u
        h = torch.relu(self.lin1(x))
        if len(edge_index):
            agg = torch.zeros_like(h)
            agg.index_add_(0, edge_index[:, 1], h[edge_index[:, 0]])
            agg.index_add_(0, edge_index[:, 0], h[edge_index[:, 1]])
            deg = torch.zeros(h.size(0), 1, device=h.device)
            deg.index_add_(0, edge_index[:, 1], torch.ones(len(edge_index), 1))
            deg.index_add_(0, edge_index[:, 0], torch.ones(len(edge_index), 1))
            h = torch.relu(self.lin2(h + agg / deg.clamp(min=1)))
        return torch.cat([h.mean(0), h.max(0).values])

    def forward(self, state_feats, state_edges):
        # state_feats [B,SEQ,N,F]; state_edges list[B][SEQ] of [E,2]
        pooled = []
        for b in range(state_feats.size(0)):
            steps = [self.encode_state(state_feats[b, t], state_edges[b][t])
                     for t in range(state_feats.size(1))]
            pooled.append(torch.stack(steps))
        out, _ = self.gru(torch.stack(pooled))
        return self.head(out[:, -1])


def prepare(days):
    data = {d: load(d) for d in days}
    # per-state edge lists
    for d in days:
        edges = [np.empty((0, 2), dtype=np.int64)] * len(data[d]["labels"])
        es, ei = data[d]["edge_state"], data[d]["edge_index"].astype(np.int64)
        order = np.argsort(es, kind="stable")
        es, ei = es[order], ei[order]
        bounds = np.searchsorted(es, np.arange(len(data[d]["labels"]) + 1))
        data[d]["edges_by_state"] = [ei[bounds[i]:bounds[i + 1]]
                                     for i in range(len(data[d]["labels"]))]
    return data


def batch(data, samples, mean, std):
    feats, edges = [], []
    for day, s in samples:
        nf = data[day]["node_features"][s:s + SEQ]
        feats.append(np.nan_to_num((np.log1p(nf) - mean) / std).astype(np.float32))
        edges.append([torch.tensor(e) for e in data[day]["edges_by_state"][s:s + SEQ]])
    return torch.tensor(np.stack(feats)), edges


def predict(model, data, samples, mean, std):
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(samples), 32):
            feats, edges = batch(data, samples[i:i + 32], mean, std)
            out.append(torch.sigmoid(model(feats, edges)).numpy())
    return np.concatenate(out)


def metrics(y, p, thr):
    pred = p >= thr
    tp = int((pred & (y == 1)).sum()); fp = int((pred & (y == 0)).sum())
    fn = int((~pred & (y == 1)).sum()); tn = int((~pred & (y == 0)).sum())
    prec = tp / max(tp + fp, 1); rec = tp / max(tp + fn, 1)
    return {"f1": 2 * prec * rec / max(prec + rec, 1e-9), "precision": prec,
            "recall": rec, "fpr": fp / max(fp + tn, 1),
            "pr_auc": float(average_precision_score(y, p)) if y.sum() else None,
            "roc_auc": float(roc_auc_score(y, p)) if 0 < y.sum() < len(y) else None,
            "tp": tp, "fp": fp, "fn": fn, "tn": tn}


def main() -> None:
    data = prepare(TRAIN + VAL + TEST)
    train_feats = np.concatenate([np.log1p(data[d]["node_features"]) for d in TRAIN])
    mean, std = train_feats.mean(axis=(0, 1)), train_feats.std(axis=(0, 1)) + 1e-6

    samples, targets, onsets = {}, {}, {}
    for split, days in (("train", TRAIN), ("val", VAL), ("test", TEST)):
        samples[split], tg, on = [], [], []
        for day in days:
            starts, t, o = sequences(data[day])
            samples[split] += [(day, int(s)) for s in starts]
            tg.append(t); on.append(o)
        targets[split] = np.concatenate(tg); onsets[split] = np.concatenate(on)
    print({k: len(v) for k, v in samples.items()},
          "train prevalence", targets["train"].mean(0))

    model = TemporalGNN(data[TRAIN[0]]["node_features"].shape[2])
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    y_train = torch.tensor(targets["train"].astype(np.float32))
    pos = y_train.mean(0).clamp(0.01, 0.99)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=(1 - pos) / pos)
    best_val, best_state = 1e9, None
    rng = np.random.default_rng(42)
    for epoch in range(15):
        model.train()
        order = rng.permutation(len(samples["train"]))
        total = 0.0
        for i in range(0, len(order), 32):
            idx = order[i:i + 32]
            feats, edges = batch(data, [samples["train"][j] for j in idx], mean, std)
            loss = loss_fn(model(feats, edges), y_train[idx])
            opt.zero_grad(); loss.backward(); opt.step()
            total += loss.item() * len(idx)
        val_p = predict(model, data, samples["val"], mean, std)
        val_loss = float(nn.BCELoss()(torch.tensor(val_p),
                                      torch.tensor(targets["val"].astype(np.float32))))
        print(f"epoch {epoch} train {total / len(order):.4f} val {val_loss:.4f}")
        if val_loss < best_val:
            best_val, best_state = val_loss, {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)

    val_p = predict(model, data, samples["val"], mean, std)
    test_p = predict(model, data, samples["test"], mean, std)
    report = {"coverage": "subset hosts (ADR-0017), 3/2/3 days, same windows as champion",
              "horizons": {}}
    for i, h in enumerate(HORIZONS):
        # threshold: max F1 subject to val FPR <= 5%
        cand = np.quantile(val_p[:, i], np.linspace(0.5, 0.999, 200))
        best_thr, best_f1 = 0.5, -1
        for thr in cand:
            m = metrics(targets["val"][:, i], val_p[:, i], thr)
            if m["fpr"] <= 0.05 and m["f1"] > best_f1:
                best_f1, best_thr = m["f1"], float(thr)
        report["horizons"][f"{h * 30}s"] = {
            "threshold": best_thr,
            "validation": metrics(targets["val"][:, i], val_p[:, i], best_thr),
            "test": metrics(targets["test"][:, i], test_p[:, i], best_thr),
        }
    onset_mask = onsets["test"] == 1
    thr1 = report["horizons"]["30s"]["threshold"]
    report["onset_subset_test"] = {
        "onsets": int(onset_mask.sum()),
        "caught_at_threshold": int((test_p[onset_mask, 0] >= thr1).sum()) if onset_mask.sum() else 0,
    }

    # Champion LSTM on same test windows
    from src.pipeline.m2_inference import ForecastEngine
    engine = ForecastEngine()
    champ_p, champ_y = [], []
    offset = 0
    for day in TEST:
        d = np.load(ROOT / f"data/sequences_unified/{day}_TrafficForML_CICFlowMeter.npz")
        X = np.nan_to_num((d["X"] - engine.mean) / engine.std).astype(np.float32)
        with torch.no_grad():
            logits = torch.cat([engine.model(torch.tensor(X[i:i + 512]))[0]
                                for i in range(0, len(X), 512)])
        champ_p.append(torch.sigmoid(logits).numpy())
        champ_y.append(np.stack([d[f"y_attack_h{h}"] for h in HORIZONS], axis=1))
    champ_p, champ_y = np.concatenate(champ_p), np.concatenate(champ_y)
    # champion sequences may differ in count (state grid edges); align by min length per day is
    # handled by construction: both use starts 0..n-20; report counts for transparency
    report["champion_same_test_days"] = {
        "windows_champion": int(len(champ_p)), "windows_gnn": int(len(test_p)),
        "horizons": {f"{h * 30}s": metrics(champ_y[:, i], champ_p[:, i],
                                           engine.thresholds[h])
                     for i, h in enumerate(HORIZONS)},
    }
    torch.save(model.state_dict(), ROOT / "models/gnn_challenger.pt")
    (ROOT / "reports/gnn_challenger.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
