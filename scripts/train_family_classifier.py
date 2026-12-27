"""R2: attack-family classifier for MITRE evidence mapping.

Builds dominant-family targets at +30s (h1) per sequence by re-aggregating
raw label counts per 30s bin (chunked, Timestamp+Label only), trains an LSTM
classifier on the same 5/2/3 splits, chooses an abstention threshold on
validation, and reports per-family precision/recall on test.

Outputs: models/family/model.pt, reports/family_mitre_metrics.json
Label cache: data/family_labels/<day>.npz (gitignored data).
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import classification_report, confusion_matrix
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.pipeline.data_pipeline import correct_cic_12h_timestamps  # noqa: E402
from src.pipeline.mitre import FAMILIES, MITRE_MAP, family_for_label, require_known_labels  # noqa: E402

DAYS = {
    "train": ["Wednesday-14-02-2018", "Thursday-15-02-2018", "Friday-16-02-2018",
              "Tuesday-20-02-2018", "Wednesday-21-02-2018"],
    "val": ["Thursday-22-02-2018", "Friday-23-02-2018"],
    "test": ["Wednesday-28-02-2018", "Thursday-01-03-2018", "Friday-02-03-2018"],
}
FAM_IDX = {f: i for i, f in enumerate(FAMILIES)}


def family_counts_for_day(day: str) -> dict[int, Counter]:
    """bin epoch-second -> Counter of family flow counts."""
    cache = ROOT / "data/family_labels" / f"{day}.corrected12h.v2.json"  # ADR-0019 scrambled bins; v2: ADR-0086 LOIC-UDP mapping, v1 cache is defective for 21 Feb and must not be reused
    if cache.exists():
        return {int(k): Counter(v) for k, v in json.loads(cache.read_text()).items()}
    raw = ROOT / "data/raw/CIC-IDS2018" / f"{day}_TrafficForML_CICFlowMeter.csv"
    bins: dict[int, Counter] = {}
    unknown: Counter = Counter()
    for chunk in pd.read_csv(raw, usecols=["Timestamp", "Label"], chunksize=500_000,
                             low_memory=False, encoding="utf-8-sig"):
        ts = correct_cic_12h_timestamps(pd.to_datetime(
            chunk["Timestamp"].astype("string").str.strip(),
            errors="coerce", dayfirst=True))
        ok = ts.notna()
        chunk, ts = chunk[ok], ts[ok]
        bin_s = (ts.astype("int64") // 10**9 // 30 * 30).to_numpy()
        for b, label in zip(bin_s, chunk["Label"]):
            fam = family_for_label(label)
            if fam is None:
                unknown[str(label)] += 1
                continue
            bins.setdefault(int(b), Counter())[fam] += 1
    if unknown:
        # Programme 3 ADR-0086: unknown attack labels must surface, never
        # be silently dropped into the benign family target.
        require_known_labels(unknown.keys())
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps({str(k): dict(v) for k, v in bins.items()}))
    return bins


def load_split(split: str):
    Xs, ys, day_ids = [], [], []
    for day in DAYS[split]:
        with np.load(ROOT / "data/sequences_unified" / f"{day}_TrafficForML_CICFlowMeter.npz") as d:
            X, ts = np.asarray(d["X"]), np.asarray(d["timestamps"])
        bins = family_counts_for_day(day)
        # target bin = last input state + 30s
        target_s = (ts.astype("datetime64[s]").astype(np.int64) + 30)
        y = np.zeros(len(X), dtype=np.int64)
        for i, b in enumerate(target_s):
            counts = bins.get(int(b))
            if counts:
                attack = {f: c for f, c in counts.items() if f != "benign"}
                if attack:
                    y[i] = FAM_IDX[max(attack, key=attack.get)]
        Xs.append(X); ys.append(y); day_ids += [day] * len(X)
        print(day, Counter(FAMILIES[i] for i in y))
    return np.concatenate(Xs), np.concatenate(ys), np.array(day_ids)


class FamilyLSTM(nn.Module):
    def __init__(self, input_dim=24, hidden_dim=64, n_classes=len(FAMILIES)):
        super().__init__()
        self.encoder = nn.LSTM(input_dim, hidden_dim, num_layers=2,
                               batch_first=True, dropout=0.2)
        self.head = nn.Linear(hidden_dim, n_classes)

    def forward(self, x):
        out, _ = self.encoder(x)
        return self.head(out[:, -1])


def predict(model, X, mean, std):
    xn = np.nan_to_num((X - mean) / std).astype(np.float32)
    outs = []
    model.eval()
    with torch.no_grad():
        for i in range(0, len(xn), 512):
            outs.append(torch.softmax(model(torch.tensor(xn[i:i + 512])), dim=1).numpy())
    return np.concatenate(outs)


def main() -> None:
    torch.manual_seed(42); np.random.seed(42)
    data = {s: load_split(s) for s in ("train", "val", "test")}
    Xtr, ytr, _ = data["train"]
    mean = Xtr.reshape(-1, 24).mean(0); std = Xtr.reshape(-1, 24).std(0)
    std[std < 1e-6] = 1.0
    tensor = lambda X: torch.tensor(np.nan_to_num((X - mean) / std), dtype=torch.float32)
    counts = np.bincount(ytr, minlength=len(FAMILIES)).astype(float)
    w = np.where(counts > 0, 1.0 / np.sqrt(np.maximum(counts, 1)), 0.0)
    weights = torch.tensor(w / w[w > 0].mean(), dtype=torch.float32)
    model = FamilyLSTM()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    train_dl = DataLoader(TensorDataset(tensor(Xtr), torch.tensor(ytr)),
                          batch_size=256, shuffle=True)
    Xv, yv, _ = data["val"]
    best, best_state = float("inf"), None
    for epoch in range(20):
        model.train()
        for x, y in train_dl:
            opt.zero_grad()
            loss = nn.functional.cross_entropy(model(x), y, weight=weights)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        pv = predict(model, Xv, mean, std)
        val_loss = float(nn.functional.cross_entropy(
            torch.tensor(np.log(np.clip(pv, 1e-9, 1))), torch.tensor(yv), weight=weights))
        if val_loss < best:
            best, best_state = val_loss, {k: v.clone() for k, v in model.state_dict().items()}
        print(f"epoch={epoch + 1} val_loss={val_loss:.4f} best={best:.4f}")
    model.load_state_dict(best_state)

    # Abstention threshold on validation: maximise macro-F1 over covered
    # attack predictions subject to coverage >= 30% of true-attack samples.
    pv = predict(model, Xv, mean, std)
    best_thr, best_score = 0.5, -1.0
    for thr in np.arange(0.30, 0.96, 0.05):
        covered = pv.max(1) >= thr
        attack = yv > 0
        if attack.sum() == 0 or covered[attack].mean() < 0.30:
            continue
        rep = classification_report(yv[covered], pv[covered].argmax(1),
                                    labels=list(range(len(FAMILIES))),
                                    zero_division=0, output_dict=True)
        if rep["macro avg"]["f1-score"] > best_score:
            best_score, best_thr = rep["macro avg"]["f1-score"], float(thr)

    Xt, yt, test_days = data["test"]
    pt = predict(model, Xt, mean, std)
    pred, conf = pt.argmax(1), pt.max(1)
    covered = conf >= best_thr
    report = {
        "families": FAMILIES,
        "mitre_map": MITRE_MAP,
        "abstention_threshold_from_validation": best_thr,
        "validation_macro_f1_covered": best_score,
        "test": {
            "n": int(len(yt)),
            "coverage": float(covered.mean()),
            "coverage_true_attack": float(covered[yt > 0].mean()) if (yt > 0).any() else None,
            "accuracy_covered": float((pred[covered] == yt[covered]).mean()) if covered.any() else None,
            "per_family": classification_report(
                yt, pred, labels=list(range(len(FAMILIES))),
                target_names=FAMILIES, zero_division=0, output_dict=True),
            "per_family_covered_only": classification_report(
                yt[covered], pred[covered], labels=list(range(len(FAMILIES))),
                target_names=FAMILIES, zero_division=0, output_dict=True) if covered.any() else None,
            "confusion_matrix_rows_true_cols_pred": confusion_matrix(
                yt, pred, labels=list(range(len(FAMILIES)))).tolist(),
            "per_day_accuracy_covered": {
                day: float((pred[(test_days == day) & covered] == yt[(test_days == day) & covered]).mean())
                if ((test_days == day) & covered).any() else None
                for day in DAYS["test"]},
        },
        "train_family_counts": {FAMILIES[i]: int(counts[i]) for i in range(len(FAMILIES))},
        "caveat": "Family = dominant attack family in +30s bin; families absent from train/val cannot be recognised. Mapping is family-level, not tactic ground truth.",
    }
    out = ROOT / "models/family"; out.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": best_state, "input_dim": 24, "hidden_dim": 64,
                "families": FAMILIES, "feature_mean": mean.tolist(),
                "feature_std": std.tolist(),
                "abstention_threshold": best_thr, "seed": 42}, out / "model.pt")
    (ROOT / "reports/family_mitre_metrics.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({k: report[k] for k in
                      ("abstention_threshold_from_validation", "test")}, indent=2)[:4000])


if __name__ == "__main__":
    main()
