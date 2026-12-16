"""Quiet-attack host/packet feature ablation (ADR-0023).

Owner chose representation change over own-formulation next. PCAP subset
covers 8/10 days (train Tue-20 RAR + Wed-21 have no subset captures).
Primary ablation keeps the full 5/2/3 protocol: host block for the two
uncovered train days is train-mean imputed (zero after normalisation)
with an explicit coverage-mask channel, never presented as observed
zeros. A covered-days-only (3/2/3) sensitivity run floored both arms
(F1~0, test ROC 0.39/0.60 GRU) because removing Tue-20/Wed-21 from
training breaks threshold transfer; it is reported in ADR-0023.
Both arms identical days/windows/seeds/threshold rule (val FPR<=5%).
Arms: 24 aggregate features vs 24 + 24 host/packet features + mask,
GRU-10 and TCN-10, 5 seeds. Feature list fixed a priori in
src/pipeline/host_packet_features.py; onset descriptives from train only.
No test tuning, no promotion.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.benchmark_batch2 import TCNForecaster, evaluate  # noqa: E402
from scripts.benchmark_challengers import FEATURES, Forecaster, HORIZONS  # noqa: E402
from scripts.benchmark_multiseed import mean_sd  # noqa: E402
from src.pipeline.data_pipeline import build_temporal_sequences  # noqa: E402
from src.pipeline.host_packet_features import FEATURES as HOST_FEATURES  # noqa: E402
from src.pipeline.host_packet_features import build_day_features  # noqa: E402

SEEDS = (42, 1, 7, 123, 2024)
COVERED = {"Wednesday-14-02-2018", "Thursday-15-02-2018", "Friday-16-02-2018",
           "Thursday-22-02-2018", "Friday-23-02-2018", "Wednesday-28-02-2018",
           "Thursday-01-03-2018", "Friday-02-03-2018"}
DAYS = {
    "train": ["Wednesday-14-02-2018", "Thursday-15-02-2018", "Friday-16-02-2018",
              "Tuesday-20-02-2018", "Wednesday-21-02-2018"],
    "val": ["Thursday-22-02-2018", "Friday-23-02-2018"],
    "test": ["Wednesday-28-02-2018", "Thursday-01-03-2018", "Friday-02-03-2018"],
}
CACHE = ROOT / "data/host_packet_features"


def day_host_features(day: str, states: pd.DataFrame) -> np.ndarray:
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / f"{day}_v2.npy"
    if path.exists():
        arr = np.load(path)
        if arr.shape == (len(states), len(HOST_FEATURES)):
            return arr
    arr = build_day_features(ROOT / "data/pcap_hosts" / day, states,
                             ROOT / "data/host_graph" / f"{day}.npz")
    np.save(path, arr)
    print("built host features", day, arr.shape, flush=True)
    return arr


def load_split(split: str, augmented: bool):
    Xs, ys, rs, onsets, day_ids = [], [], [], [], []
    for day in DAYS[split]:
        states = pd.read_parquet(
            ROOT / "data/states_unified" / f"{day}_TrafficForML_CICFlowMeter.parquet")
        frame = states.copy()
        names = list(FEATURES)
        if augmented:
            if day in COVERED:
                host = day_host_features(day, states)
                mask = np.ones(len(states), dtype=np.float32)
            else:
                # covered-train mean imputation; mask channel marks it missing
                means = []
                for d in DAYS["train"]:
                    if d in COVERED:
                        st = pd.read_parquet(
                            ROOT / "data/states_unified"
                            / f"{d}_TrafficForML_CICFlowMeter.parquet")
                        means.append(day_host_features(d, st))
                host = np.tile(np.concatenate(means).mean(0), (len(states), 1))
                mask = np.zeros(len(states), dtype=np.float32)
            for j, name in enumerate(HOST_FEATURES):
                frame[f"host_{name}"] = host[:, j]
            frame["host_coverage_mask"] = mask
            names += [f"host_{n}" for n in HOST_FEATURES] + ["host_coverage_mask"]
        a = build_temporal_sequences(frame, feature_names=names, sequence_length=10,
                                     horizons_steps=list(HORIZONS))
        Xs.append(a["X"])
        ys.append(np.column_stack([a[f"y_attack_h{h}"] for h in HORIZONS]))
        rs.append(np.column_stack([a[f"y_intensity_h{h}"] for h in HORIZONS]))
        onsets.append(a["y_onset_h1"])
        day_ids += [day] * len(a["X"])
    return {"X": np.concatenate(Xs), "y": np.concatenate(ys).astype(np.float32),
            "r": np.concatenate(rs).astype(np.float32),
            "onset": np.concatenate(onsets), "days": np.array(day_ids)}


def train(factory, data, seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    train_d, val, test = data
    dim = train_d["X"].shape[2]
    mean = train_d["X"].reshape(-1, dim).mean(0)
    std = train_d["X"].reshape(-1, dim).std(0)
    std[std < 1e-6] = 1.0
    tensor = lambda X: torch.tensor(np.nan_to_num((X - mean) / std), dtype=torch.float32)  # noqa: E731
    xt, xv, xe = tensor(train_d["X"]), tensor(val["X"]), tensor(test["X"])
    pos = np.clip((1 - train_d["y"].mean(0)) / np.maximum(train_d["y"].mean(0), 1e-4), 1, 100)
    pw = torch.tensor(pos, dtype=torch.float32)
    model = factory(dim)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    train_dl = DataLoader(TensorDataset(xt, torch.tensor(train_d["y"]),
                                        torch.tensor(train_d["r"])),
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
        pt = torch.sigmoid(model(xe)[0]).numpy()
    return pv, pt


def onset_trajectory(pt_seeds, test):
    """Mean h1 risk at onset-2..+5 windows, averaged over seeds and onsets."""
    offsets = list(range(-2, 6))
    per_offset = {o: [] for o in offsets}
    detail = []
    for day in DAYS["test"]:
        mask = np.where(test["days"] == day)[0]
        onset_idx = np.where(test["onset"][mask] == 1)[0]
        for oi in onset_idx:
            row = {"day": day, "window_index_in_day": int(oi)}
            for o in offsets:
                j = oi + o
                if 0 <= j < len(mask):
                    vals = [float(pt[mask[j], 0]) for pt in pt_seeds]
                    per_offset[o].append(np.mean(vals))
                    row[f"risk_offset_{o:+d}"] = float(np.mean(vals))
            detail.append(row)
    return {"mean_risk_by_offset": {f"{o:+d}": float(np.mean(v)) if v else None
                                    for o, v in per_offset.items()},
            "onsets": detail}


def train_onset_descriptives():
    """Train-only: host-feature means at onset states vs benign states."""
    rows_onset, rows_benign, rows_attack = [], [], []
    onset_counts = {}
    for day in DAYS["train"]:
        if day not in COVERED:
            continue
        states = pd.read_parquet(
            ROOT / "data/states_unified" / f"{day}_TrafficForML_CICFlowMeter.parquet")
        host = day_host_features(day, states)
        attack = (states["is_attack_mean"].to_numpy() > 0)
        onset = np.zeros(len(states), bool)
        onset[1:] = attack[1:] & ~attack[:-1]
        onset_counts[day] = int(onset.sum())
        # state before onset is the last input state of an onset window
        pre = np.zeros(len(states), bool)
        pre[:-1] = onset[1:]
        rows_onset.append(host[pre])
        rows_benign.append(host[~attack & ~pre])
        rows_attack.append(host[attack])
    onset_arr = np.concatenate(rows_onset) if rows_onset else np.empty((0, len(HOST_FEATURES)))
    benign_arr = np.concatenate(rows_benign)
    attack_arr = np.concatenate(rows_attack)
    table = {}
    for j, name in enumerate(HOST_FEATURES):
        table[name] = {
            "pre_onset_mean": float(onset_arr[:, j].mean()) if len(onset_arr) else None,
            "benign_mean": float(benign_arr[:, j].mean()),
            "attack_mean": float(attack_arr[:, j].mean()),
        }
    return {"train_onsets_by_day": onset_counts,
            "n_pre_onset_states": int(len(onset_arr)), "features": table}


def summarise(runs, pt_seeds, test):
    return {
        "mean_test_f1": mean_sd([r["mean_test_f1"] for r in runs]),
        "mean_test_fpr": mean_sd([r["mean_test_fpr"] for r in runs]),
        "mean_test_roc_auc": mean_sd([r["mean_test_roc_auc"] for r in runs]),
        "mean_test_pr_auc": mean_sd([r["mean_test_pr_auc"] for r in runs]),
        "mean_val_roc_auc": mean_sd([r["mean_val_roc_auc"] for r in runs]),
        "mean_test_ece": mean_sd([r["mean_test_ece"] for r in runs]),
        "quiet_day_h1_f1_mean": mean_sd([r["quiet_day_h1_f1_mean"] for r in runs]),
        "per_day_h1_f1": {d: mean_sd([r["per_day_h1_f1"][d] for r in runs])
                          for d in DAYS["test"]},
        "onsets_caught_per_seed": [r["onsets"]["caught_at_or_before"] for r in runs],
        "onsets_total": runs[0]["onsets"]["total"],
        "alert_episodes_test_h1": mean_sd([r["alert_episodes_test_h1"] for r in runs]),
        "false_alert_episodes_h1": mean_sd([r["false_alert_episodes_h1"] for r in runs]),
        "onset_trajectory": onset_trajectory(pt_seeds, test),
        "runs": runs,
    }


def main():
    start = time.time()
    descriptives = train_onset_descriptives()
    print("train onsets", descriptives["train_onsets_by_day"], flush=True)
    results = {}
    coverage = {}
    for augmented in (False, True):
        data = tuple(load_split(s, augmented) for s in ("train", "val", "test"))
        if augmented:
            for split in ("train", "val", "test"):
                for day in DAYS[split]:
                    if day not in COVERED:
                        coverage[day] = {"states": None, "covered": False}
                        continue
                    states = pd.read_parquet(
                        ROOT / "data/states_unified"
                        / f"{day}_TrafficForML_CICFlowMeter.parquet")
                    host = day_host_features(day, states)
                    cov = host[:, HOST_FEATURES.index("coverage_ratio")]
                    coverage[day] = {
                        "states": int(len(states)),
                        "coverage_ratio_median": float(np.median(cov)),
                        "coverage_ratio_mean": float(cov.mean()),
                    }
        arm = "host_packet" if augmented else "aggregate_only"
        for name, factory in (("gru-10", lambda d: Forecaster("gru", input_dim=d)),
                              ("tcn-10", lambda d: TCNForecaster(input_dim=d))):
            runs, pts = [], []
            for seed in SEEDS:
                pv, pt = train(factory, data, seed)
                runs.append(evaluate(pv, pt, data[1], data[2]))
                pts.append(pt)
                print(arm, name, "seed", seed,
                      "F1", round(runs[-1]["mean_test_f1"], 4),
                      "quiet", round(runs[-1]["quiet_day_h1_f1_mean"], 4),
                      "valROC", round(runs[-1]["mean_val_roc_auc"], 4),
                      "onsets", runs[-1]["onsets"], flush=True)
            results[f"{name}+{arm}"] = {
                "seeds": list(SEEDS), "input_dim": int(data[0]["X"].shape[2]),
                **summarise(runs, pts, data[2])}
    report = {
        "protocol": ("Full 5/2/3 protocol. PCAP subset covers 8/10 days; "
                     "uncovered train days Tue-20/Wed-21 host block is "
                     "zero-imputed pre-normalisation with explicit "
                     "coverage-mask channel (not observed zeros). Same "
                     "windows/seeds/horizons both arms, per-horizon val "
                     "FPR<=5% thresholds, 20 epochs. Aggregate arm = 24 "
                     "champion features; host_packet arm = 24 + 24 "
                     "host/packet features + mask, from subset captures "
                     "(~23 of ~440 hosts/day). Covered-only 3/2/3 "
                     "sensitivity floored both arms (ADR-0023). "
                     "No test tuning, no promotion."),
        "host_features": HOST_FEATURES,
        "coverage_by_day": coverage,
        "train_onset_descriptives": descriptives,
        "results": results,
        "runtime_seconds": round(time.time() - start, 1),
    }
    (ROOT / "reports/quiet_host_packet_features.json").write_text(
        json.dumps(report, indent=2))
    print("wrote reports/quiet_host_packet_features.json")
    for name, r in results.items():
        print(name, f"F1 {r['mean_test_f1']['mean']:.3f}±{r['mean_test_f1']['sd']:.3f}",
              f"ROC {r['mean_test_roc_auc']['mean']:.3f}",
              f"valROC {r['mean_val_roc_auc']['mean']:.3f}",
              f"quiet {r['quiet_day_h1_f1_mean']['mean']:.3f}",
              "onsets", r["onsets_caught_per_seed"], "/", r["onsets_total"],
              f"ECE {r['mean_test_ece']['mean']:.3f}")


if __name__ == "__main__":
    main()
