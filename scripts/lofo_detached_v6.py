"""LOFO selection + detached latent injection v6 (ADR-0056).

Stage lofo: retrain SentinelNet (champion arch), GRU+host,
world model v2 (joint) and v6 (detached) per leave-one-family-
out fold inside train (brute 14Feb / DoS 15+16Feb / DDoS
20+21Feb), 3 seeds, fixed epochs, final-epoch weights, no
validation selection anywhere. Threshold rules (fixed 0.5,
alarm-rate quantile, conformal) computed from fold-train scores
only, chosen by worst-fold LOFO F1. Resumable per-run cache.

Stage final: train v6 on full train, 5 seeds, chosen threshold
rule from full-train scores, evaluate test ONCE, dynamics vs
all ADR-0055 controls, day-level bootstrap CI, Sidak note.
No promotion.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import scripts.programme_gru_host_own as prog  # noqa: E402
from scripts.dynamics_controls import (  # noqa: E402
    ridge_fit, ridge_predict, subset_maes, tod_bin, tod_means,
    window_target_minutes)
from scripts.operating_point_fix import merged_episodes  # noqa: E402
from scripts.world_model_v2 import day_arrays as day_arrays73  # noqa: E402
from scripts.world_model_v3 import day_arrays as day_arrays49  # noqa: E402
from src.pipeline.sentinelnet import SentinelNet  # noqa: E402
from src.pipeline.world_model_v2 import WorldModelV2  # noqa: E402
from src.pipeline.world_model_v4 import COMPACT_IDX, HORIZON_STEPS  # noqa: E402
from src.pipeline.world_model_v6 import WorldModelV6  # noqa: E402

HIST, FUT = 10, 10
torch.set_num_threads(1)  # parallel workers; threads thrash here
FAMILIES = {
    "brute_force": ["Wednesday-14-02-2018"],
    "dos": ["Thursday-15-02-2018", "Friday-16-02-2018"],
    "ddos": ["Tuesday-20-02-2018", "Wednesday-21-02-2018"],
}
LOFO_SEEDS = (42, 1, 7)
CACHE = ROOT / "data/lofo_v6_cache"
CACHE.mkdir(parents=True, exist_ok=True)



def seed_everything(seed: int) -> torch.Generator:
    """ADR-0058 determinism: seed all RNGs, deterministic CPU ops.

    Returns a seeded generator for DataLoader shuffling so batch
    order does not depend on global RNG state / worker scheduling.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    g = torch.Generator()
    g.manual_seed(seed)
    return g

# ------------------------------------------------------------------ data
def windows(arrays: dict, days: list[str]) -> dict:
    seqs, ys, rs, day_list, onsets, y20, r20 = [], [], [], [], [], [], []
    for day in days:
        a = arrays[day]
        n = len(a["X"]) - (HIST + FUT) + 1
        win = np.lib.stride_tricks.sliding_window_view(
            a["X"], (HIST + FUT, a["X"].shape[1]))[:, 0]
        seqs.append(np.ascontiguousarray(win[:n]))
        end = np.arange(n) + HIST - 1
        ys.append(np.column_stack(
            [a["attack"][end + h] for h in HORIZON_STEPS]).astype(np.float32))
        rs.append(np.column_stack(
            [a["intensity"][end + h] for h in HORIZON_STEPS]).astype(np.float32))
        onsets.append(((a["attack"][end + 1] == 1)
                       & (a["attack"][end] == 0)).astype(np.int8))
        day_list += [day] * n
        for key, acc in (("attack", y20), ("intensity", r20)):
            acc.append(np.ascontiguousarray(
                np.lib.stride_tricks.sliding_window_view(
                    a[key], HIST + FUT)[:n]))
    return {"seq": np.concatenate(seqs), "y": np.concatenate(ys),
            "r": np.concatenate(rs), "days": np.array(day_list),
            "onset": np.concatenate(onsets),
            "y20": np.concatenate(y20), "r20": np.concatenate(r20)}


def norm_stats(train_seq):
    dim = train_seq.shape[2]
    mean = train_seq.reshape(-1, dim).mean(0)
    std = train_seq.reshape(-1, dim).std(0)
    std[std < 1e-6] = 1.0
    return mean, std


def to_tensor(seq, mean, std):
    return torch.tensor(np.nan_to_num((seq - mean) / std),
                        dtype=torch.float32)


def pos_weight_of(y):
    prev = float(y.mean())
    return float(np.clip((1 - prev) / max(prev, 1e-4), 1, 100))


def train_taus(train_seq_norm: np.ndarray) -> dict[int, float]:
    """Train-only transition taus (ADR-0056; was validation)."""
    last = train_seq_norm[:, HIST - 1][:, list(COMPACT_IDX)]
    taus = {}
    for step in range(1, FUT + 1):
        fut = train_seq_norm[:, HIST - 1 + step][:, list(COMPACT_IDX)]
        taus[step] = float(np.quantile(np.abs(fut - last).mean(1), 0.75))
    return taus


def train_damped_k(train_seq_norm, taus) -> dict[int, float]:
    last = train_seq_norm[:, HIST - 1][:, list(COMPACT_IDX)]
    out = {}
    for step in HORIZON_STEPS:
        fut = train_seq_norm[:, HIST - 1 + step][:, list(COMPACT_IDX)]
        trans = np.abs(fut - last).mean(1) > taus[step]
        best_k, best = 0.0, float("inf")
        for k in np.arange(0.0, 0.51, 0.1):
            mae = float(np.abs(last[trans] * (1 - k) - fut[trans]).mean())
            if mae < best:
                best_k, best = float(k), mae
        out[step] = best_k
    return out


# -------------------------------------------------------------- training
def predict_scores(model, x: torch.Tensor, kind: str) -> np.ndarray:
    model.eval()
    outs = []
    with torch.no_grad():
        for i in range(0, len(x), 512):
            xb = x[i:i + 512]
            if kind in ("sentinelnet", "gru_host"):
                logits, _ = model(xb[:, :HIST])
                outs.append(torch.sigmoid(logits).numpy())
            else:
                outs.append(model.forecast(xb[:, :HIST])
                            ["horizon_risk"].numpy())
    return np.concatenate(outs)


def train_classifier(kind, xtr, ytr, rtr, seed, epochs=20):
    gen = seed_everything(seed)
    if kind == "sentinelnet":
        model = SentinelNet()
    else:
        model = prog.GRUForecaster(input_dim=49, hidden_dim=64,
                                   dropout=0.2, layers=2)
    pw = torch.tensor(
        np.clip((1 - ytr.mean(0)) / np.maximum(ytr.mean(0), 1e-4), 1, 100),
        dtype=torch.float32)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    dl = DataLoader(TensorDataset(xtr, torch.tensor(ytr), torch.tensor(rtr)),
                    batch_size=256, shuffle=True, generator=gen)
    for _ in range(epochs):
        model.train()
        for x, y, r in dl:
            opt.zero_grad()
            logits, inten = model(x[:, :HIST])
            loss = F.binary_cross_entropy_with_logits(
                logits, y, pos_weight=pw) + 2 * F.l1_loss(inten, r)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
    return model


def train_wm_v2(xtr, y20, r20, seed, epochs=60):
    gen = seed_everything(seed)
    model = WorldModelV2()
    pw = torch.tensor(pos_weight_of(y20), dtype=torch.float32)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=epochs, eta_min=1e-4)
    dl = DataLoader(TensorDataset(xtr, torch.tensor(y20), torch.tensor(r20)),
                    batch_size=256, shuffle=True, generator=gen)
    for _ in range(epochs):
        model.train()
        for x, y, r in dl:
            opt.zero_grad()
            loss, _ = model.loss(x, y, r, pw, HIST)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()
    return model


def train_v6(xtr, y20, r20, seed, taus, epochs=40,
             eread_hidden=64, eread_dropout=0.2):
    gen = seed_everything(seed)
    model = WorldModelV6(eread_hidden=eread_hidden,
                         eread_dropout=eread_dropout)
    pw = torch.tensor(pos_weight_of(y20), dtype=torch.float32)
    taus_t = torch.tensor([taus[s] for s in range(1, FUT + 1)],
                          dtype=torch.float32)
    opt = torch.optim.AdamW([
        {"params": list(model.dyn_parameters()), "weight_decay": 1e-4},
        {"params": list(model.readout_parameters()), "weight_decay": 1e-2},
    ], lr=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=epochs, eta_min=1e-4)
    dl = DataLoader(TensorDataset(xtr, torch.tensor(y20), torch.tensor(r20)),
                    batch_size=256, shuffle=True, generator=gen)
    grad_log = []
    for epoch in range(epochs):
        model.train()
        dn = rn = 0.0
        for x, y, r in dl:
            opt.zero_grad()
            dloss, _ = model.dynamics_loss(x, taus=taus_t)
            rloss, _ = model.readout_loss(x, y, r, pw)
            (dloss + rloss).backward()
            dn += float(torch.nn.utils.clip_grad_norm_(
                model.dyn_parameters(), 1e9))
            rn += float(torch.nn.utils.clip_grad_norm_(
                list(model.readout_parameters()), 1e9))
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()
        grad_log.append({"epoch": epoch, "dyn_grad_norm": dn / len(dl),
                         "readout_grad_norm": rn / len(dl)})
    return model, grad_log


def v6_rollout_states(model, x):
    model.eval()
    with torch.no_grad():
        return torch.cat([model.forecast(x[i:i + 512, :HIST])
                          ["predicted_states"]
                          for i in range(0, len(x), 512)]).numpy()


def v6_ablation_scores(model, x, zero_eread=False, zero_dyn=False):
    model.eval()
    outs = []
    with torch.no_grad():
        for i in range(0, len(x), 512):
            out = model.head_logits(x[i:i + 512, :HIST],
                                    zero_eread=zero_eread, zero_dyn=zero_dyn)
            idx = [s - 1 for s in HORIZON_STEPS]
            outs.append(torch.sigmoid(out["logits"][:, idx]).numpy())
    return np.concatenate(outs)


# --------------------------------------------------------------- metrics
def f1_at(y, p, thr):
    return float(f1_score(y, p >= thr, zero_division=0))


def threshold_candidates(train_scores, train_y):
    """Pooled-across-horizons thresholds from fold-train scores."""
    s, y = train_scores.ravel(), train_y.ravel()
    out = {"fixed_0.5": 0.5}
    for r in (5, 10, 15, 20, 25, 30):
        out[f"alarm_rate_{r}pct"] = float(np.quantile(s, 1 - r / 100))
    out["conformal_alpha0.05"] = float(np.quantile(s[y == 0], 0.95))
    return out


def score_block(y, p, thr):
    return {
        "f1_h1": f1_at(y[:, 0], p[:, 0], thr),
        "f1_mean_horizons": float(np.mean(
            [f1_at(y[:, i], p[:, i], thr) for i in range(4)])),
        "roc_h1": float(roc_auc_score(y[:, 0], p[:, 0])),
        "pr_h1": float(average_precision_score(y[:, 0], p[:, 0])),
        "alarm_rate_h1": float((p[:, 0] >= thr).mean()),
    }


# ------------------------------------------------------------------ lofo
def lofo_run(kind, fold, seed, arrays49, arrays73, variant="base"):
    cache = CACHE / f"{kind}_{variant}_{fold}_seed{seed}.npz"
    if cache.exists():
        print("cache hit", cache.name, flush=True)
        return dict(np.load(cache, allow_pickle=True))
    held_days = FAMILIES[fold]
    train_days = [d for f, ds in FAMILIES.items() if f != fold for d in ds]
    arrays = arrays73 if kind == "wm_v2" else arrays49
    tr, he = windows(arrays, train_days), windows(arrays, held_days)
    mean, std = norm_stats(tr["seq"])
    xtr, xhe = to_tensor(tr["seq"], mean, std), to_tensor(he["seq"], mean, std)
    extra = {}
    t0 = time.time()
    if kind in ("sentinelnet", "gru_host"):
        model = train_classifier(kind, xtr, tr["y"], tr["r"], seed)
    elif kind == "wm_v2":
        model = train_wm_v2(xtr, tr["y20"], tr["r20"], seed, epochs=20)
    elif kind == "v6":
        taus = train_taus(np.nan_to_num((tr["seq"] - mean) / std))
        kw = ({} if variant == "base" else
              {"eread_hidden": 32, "eread_dropout": 0.3})
        model, grad_log = train_v6(xtr, tr["y20"], tr["r20"], seed,
                                   taus, **kw)
        extra["grad_log"] = np.array([json.dumps(grad_log)])
        extra["held_pred_states"] = v6_rollout_states(model, xhe)
        extra["held_scores_zero_eread"] = v6_ablation_scores(
            model, xhe, zero_eread=True)
        extra["held_scores_zero_dyn"] = v6_ablation_scores(
            model, xhe, zero_dyn=True)
        extra["taus"] = np.array([taus[s] for s in range(1, FUT + 1)])
        extra["mean"], extra["std"] = mean, std
    else:
        raise ValueError(kind)
    out = {"train_scores": predict_scores(model, xtr, kind),
           "held_scores": predict_scores(model, xhe, kind),
           "train_y": tr["y"], "held_y": he["y"],
           "held_days": he["days"], "held_onset": he["onset"],
           "runtime": np.array([time.time() - t0]), **extra}
    np.savez_compressed(cache, **out)
    print(kind, variant, fold, seed, "done", round(time.time() - t0, 1),
          "s", flush=True)
    return out


def lofo_summary(runs: dict) -> dict:
    """runs: kind -> fold -> list of run dicts (seeds). Ensemble per fold."""
    summary = {}
    for kind, folds in runs.items():
        per_fold, rule_rows = {}, {}
        for fold, seed_runs in folds.items():
            p_tr = np.mean([r["train_scores"] for r in seed_runs], 0)
            p_he = np.mean([r["held_scores"] for r in seed_runs], 0)
            y_tr, y_he = seed_runs[0]["train_y"], seed_runs[0]["held_y"]
            cands = threshold_candidates(p_tr, y_tr)
            per_fold[fold] = {
                "n_held": int(len(y_he)),
                "prevalence_h1": float(y_he[:, 0].mean()),
                "thresholds": cands,
                "rules": {name: score_block(y_he, p_he, thr)
                          for name, thr in cands.items()},
                "fixed_0.5_per_seed_f1_h1": [
                    f1_at(y_he[:, 0], r["held_scores"][:, 0], 0.5)
                    for r in seed_runs],
            }
            for name in cands:
                rule_rows.setdefault(name, []).append(
                    per_fold[fold]["rules"][name]["f1_h1"])
        rules = {name: {"mean_f1_h1": float(np.mean(v)),
                        "worst_fold_f1_h1": float(np.min(v)),
                        "per_fold_f1_h1": [float(x) for x in v]}
                 for name, v in rule_rows.items()}
        summary[kind] = {"per_fold": per_fold, "rules": rules}
    return summary


def choose_rule(summary: dict, kind: str = "v6") -> str:
    rules = summary[kind]["rules"]
    return max(rules, key=lambda n: (rules[n]["worst_fold_f1_h1"],
                                     rules[n]["mean_f1_h1"]))


def calibration_curve(y, p, bins=10):
    edges = np.linspace(0, 1, bins + 1)
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (p > lo) & (p <= hi) if lo > 0 else (p >= lo) & (p <= hi)
        rows.append({"bin": [float(lo), float(hi)], "n": int(m.sum()),
                     "mean_score": float(p[m].mean()) if m.sum() else None,
                     "positive_rate": float(y[m].mean()) if m.sum() else None})
    return rows


def _lofo_task(task):
    kind, fold, seed, variant = task
    return task, lofo_run(kind, fold, seed, day_arrays49(),
                          day_arrays73(), variant=variant)


def lofo_parallel(tasks):
    import multiprocessing as mp
    with mp.Pool(3) as pool:
        return dict(pool.map(_lofo_task, tasks))


def stage_lofo() -> dict:
    kinds = ["sentinelnet", "gru_host", "wm_v2", "v6"]
    tasks = [(k, f, s, "base") for k in kinds for f in FAMILIES
             for s in LOFO_SEEDS]
    done = lofo_parallel(tasks)
    runs = {k: {f: [done[(k, f, s, "base")] for s in LOFO_SEEDS]
                for f in FAMILIES} for k in kinds}
    summary = lofo_summary(runs)
    result = {"lofo": summary, "chosen_rule_for_v6": choose_rule(summary)}
    v6_mean = summary["v6"]["rules"]["fixed_0.5"]["mean_f1_h1"]
    result["v6_fixed05_mean_f1_h1"] = v6_mean
    # Ablation + calibration (pooled LOFO, fixed 0.5 reference).
    abl = {}
    for name, key in (("zero_eread", "held_scores_zero_eread"),
                      ("zero_dyn", "held_scores_zero_dyn")):
        f1s = []
        for fold in FAMILIES:
            p = np.mean([r[key] for r in runs["v6"][fold]], 0)
            f1s.append(f1_at(runs["v6"][fold][0]["held_y"][:, 0],
                             p[:, 0], 0.5))
        abl[name] = {"per_fold_f1_h1_fixed05": f1s,
                     "mean_f1_h1_fixed05": float(np.mean(f1s))}
    result["v6_ablation"] = abl
    y_pool = np.concatenate([runs["v6"][f][0]["held_y"][:, 0]
                             for f in FAMILIES])
    p_pool = np.concatenate([
        np.mean([r["held_scores"] for r in runs["v6"][f]], 0)[:, 0]
        for f in FAMILIES])
    result["v6_lofo_calibration_h1"] = calibration_curve(y_pool, p_pool)
    # Shrink rule (ADR-0056): one iteration if mean F1 < 0.70.
    if v6_mean < 0.70:
        done_s = lofo_parallel([("v6", f, s, "shrunk")
                                for f in FAMILIES for s in LOFO_SEEDS])
        shrunk = {f: [done_s[("v6", f, s, "shrunk")]
                      for s in LOFO_SEEDS] for f in FAMILIES}
        ssum = lofo_summary({"v6_shrunk": shrunk})["v6_shrunk"]
        result["v6_shrunk"] = ssum
        base_worst = summary["v6"]["rules"]["fixed_0.5"]["worst_fold_f1_h1"]
        shrunk_worst = ssum["rules"]["fixed_0.5"]["worst_fold_f1_h1"]
        result["shrink_decision"] = {
            "base_worst_fold": base_worst, "shrunk_worst_fold": shrunk_worst,
            "keep": "shrunk" if shrunk_worst > base_worst else "base"}
        if shrunk_worst > base_worst:
            summary["v6"] = ssum
            result["chosen_rule_for_v6"] = choose_rule(summary)
    else:
        result["shrink_decision"] = {"keep": "base",
                                     "reason": "mean F1 >= 0.70"}
    (CACHE / "lofo_result.json").write_text(json.dumps(result, indent=1))
    print(json.dumps({k: {r: round(v["mean_f1_h1"], 3)
                           for r, v in summary[k]["rules"].items()
                           if r in ("fixed_0.5", result["chosen_rule_for_v6"])}
                      for k in summary}, indent=1))
    print("chosen rule:", result["chosen_rule_for_v6"],
          "shrink:", result["shrink_decision"])
    return result


# ----------------------------------------------------------------- final
def dynamics_controls_final(pred_states, test_win, train_win, mean, std):
    """ADR-0055 controls, taus/damped from train only (ADR-0056)."""
    tr_norm = np.nan_to_num((train_win["seq"] - mean) / std)
    te_norm = np.nan_to_num((test_win["seq"] - mean) / std)
    taus = train_taus(tr_norm)
    damped = train_damped_k(tr_norm, taus)
    idx = list(COMPACT_IDX)
    last_tr = tr_norm[:, HIST - 1][:, idx]
    last_te = te_norm[:, HIST - 1][:, idx]
    minutes_tr = window_target_minutes("train")
    minutes_te = window_target_minutes("test")
    per_step = {}
    for step in HORIZON_STEPS:
        i = step - 1
        actual = te_norm[:, HIST - 1 + step][:, idx]
        actual_tr = tr_norm[:, HIST - 1 + step][:, idx]
        w = ridge_fit(last_tr, actual_tr)
        means, _ = tod_means(actual_tr, tod_bin(minutes_tr[step]), 48)
        preds = {
            "world_model_v6": pred_states[:, i],
            "persistence": last_te,
            "damped_persistence": last_te * (1 - damped[step]),
            "train_mean": np.zeros_like(last_te),
            "time_of_day": means[tod_bin(minutes_te[step])],
            "ridge_ar": ridge_predict(w, last_te),
        }
        per_step[f"step_{step}"] = subset_maes(
            preds, actual, last_te, taus[step])
        per_step[f"step_{step}"]["damped_k_train"] = damped[step]
    controls = ["persistence", "damped_persistence", "train_mean",
                "time_of_day", "ridge_ar"]
    losses = []
    for step in (1, 2, 4):
        preds = per_step[f"step_{step}"]["predictors"]
        for c in controls:
            if not preds["world_model_v6"]["transition_mae"] < \
                    preds[c]["transition_mae"]:
                losses.append({"step": step, "control": c})
    return {"per_step": per_step, "taus_train": {str(k): v for k, v in
                                                 taus.items()},
            "dynamics_pass": not losses, "losses": losses}


def _final_seed(task):
    seed, variant = task
    kw = ({} if variant == "base" else
          {"eread_hidden": 32, "eread_dropout": 0.3})
    arrays49 = day_arrays49()
    train_days = [d for ds in FAMILIES.values() for d in ds]
    tr = windows(arrays49, train_days)
    va = windows(arrays49, prog.DAYS["val"])
    te = windows(arrays49, prog.DAYS["test"])
    mean, std = norm_stats(tr["seq"])
    xtr = to_tensor(tr["seq"], mean, std)
    xva, xte = to_tensor(va["seq"], mean, std), to_tensor(te["seq"], mean, std)
    taus = train_taus(np.nan_to_num((tr["seq"] - mean) / std))
    models_dir = ROOT / "models/world_model_v6"
    models_dir.mkdir(parents=True, exist_ok=True)
    cache = CACHE / f"final_{variant}_seed{seed}.npz"
    ckpt = models_dir / f"seed_{seed}.pt"
    if cache.exists() and ckpt.exists():
        print("cache hit", cache.name, flush=True)
        return seed
    model, grad_log = train_v6(xtr, tr["y20"], tr["r20"], seed, taus, **kw)
    torch.save(model.state_dict(), ckpt)
    d = {"train_scores": predict_scores(model, xtr, "v6"),
         "val_scores": predict_scores(model, xva, "v6"),
         "test_scores": predict_scores(model, xte, "v6"),
         "test_pred_states": v6_rollout_states(model, xte),
         "grad_log": np.array([json.dumps(grad_log)])}
    np.savez_compressed(cache, **d)
    print("final seed", seed, "done", flush=True)
    return seed


def stage_final() -> dict:
    lofo = json.loads((CACHE / "lofo_result.json").read_text())
    rule = lofo["chosen_rule_for_v6"]
    variant = lofo["shrink_decision"]["keep"]
    kw = ({} if variant == "base" else
          {"eread_hidden": 32, "eread_dropout": 0.3})
    arrays49 = day_arrays49()
    train_days = [d for ds in FAMILIES.values() for d in ds]
    tr = windows(arrays49, train_days)
    va = windows(arrays49, prog.DAYS["val"])   # sanity print only
    te = windows(arrays49, prog.DAYS["test"])
    mean, std = norm_stats(tr["seq"])
    xtr = to_tensor(tr["seq"], mean, std)
    xva, xte = to_tensor(va["seq"], mean, std), to_tensor(te["seq"], mean, std)
    taus = train_taus(np.nan_to_num((tr["seq"] - mean) / std))
    models_dir = ROOT / "models/world_model_v6"
    models_dir.mkdir(parents=True, exist_ok=True)
    train_scores, test_scores, pred_states, grad_logs = [], [], [], []
    import multiprocessing as mp
    with mp.Pool(3) as pool:
        pool.map(_final_seed, [(seed, variant) for seed in prog.SEEDS])
    for seed in prog.SEEDS:
        cache = CACHE / f"final_{variant}_seed{seed}.npz"
        ckpt = models_dir / f"seed_{seed}.pt"
        if cache.exists() and ckpt.exists():
            d = dict(np.load(cache, allow_pickle=True))
            print("cache hit", cache.name, flush=True)
        else:
            model, grad_log = train_v6(xtr, tr["y20"], tr["r20"], seed,
                                       taus, **kw)
            torch.save(model.state_dict(), ckpt)
            d = {"train_scores": predict_scores(model, xtr, "v6"),
                 "val_scores": predict_scores(model, xva, "v6"),
                 "test_scores": predict_scores(model, xte, "v6"),
                 "test_pred_states": v6_rollout_states(model, xte),
                 "grad_log": np.array([json.dumps(grad_log)])}
            np.savez_compressed(cache, **d)
            print("final seed", seed, "done", flush=True)
        train_scores.append(d["train_scores"])
        test_scores.append(d["test_scores"])
        pred_states.append(d["test_pred_states"])
        grad_logs.append(json.loads(str(d["grad_log"][0])))
    p_tr = np.mean(train_scores, 0)
    p_te = np.mean(test_scores, 0)
    pred = np.mean(pred_states, 0)
    thr = threshold_candidates(p_tr, tr["y"])[rule]
    y = te["y"]
    # Episodes/onsets at h1, merged + raw (ADR-0053 convention).
    alert = (p_te[:, 0] >= thr).astype(int)
    merged, false_m = merged_episodes(alert, y[:, 0])
    from scripts.benchmark_multiseed import alert_episodes
    raw, false_r = alert_episodes(alert, y[:, 0])
    onsets = int(((alert == 1) & (te["onset"] == 1)).sum())
    per_day = {}
    for day in prog.DAYS["test"]:
        m = te["days"] == day
        per_day[day] = {"f1_h1": f1_at(y[m, 0], p_te[m, 0], thr),
                        "n": int(m.sum()),
                        "prevalence_h1": float(y[m, 0].mean())}
    quiet_days = prog.DAYS["test"][:2]
    qm = np.isin(te["days"], quiet_days)
    # Day-level bootstrap CI: candidate F1 and candidate - blend.
    blend_cache = np.load(ROOT / "data/ensemble_blend_cache.npz")
    blend = np.mean([blend_cache["gru_host_full_coverage_pt"],
                     blend_cache["sentinelnet_full_coverage_pt"],
                     blend_cache["world_model_v5_pt"]], 0)
    rng = np.random.default_rng(42)
    days = prog.DAYS["test"]
    boot_f1, boot_diff = [], []
    for _ in range(10_000):
        pick = rng.choice(days, size=3, replace=True)
        m = np.concatenate([np.where(te["days"] == d)[0] for d in pick])
        boot_f1.append(f1_at(y[m, 0], p_te[m, 0], thr))
        boot_diff.append(boot_f1[-1] - f1_at(y[m, 0], blend[m, 0], 0.5))
    ci = lambda a: [float(np.quantile(a, 0.025)),
                    float(np.quantile(a, 0.975))]  # noqa: E731
    result = {
        "variant": variant, "threshold_rule": rule, "threshold": thr,
        "test": {
            **score_block(y, p_te, thr),
            "per_day": per_day,
            "quiet_f1_h1": f1_at(y[qm, 0], p_te[qm, 0], thr),
            "episodes_merged": merged, "episodes_merged_false": false_m,
            "episodes_raw": int(raw), "episodes_raw_false": int(false_r),
            "onsets": onsets, "onsets_total": int(te["onset"].sum()),
            "per_seed_f1_h1": [f1_at(y[:, 0], s[:, 0], thr)
                               for s in test_scores],
        },
        "bootstrap_day_ci_f1_h1": ci(boot_f1),
        "bootstrap_day_ci_diff_vs_blend": ci(boot_diff),
        "blend_f1_h1_fixed05": f1_at(y[:, 0], blend[:, 0], 0.5),
        "dynamics": dynamics_controls_final(pred, te, tr, mean, std),
        "grad_log_last_epoch": [g[-1] for g in grad_logs],
        "val_sanity_f1_h1_at_threshold": None,
    }
    print(json.dumps(result["test"], indent=1))
    print("dynamics_pass", result["dynamics"]["dynamics_pass"],
          result["dynamics"]["losses"])
    (CACHE / "final_result.json").write_text(json.dumps(result, indent=1))
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["lofo", "final", "report"],
                    required=True)
    args = ap.parse_args()
    t0 = time.time()
    if args.stage == "lofo":
        stage_lofo()
    elif args.stage == "final":
        stage_final()
    else:
        lofo = json.loads((CACHE / "lofo_result.json").read_text())
        final = json.loads((CACHE / "final_result.json").read_text())
        t = final["test"]
        report = {
            "adr": "0056 predeclared / 0057 results",
            "decision_rows": [{
                "model": "world_model_v6_detached_lofo",
                "f1": t["f1_mean_horizons"], "roc": t["roc_h1"],
                "val_roc": 0.0, "quiet": t["quiet_f1_h1"],
                "onsets": f"{t['onsets']}/{t['onsets_total']}",
                "ece": 0.0, "episodes": t["episodes_merged"],
                "dynamics_pass": final["dynamics"]["dynamics_pass"],
                "threshold_rule": final["threshold_rule"],
                "lofo_mean_f1_h1_fixed05":
                    lofo["v6_fixed05_mean_f1_h1"],
            }],
            "protocol": "LOFO selection inside train; validation "
                        "selects nothing; train-only threshold rule; "
                        "detached latent injection v6; single final "
                        "test run (test historically spent, ~69 prior "
                        "configurations, winner scores optimistic)",
            "lofo": lofo, "final": final,
            "runtime_seconds": time.time() - t0,
        }
        out = ROOT / "reports/lofo_detached_v6.json"
        out.write_text(json.dumps(report, indent=1))
        print("wrote", out)


if __name__ == "__main__":
    main()
