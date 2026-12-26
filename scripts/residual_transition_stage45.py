"""Stages 4+5 (ADR-0081 predeclared): ridge-anchored residual transition
model + generated-state risk. Dev exploratory only: train 14/15/16/20/21
Feb, validation 22/23 Feb; exposed test days hard-refused, never loaded.
Champion sentinelnet-ens5-v1 untouched, no promotion. Packet/C part is a
covered-surface exploratory diagnostic only (ADR-0080 not reopened).

Checkpointed/resumable per variant/seed under data/residual_stage45_cache/.
Foreground. Outputs reports/residual_stage45.json.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.dynamics_controls import ridge_fit, ridge_predict  # noqa: E402
from scripts.probabilistic_gru_train import day_arrays, load_config, windows  # noqa: E402
from src.pipeline.probabilistic_gru import FEATURES, GROUP_IDX  # noqa: E402
from src.pipeline.residual_transition import (  # noqa: E402
    ResidualTransition, assert_no_forbidden, mixture_nll)
from src.pipeline.world_model_v3 import COMPACT_IDX  # noqa: E402

CACHE = ROOT / "data/residual_stage45_cache"
REPORT = ROOT / "reports/residual_stage45.json"
SEEDS = (42, 1, 7, 123, 2024)
STEPS = (1, 2, 4, 10)
HSEC = (30, 60, 120, 300)
COMPACT = list(COMPACT_IDX)
COVERED_TRAIN = ["Wednesday-14-02-2018", "Thursday-15-02-2018",
                 "Friday-16-02-2018"]
VAL_DAYS = ["Thursday-22-02-2018", "Friday-23-02-2018"]
VARIANTS = {  # ADR-0081 frozen variant set
    "V1_det_1step": dict(hurdle=False, probabilistic=False, rollout=False),
    "V2_det_rollout": dict(hurdle=False, probabilistic=False, rollout=True),
    "V3_det_hurdle": dict(hurdle=True, probabilistic=False, rollout=True),
    "V4_prob_hurdle": dict(hurdle=True, probabilistic=True, rollout=True),
}
EPOCHS, BATCH, LR, WD, SHRINK = 40, 256, 1e-3, 1e-4, 1e-3
torch.set_num_threads(2)


# ------------------------------------------------------------------- data --
def load_all():
    cfg = load_config()
    assert_no_forbidden(cfg["data"]["train_days"] + cfg["data"]["val_days"])
    arrays = day_arrays(cfg)
    train = windows(arrays, cfg, "train")
    val = windows(arrays, cfg, "val")
    # probGRU-identical standardisation: all train-day states, unclipped
    # evaluation space (diagnose-fix after smoke: window-weighted clipped
    # stats did not reproduce ridge val 0.405). Model inputs/targets are
    # clipped inside encode/loss only.
    raw = np.concatenate([arrays[d]["X"] for d in cfg["data"]["train_days"]]
                         ).astype(np.float64)
    mean, std = raw.mean(0), raw.std(0)
    std = np.where(std < 1e-6, 1.0, std)
    for d in (train, val):
        d["seq_std"] = ((d["seq"].astype(np.float64) - mean)
                        / std).astype(np.float32)
    return cfg, arrays, train, val, mean, std


def fit_anchors(train):
    """Direct per-step ridge (compact-fit + full) and one-step anchor."""
    last = train["seq_std"][:, 9].astype(np.float64)
    direct, tau = {}, {}
    for step in range(1, 11):
        fut = train["seq_std"][:, 9 + step].astype(np.float64)
        delta = np.abs(fut[:, COMPACT] - last[:, COMPACT]).mean(1)
        tau[step] = float(np.quantile(delta, 0.75))  # train-only
        direct[step] = {
            "full": ridge_fit(last, fut),
            "compact": ridge_fit(last[:, COMPACT], fut[:, COMPACT]),
        }
    sigma0 = np.clip(np.std(
        train["seq_std"][:, 10].astype(np.float64) - last, 0), 0.05, 1.0)
    return direct, tau, sigma0.astype(np.float32)


def direct_pred(direct, data, step):
    last = data["seq_std"][:, 9].astype(np.float64)
    pred = ridge_predict(direct[step]["full"], last)
    pred[:, COMPACT] = ridge_predict(direct[step]["compact"],
                                     last[:, COMPACT])
    return pred


def iterated_pred(anchor_w, data, steps=10):
    cur = data["seq_std"][:, 9].astype(np.float64)
    out = []
    for _ in range(steps):
        cur = np.clip(ridge_predict(anchor_w, cur), -8, 8)
        out.append(cur.copy())
    return np.stack(out, 1)  # (N,10,48)


# ----------------------------------------------------------------- train --
def train_variant(name, seed, train, anchor_w, sigma0, epochs=EPOCHS):
    spec = VARIANTS[name]
    cache = CACHE / f"{name}_seed{seed}_e{epochs}.pt"
    if cache.exists():
        print(f"  {name} seed{seed}: cache hit", flush=True)
        return cache
    CACHE.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = ResidualTransition(hurdle=spec["hurdle"],
                               probabilistic=spec["probabilistic"],
                               sigma0=torch.tensor(sigma0))
    anchor_t = torch.tensor(anchor_w, dtype=torch.float32)
    seq = torch.tensor(train["seq_std"])
    masks = torch.tensor(train["masks"][:, :10].astype(np.float32))
    hist_all, fut_all = seq[:, :10], seq[:, 10:]
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    n = len(seq)
    t0 = time.time()
    for ep in range(epochs):
        perm = torch.randperm(n)
        model.train()
        tot = 0.0
        for i in range(0, n, BATCH):
            idx = perm[i:i + BATCH]
            hist, mk = hist_all[idx], masks[idx]
            fut = fut_all[idx].clamp(-8, 8)
            opt.zero_grad()
            if spec["rollout"]:
                # free-running steps 1..4, loss at 1/2/4 (w 1/.5/.5),
                # generated feedback stop-gradient (ADR-0081)
                cur_h, cur_m = hist, mk
                loss = 0.0
                for k in range(1, 5):
                    out = model.step(cur_h, cur_m, anchor_t)
                    if k in (1, 2, 4):
                        w = 1.0 if k == 1 else 0.5
                        if spec["probabilistic"]:
                            loss = loss + w * mixture_nll(
                                out, fut[:, k - 1], model.sigma0)
                        else:
                            loss = loss + w * F.smooth_l1_loss(
                                out["mean"], fut[:, k - 1])
                        if spec["hurdle"]:
                            loss = loss + SHRINK * (
                                out["gate"].unsqueeze(-1)
                                * out["residual"]).pow(2).mean()
                    feed = out["mean"].detach().clamp(-8, 8)
                    cur_h = torch.cat([cur_h[:, 1:], feed.unsqueeze(1)], 1)
                    cur_m = torch.cat([cur_m[:, 1:], cur_m[:, -1:]], 1)
            else:
                out = model.step(hist, mk, anchor_t)
                loss = F.smooth_l1_loss(out["mean"], fut[:, 0])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += float(loss) * len(idx)
        sched.step()
        if ep % 10 == 9 or ep == 0:
            print(f"  {name} seed{seed} ep{ep + 1} loss {tot / n:.4f} "
                  f"({time.time() - t0:.0f}s)", flush=True)
    torch.save({"state_dict": model.state_dict(), "variant": name,
                "seed": seed, "epochs": epochs}, cache)
    print(f"  {name} seed{seed}: done {time.time() - t0:.0f}s", flush=True)
    return cache


def load_model(name, seed, sigma0, epochs=EPOCHS):
    spec = VARIANTS[name]
    model = ResidualTransition(hurdle=spec["hurdle"],
                               probabilistic=spec["probabilistic"],
                               sigma0=torch.tensor(sigma0))
    ckpt = torch.load(CACHE / f"{name}_seed{seed}_e{epochs}.pt",
                      weights_only=True)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model


@torch.no_grad()
def rollout_np(model, data, anchor_w, sample=False, seed=0):
    anchor_t = torch.tensor(anchor_w, dtype=torch.float32)
    hist = torch.tensor(data["seq_std"][:, :10])
    masks = torch.tensor(data["masks"][:, :10].astype(np.float32))
    gen = torch.Generator().manual_seed(seed)
    outs = []
    for i in range(0, len(hist), 512):
        outs.append(model.rollout(hist[i:i + 512], masks[i:i + 512],
                                  anchor_t, steps=10, sample=sample,
                                  generator=gen))
    merged = {}
    for k in outs[0]:
        merged[k] = torch.cat([o[k] for o in outs]).numpy()
    return merged


# ---------------------------------------------------------------- metrics --
def dyn_block(pred, data, tau, days_mask=None):
    """pred (N,10,48) standardised. Per-step overall/transition/quiet
    MAE+RMSE, compact-23 and full-48; per-group compact/full MAE."""
    fut = data["seq_std"][:, 10:].astype(np.float64)
    last = data["seq_std"][:, 9].astype(np.float64)
    if days_mask is not None:
        pred, fut, last = pred[days_mask], fut[days_mask], last[days_mask]
    groups = {g: GROUP_IDX[g] for g in "ABCD"}
    groups["aggregate"] = list(range(24))
    groups["host"] = list(range(24, 48))
    out = {}
    for step in STEPS:
        p, a = pred[:, step - 1], fut[:, step - 1]
        delta = np.abs(a[:, COMPACT] - last[:, COMPACT]).mean(1)
        trans = delta > tau[step]
        row = {"tau_train_q75": tau[step], "transition_n": int(trans.sum()),
               "quiet_n": int((~trans).sum())}
        for surf, idx in (("compact23", COMPACT), ("full48", list(range(48)))):
            err = np.abs(p[:, idx] - a[:, idx])
            row[surf] = {
                "overall_mae": float(err.mean()),
                "overall_rmse": float(np.sqrt(((p[:, idx] - a[:, idx]) ** 2).mean())),
                "transition_mae": float(err[trans].mean()),
                "quiet_mae": float(err[~trans].mean()),
            }
        row["per_group_mae"] = {
            g: float(np.abs(p[:, idx] - a[:, idx]).mean())
            for g, idx in groups.items()}
        out[f"step{step}"] = row
    out["transition_compact_mae_mean_steps124"] = float(np.mean(
        [out[f"step{s}"]["compact23"]["transition_mae"] for s in (1, 2, 4)]))
    out["quiet_compact_mae_mean_steps124"] = float(np.mean(
        [out[f"step{s}"]["compact23"]["quiet_mae"] for s in (1, 2, 4)]))
    out["overall_compact_mae_mean_steps124"] = float(np.mean(
        [out[f"step{s}"]["compact23"]["overall_mae"] for s in (1, 2, 4)]))
    out["error_growth_step10_over_step1"] = float(
        out["step10"]["compact23"]["overall_mae"]
        / out["step1"]["compact23"]["overall_mae"])
    return out


def day_cluster_ci_rel(day_pairs, draws=10000, seed=42):
    """Relative improvement CI resampling days; day_pairs: day ->
    (baseline_mae, model_mae). Degenerate at 2 days, labelled by caller."""
    days = sorted(day_pairs)
    base = np.array([day_pairs[d][0] for d in days])
    mod = np.array([day_pairs[d][1] for d in days])
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(days), size=(draws, len(days)))
    rel = (base[idx].mean(1) - mod[idx].mean(1)) / base[idx].mean(1)
    return [float(np.quantile(rel, 0.025)), float(np.quantile(rel, 0.975))]


def risk_row(y, p):
    from sklearn.metrics import average_precision_score, roc_auc_score
    y, p = np.asarray(y, float), np.asarray(p, float)
    pred, pos, neg = p >= 0.5, y > 0, y == 0
    tp, fp = float((pred & pos).sum()), float((pred & neg).sum())
    fn, tn = float((~pred & pos).sum()), float((~pred & neg).sum())
    bins = np.clip((p * 10).astype(int), 0, 9)
    ece = sum((bins == b).mean() * abs(p[bins == b].mean() - y[bins == b].mean())
              for b in range(10) if (bins == b).any())
    both = pos.any() and neg.any()
    return {
        "n": int(len(y)), "prevalence": float(y.mean()),
        "pr_auc": float(average_precision_score(y, p)) if both else None,
        "roc_auc": float(roc_auc_score(y, p)) if both else None,
        "precision_at_0p5": float(tp / (tp + fp)) if tp + fp else None,
        "recall_at_0p5": float(tp / (tp + fn)) if tp + fn else None,
        "f1_at_0p5": float(2 * tp / (2 * tp + fp + fn)) if 2 * tp + fp + fn else None,
        "fpr_at_0p5": float(fp / (fp + tn)) if fp + tn else None,
        "false_alarms_per_benign_hour_at_0p5":
            float(fp / max((fp + tn) * 30 / 3600, 1e-9)),
        "alarm_rate_at_0p5": float(pred.mean()),
        "brier": float(np.mean((p - y) ** 2)), "ece_10bin": float(ece),
    }


def risk_block(y, scores, days):
    """y,scores (N,4). Pooled + per-day + per-horizon; family=web (val)."""
    per_h = {f"{sec}s": risk_row(y[:, j], scores[:, j])
             for j, sec in enumerate(HSEC)}
    per_day = {}
    for d in sorted(set(days)):
        m = days == d
        per_day[d] = {
            "pr_auc_mean_horizons": float(np.mean(
                [risk_row(y[m, j], scores[m, j])["pr_auc"] for j in range(4)])),
            "per_horizon": {f"{sec}s": risk_row(y[m, j], scores[m, j])
                            for j, sec in enumerate(HSEC)},
        }
    return {
        "pr_auc_mean_horizons": float(np.mean(
            [per_h[f"{s}s"]["pr_auc"] for s in HSEC])),
        "per_horizon": per_h, "per_day": per_day,
        "family": "web (both validation days; no other family in val)",
    }


# ---------------------------------------------------------------- stage 5 --
def traj_features(gen, gate, residual_norm, last):
    """Per-horizon trajectory features from generated rollout.
    gen (N,10,48), gate (N,10), residual_norm (N,10), last (N,48).
    Returns dict horizon_step -> (N,57): gen48 + delta group norms(6)
    + residual_norm + gate + compact delta norm."""
    groups = [GROUP_IDX[g] for g in "ABCD"] + [list(range(24)),
                                                list(range(24, 48))]
    out = {}
    for step in STEPS:
        g = gen[:, step - 1]
        delta = g - last
        norms = np.column_stack(
            [np.abs(delta[:, idx]).mean(1) for idx in groups])
        out[step] = np.column_stack([
            g, norms, residual_norm[:, step - 1], gate[:, step - 1],
            np.abs(delta[:, COMPACT]).mean(1)])
    return out


def flat490(data):
    hist = data["seq"][:, :10].astype(np.float64)
    mask = data["masks"][:, :10][:, :, None].astype(np.float64)
    return np.concatenate([hist, mask], 2).reshape(len(hist), -1)


def lr490_scores(train, val, label="sustained"):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    sc = StandardScaler().fit(flat490(train))
    xtr, xva = sc.transform(flat490(train)), sc.transform(flat490(val))
    scores = np.zeros((len(xva), 4))
    for j in range(4):
        clf = LogisticRegression(C=1.0, solver="lbfgs",
                                 class_weight="balanced", max_iter=1000,
                                 random_state=42)
        clf.fit(xtr, train[label][:, j].astype(int))
        scores[:, j] = clf.predict_proba(xva)[:, 1]
    return scores


_ELASTIC = {}


def _elastic_init(X, y, days):
    _ELASTIC.update(X=X, y=y, days=days)


def _elastic_task(task):
    """One LODO fold/horizon/C saga fit; exact Stage 2 recipe.
    Parallelised + checkpointed after diagnose: cold saga fits take
    10-40 s each (max_iter=1500 epochs, weak-reg C hits the cap),
    104 fits serially ~50 min. Parallel execution changes no result."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import average_precision_score
    from sklearn.preprocessing import StandardScaler
    C, hold, j = task
    X, y, days = _ELASTIC["X"], _ELASTIC["y"], _ELASTIC["days"]
    mtr, mho = days != hold, days == hold
    sc = StandardScaler().fit(X[mtr])
    clf = LogisticRegression(solver="saga", l1_ratio=0.5, alpha=1.0 / C,
                             max_iter=1500, class_weight="balanced",
                             random_state=42)
    clf.fit(sc.transform(X[mtr]), y[mtr, j].astype(int))
    pr = average_precision_score(
        y[mho, j], clf.predict_proba(sc.transform(X[mho]))[:, 1])
    return (C, hold, j, float(pr), int(clf.n_iter_[0]))


def elastic_a_scores(train, val):
    """ADR-0080 hygiene baseline: saga elastic l1_ratio=0.5, C by
    leave-one-train-day-out CV (never validation), Stage 2 recipe."""
    import multiprocessing as mp
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    X, y, days = flat490(train), train["sustained"], train["days"]
    uniq = sorted(set(days))
    cache_path = CACHE / "elastic_lodo.json"
    CACHE.mkdir(parents=True, exist_ok=True)
    cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}
    tasks = [(C, hold, j) for C in (0.01, 0.03, 0.1, 0.3, 1.0)
             for hold in uniq for j in range(4)
             if f"{C}|{hold}|{j}" not in cache]
    if tasks:
        print(f"  elastic-A LODO: {len(tasks)} fits "
              f"({len(cache)} cached)", flush=True)
        with mp.Pool(2, initializer=_elastic_init,
                     initargs=(X, y, days)) as pool:
            for C, hold, j, pr, n_iter in pool.imap_unordered(
                    _elastic_task, tasks):
                cache[f"{C}|{hold}|{j}"] = {"pr_auc": pr, "n_iter": n_iter}
                cache_path.write_text(json.dumps(cache))
                print(f"  elastic C={C} hold={hold} h{j} pr={pr:.4f} "
                      f"iter={n_iter} ({len(cache)}/100)", flush=True)
    cv = {}
    for C in (0.01, 0.03, 0.1, 0.3, 1.0):
        fold = [float(np.mean([cache[f"{C}|{hold}|{j}"]["pr_auc"]
                                for j in range(4)])) for hold in uniq]
        cv[str(C)] = {"lodo_pr_auc_per_fold": fold,
                      "lodo_pr_auc_mean": float(np.mean(fold))}
        print(f"  elastic-A C={C} LODO {cv[str(C)]['lodo_pr_auc_mean']:.4f}",
              flush=True)
    best_C = float(max(cv, key=lambda c: cv[c]["lodo_pr_auc_mean"]))
    sc = StandardScaler().fit(X)
    scores, nnz = np.zeros((len(val["days"]), 4)), []
    for j in range(4):
        clf = LogisticRegression(solver="saga", l1_ratio=0.5,
                                 alpha=1.0 / best_C, max_iter=1500,
                                 class_weight="balanced", random_state=42)
        clf.fit(sc.transform(X), y[:, j].astype(int))
        scores[:, j] = clf.predict_proba(
            sc.transform(flat490(val)))[:, 1]
        nnz.append(int((np.abs(clf.coef_) > 1e-8).sum()))
    return scores, {"lodo_cv": cv, "chosen_C": best_C, "nnz_per_horizon": nnz}


def hybrid_scores(train, val, traj_tr, traj_va):
    """Baseline-plus-world-model: LR on 490 + 57 trajectory features."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    scores = np.zeros((len(val["days"]), 4))
    for j, step in enumerate(STEPS):
        xtr = np.hstack([flat490(train), traj_tr[step]])
        xva = np.hstack([flat490(val), traj_va[step]])
        sc = StandardScaler().fit(xtr)
        clf = LogisticRegression(C=1.0, solver="lbfgs",
                                 class_weight="balanced", max_iter=1000,
                                 random_state=42)
        clf.fit(sc.transform(xtr), train["sustained"][:, j].astype(int))
        scores[:, j] = clf.predict_proba(sc.transform(xva))[:, 1]
    return scores


class Readout(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(4, 8)
        self.net = nn.Sequential(nn.Linear(48 + 48 + 8 + 8, 128), nn.ReLU(),
                                 nn.Dropout(0.1), nn.Linear(128, 64),
                                 nn.ReLU(), nn.Linear(64, 1))

    def forward(self, feats, horizon_idx):
        return self.net(torch.cat([feats, self.emb(horizon_idx)], 1)).squeeze(-1)


def readout_feats(gen, gate, residual_norm, last):
    """(N,4,104): gen48 + delta48 + [resid_norm, gate, group norms 6]."""
    groups = [GROUP_IDX[g] for g in "ABCD"] + [list(range(24)),
                                                list(range(24, 48))]
    rows = []
    for step in STEPS:
        g, delta = gen[:, step - 1], gen[:, step - 1] - last
        norms = np.column_stack(
            [np.abs(delta[:, idx]).mean(1) for idx in groups])
        rows.append(np.column_stack([g, delta, residual_norm[:, step - 1],
                                     gate[:, step - 1], norms]))
    return np.stack(rows, 1).astype(np.float32)


def train_readout(seed, feats_tr, y_tr, feats_va, epochs=20):
    torch.manual_seed(seed)
    mu, sd = feats_tr.mean((0, 1)), feats_tr.std((0, 1)) + 1e-6
    ztr = torch.tensor((feats_tr - mu) / sd)
    zva = torch.tensor((feats_va - mu) / sd)
    y = torch.tensor(y_tr.astype(np.float32))
    model = Readout()
    pos = y.mean(0).clamp(0.01, 0.99)
    pos_w = ((1 - pos) / pos)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    n = len(ztr)
    # flatten window x horizon
    f_flat = ztr.reshape(n * 4, -1)
    y_flat = y.reshape(n * 4)
    h_flat = torch.arange(4).repeat(n)
    w_flat = pos_w[h_flat]
    for _ in range(epochs):
        perm = torch.randperm(n * 4)
        model.train()
        for i in range(0, n * 4, 512):
            idx = perm[i:i + 512]
            opt.zero_grad()
            logits = model(f_flat[idx], h_flat[idx])
            loss = F.binary_cross_entropy_with_logits(
                logits, y_flat[idx], pos_weight=w_flat[idx])
            loss.backward()
            opt.step()
    model.eval()
    with torch.no_grad():
        scores = torch.sigmoid(model(
            zva.reshape(-1, zva.shape[-1]),
            torch.arange(4).repeat(len(zva)))).numpy().reshape(len(zva), 4)
    return scores


# ------------------------------------------------------- packet diagnostic --
def packet_diagnostic(arrays, mean, std, tau):
    """Covered-surface exploratory diagnostic (ADR-0081): linear ridge
    residual regression from packet24 / C-pooled to direct-ridge compact
    residual. Cannot reopen packet stream (ADR-0080)."""
    assert_no_forbidden(COVERED_TRAIN + VAL_DAYS)
    z = np.load(ROOT / "data/packet_stage2_cd.npz")

    def windows_for(days):
        seqs, pkts, cs, dys = [], [], [], []
        for d in days:
            a = arrays[d]
            n = len(a["X"]) - 20 + 1
            win = np.lib.stride_tricks.sliding_window_view(
                a["X"], (20, 48))[:, 0]
            seqs.append(np.ascontiguousarray(win[:n]).astype(np.float64))
            pkt = np.load(ROOT / f"data/packet_features_full/"
                          f"{d}_packet_features.npy").astype(np.float64)
            assert len(pkt) == len(a["X"])
            pwin = np.lib.stride_tricks.sliding_window_view(
                pkt, (10, 24))[:, 0][:n]
            pkts.append(np.column_stack([pwin[:, -1], pwin.mean(1)]))
            c = z[f"C_{d}"]  # (states,6,24) ~1% sampled-host coverage
            assert len(c) == len(a["X"])
            cpool = np.hstack([c.mean(1), c.max(1)])  # (states,48)
            cwin = np.lib.stride_tricks.sliding_window_view(
                cpool, (10, 48))[:, 0][:n]
            cs.append(np.column_stack([cwin[:, -1], cwin.mean(1)]))
            dys += [d] * n
        seq = np.concatenate(seqs)
        seq_std = (seq - mean) / std
        return {"seq_std": seq_std, "packet": np.concatenate(pkts),
                "c_pooled": np.concatenate(cs), "days": np.array(dys)}

    tr, va = windows_for(COVERED_TRAIN), windows_for(VAL_DAYS)
    last_tr, last_va = tr["seq_std"][:, 9], va["seq_std"][:, 9]
    arms = {"packet24": lambda d: d["packet"],
            "c_pooled": lambda d: d["c_pooled"],
            "packet_plus_c": lambda d: np.hstack([d["packet"],
                                                  d["c_pooled"]])}
    out = {"surface": "covered train 14/15/16 Feb, val 22/23 Feb; "
                      "exploratory diagnostic only, ADR-0080 stands",
           "arms": {}}
    for arm, feat in arms.items():
        ftr, fva = feat(tr), feat(va)
        mu, sd = ftr.mean(0), ftr.std(0) + 1e-9
        ztr = np.hstack([np.ones((len(ftr), 1)), (ftr - mu) / sd])
        zva = np.hstack([np.ones((len(fva), 1)), (fva - mu) / sd])
        per_step, anchor_mae, arm_mae = {}, [], []
        for step in (1, 2, 4):
            w_anchor = ridge_fit(last_tr[:, COMPACT],
                                 tr["seq_std"][:, 9 + step][:, COMPACT])
            resid_tr = tr["seq_std"][:, 9 + step][:, COMPACT] \
                - ridge_predict(w_anchor, last_tr[:, COMPACT])
            # ridge alpha=10 fixed, intercept unpenalised
            pen = 10.0 * np.eye(ztr.shape[1])
            pen[0, 0] = 0.0
            w = np.linalg.solve(ztr.T @ ztr + pen, ztr.T @ resid_tr)
            pred_va = ridge_predict(w_anchor, last_va[:, COMPACT]) + zva @ w
            actual = va["seq_std"][:, 9 + step][:, COMPACT]
            delta = np.abs(actual - last_va[:, COMPACT]).mean(1)
            trans = delta > tau[step]
            a_mae = float(np.abs(ridge_predict(w_anchor,
                                               last_va[:, COMPACT])[trans]
                                 - actual[trans]).mean())
            m_mae = float(np.abs(pred_va[trans] - actual[trans]).mean())
            anchor_mae.append(a_mae)
            arm_mae.append(m_mae)
            per_day = {}
            for d in VAL_DAYS:
                m = (va["days"] == d) & trans
                per_day[d] = {
                    "anchor_transition_mae": float(np.abs(
                        ridge_predict(w_anchor, last_va[:, COMPACT])[m]
                        - actual[m]).mean()),
                    "arm_transition_mae": float(
                        np.abs(pred_va[m] - actual[m]).mean())}
            per_step[f"step{step}"] = {
                "anchor_transition_mae": a_mae, "arm_transition_mae": m_mae,
                "rel_improvement": float((a_mae - m_mae) / a_mae),
                "per_day": per_day}
        out["arms"][arm] = {
            "per_step": per_step,
            "transition_mae_mean_steps124_anchor": float(np.mean(anchor_mae)),
            "transition_mae_mean_steps124_arm": float(np.mean(arm_mae)),
            "rel_improvement_mean_steps124": float(
                (np.mean(anchor_mae) - np.mean(arm_mae)) / np.mean(anchor_mae)),
            "n_features": int(ftr.shape[1])}
    return out


# ------------------------------------------------------------------- main --
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true",
                    help="1 seed, 2 epochs, no report write")
    ap.add_argument("--skip-elastic", action="store_true")
    args = ap.parse_args()
    seeds = SEEDS[:1] if args.smoke else SEEDS
    epochs = 2 if args.smoke else EPOCHS
    t_start = time.time()
    cfg, arrays, train, val, mean, std = load_all()
    print(f"train {len(train['days'])} val {len(val['days'])} windows",
          flush=True)
    direct, tau, sigma0 = fit_anchors(train)
    anchor_w = direct[1]["full"]  # one-step ridge anchor inside model
    report = {"protocol": "ADR-0081 predeclared; dev exploratory; "
                          "exposed test never loaded; champion untouched",
              "tau_train_q75": {str(k): v for k, v in tau.items()},
              "sigma0_median": float(np.median(sigma0))}

    # baselines: persistence, direct ridge (gate comparator), iterated ridge
    def baseline_preds(data):
        last = data["seq_std"][:, 9].astype(np.float64)
        pers = np.repeat(last[:, None, :], 10, 1)
        direc = np.stack([direct_pred(direct, data, s)
                          for s in range(1, 11)], 1)
        return {"persistence": pers, "ridge_direct": direc,
                "ridge_iterated": iterated_pred(anchor_w, data)}

    base_va, base_tr = baseline_preds(val), baseline_preds(train)
    report["dynamics_val"] = {k: dyn_block(p, val, tau)
                              for k, p in base_va.items()}
    for k in base_va:
        print(k, "val transition compact MAE",
              round(report["dynamics_val"][k]
                    ["transition_compact_mae_mean_steps124"], 4),
              "quiet", round(report["dynamics_val"][k]
                             ["quiet_compact_mae_mean_steps124"], 4),
              flush=True)

    # stage 4 variants
    gen = {}  # (variant, split) -> ensemble dict + per-seed means
    for name in VARIANTS:
        per_seed_va, gates_va, resid_va = [], [], []
        per_seed_tr, gates_tr, resid_tr = [], [], []
        for seed in seeds:
            train_variant(name, seed, train, anchor_w, sigma0, epochs)
            model = load_model(name, seed, sigma0, epochs)
            for data, acc, gacc, racc in (
                    (val, per_seed_va, gates_va, resid_va),
                    (train, per_seed_tr, gates_tr, resid_tr)):
                r = rollout_np(model, data, anchor_w)
                acc.append(r["mean"])
                gacc.append(r["gate"])
                racc.append(np.abs(r["mu"] - r["mean"]).mean(2)
                            if VARIANTS[name]["probabilistic"]
                            else np.linalg.norm(
                                (r["mean"] - iterated_pred(anchor_w, data)),
                                axis=2) / np.sqrt(48))
        ens_va = np.mean(per_seed_va, 0)
        ens_tr = np.mean(per_seed_tr, 0)
        gen[name] = {"val": ens_va, "train": ens_tr,
                     "gate_val": np.mean(gates_va, 0),
                     "gate_train": np.mean(gates_tr, 0),
                     "resid_val": np.mean(resid_va, 0),
                     "resid_train": np.mean(resid_tr, 0),
                     "per_seed_val": per_seed_va, "per_seed_gate_val": gates_va,
                     "per_seed_gate_train": gates_tr,
                     "per_seed_resid_val": resid_va,
                     "per_seed_resid_train": resid_tr,
                     "per_seed_train": per_seed_tr}
        block = dyn_block(ens_va, val, tau)
        block["per_seed_transition_compact_mae"] = [
            dyn_block(p, val, tau)["transition_compact_mae_mean_steps124"]
            for p in per_seed_va]
        block["per_day"] = {
            d: dyn_block(ens_va, val, tau, val["days"] == d)
            for d in VAL_DAYS}
        block["gate_mean_by_step"] = {
            f"step{s}": float(gen[name]["gate_val"][:, s - 1].mean())
            for s in STEPS}
        # divergence: rollout state norm beyond train q99.9
        train_norm = np.linalg.norm(train["seq_std"].reshape(-1, 48), axis=1)
        thresh = float(np.quantile(train_norm, 0.999))
        block["rollout_divergence_frac_step10"] = float(
            (np.linalg.norm(ens_va[:, 9], axis=1) > thresh).mean())
        report["dynamics_val"][name] = block
        print(name, "val transition compact MAE",
              round(block["transition_compact_mae_mean_steps124"], 4),
              "per-seed", [round(x, 4) for x in
                           block["per_seed_transition_compact_mae"]],
              "quiet", round(block["quiet_compact_mae_mean_steps124"], 4),
              flush=True)

    # gates: V3 vs direct ridge / iterated / persistence, per-day + CI
    def rel(model_block, base_block):
        b = base_block["transition_compact_mae_mean_steps124"]
        m = model_block["transition_compact_mae_mean_steps124"]
        return float((b - m) / b)

    gates = {}
    for name in VARIANTS:
        blk = report["dynamics_val"][name]
        per_day_pairs = {}
        for d in VAL_DAYS:
            base_d = dyn_block(base_va["ridge_direct"], val, tau,
                               val["days"] == d)
            per_day_pairs[d] = (
                base_d["transition_compact_mae_mean_steps124"],
                blk["per_day"][d]["transition_compact_mae_mean_steps124"])
        gates[name] = {
            "rel_vs_ridge_direct": rel(blk, report["dynamics_val"]["ridge_direct"]),
            "rel_vs_ridge_iterated": rel(blk, report["dynamics_val"]["ridge_iterated"]),
            "rel_vs_persistence": rel(blk, report["dynamics_val"]["persistence"]),
            "per_day_rel_vs_ridge_direct": {
                d: float((b - m) / b) for d, (b, m) in per_day_pairs.items()},
            "day_cluster_ci95_rel_vs_ridge_direct_2val_days_degenerate":
                day_cluster_ci_rel(per_day_pairs),
        }
    # pooled-dev secondary (7 days, in-sample dominated, labelled)
    pooled_pairs = {}
    for d in sorted(set(train["days"])):
        m = train["days"] == d
        pooled_pairs[d] = (
            dyn_block(base_tr["ridge_direct"], train, tau, m)
            ["transition_compact_mae_mean_steps124"],
            dyn_block(gen["V3_det_hurdle"]["train"], train, tau, m)
            ["transition_compact_mae_mean_steps124"])
    for d in VAL_DAYS:
        m = val["days"] == d
        pooled_pairs[d] = (
            dyn_block(base_va["ridge_direct"], val, tau, m)
            ["transition_compact_mae_mean_steps124"],
            dyn_block(gen["V3_det_hurdle"]["val"], val, tau, m)
            ["transition_compact_mae_mean_steps124"])
    gates["V3_det_hurdle"]["pooled_dev_7day"] = {
        "label": "in-sample train dominated; secondary only",
        "per_day_transition_mae_ridge_direct_vs_V3": {
            d: [float(b), float(m)] for d, (b, m) in pooled_pairs.items()},
        "day_cluster_ci95_rel": day_cluster_ci_rel(pooled_pairs),
        "rel_day_mean": float((np.mean([b for b, _ in pooled_pairs.values()])
                               - np.mean([m for _, m in pooled_pairs.values()]))
                              / np.mean([b for b, _ in pooled_pairs.values()])),
    }
    gates["dynamics_gate_V3_ge_5pct_vs_ridge_direct"] = bool(
        gates["V3_det_hurdle"]["rel_vs_ridge_direct"] >= 0.05)
    report["dynamics_gates"] = gates
    print("dynamics gates:", json.dumps(
        {k: v.get("rel_vs_ridge_direct") for k, v in gates.items()
         if isinstance(v, dict)}), flush=True)

    # V4 uncertainty: sampled trajectories, NLL/coverage/spread (val)
    if not args.smoke:
        report["v4_uncertainty_val"] = v4_uncertainty(
            train, val, anchor_w, sigma0, tau, seeds)
        print("V4 uncertainty:", json.dumps(
            report["v4_uncertainty_val"]["spread_growth"]), flush=True)

    # packet diagnostic
    report["packet_residual_diagnostic"] = packet_diagnostic(
        arrays, mean, std, tau)
    for arm, blk in report["packet_residual_diagnostic"]["arms"].items():
        print("packet diagnostic", arm, "rel improvement",
              round(blk["rel_improvement_mean_steps124"], 4), flush=True)

    # stage 5 risk
    report["risk_val"] = stage5(train, val, gen, seeds, args)
    if args.smoke:
        print("SMOKE OK", flush=True)
        return
    REPORT.write_text(json.dumps(report, indent=1))
    print(f"wrote {REPORT} in {time.time() - t_start:.0f}s", flush=True)


def v4_uncertainty(train, val, anchor_w, sigma0, tau, seeds, members=32):
    """Sampled rollout per seed; NLL (mixture, teacher-forced one-step
    from generated history = free-running predictive), coverage of
    sampled trajectories, spread growth. Ensemble vs trajectory spread
    reported separately."""
    fut = val["seq_std"][:, 10:].astype(np.float64)
    all_samples, seed_means, nlls = [], [], []
    anchor_t = torch.tensor(anchor_w, dtype=torch.float32)
    for seed in seeds:
        model = load_model("V4_prob_hurdle", seed, sigma0)
        hist = torch.tensor(val["seq_std"][:, :10])
        masks = torch.tensor(val["masks"][:, :10].astype(np.float32))
        seed_samples = []
        for m in range(members):
            r = rollout_np(model, val, anchor_w, sample=True,
                           seed=1000 * seed + m)
            seed_samples.append(r["samples"])
        seed_samples = np.stack(seed_samples)  # (M,N,10,48)
        all_samples.append(seed_samples)
        seed_means.append(seed_samples.mean(0))
        # free-running mixture NLL along deterministic-mean history
        with torch.no_grad():
            cur_h, cur_m = hist, masks
            per_step = []
            for k in range(10):
                out = model.step(cur_h, cur_m, anchor_t)
                per_step.append(float(mixture_nll(
                    out, torch.tensor(fut[:, k].astype(np.float32)),
                    model.sigma0)))
                feed = out["mean"].clamp(-8, 8)
                cur_h = torch.cat([cur_h[:, 1:], feed.unsqueeze(1)], 1)
                cur_m = torch.cat([cur_m[:, 1:], cur_m[:, -1:]], 1)
            nlls.append(per_step)
    samples = np.concatenate(all_samples, 0)  # (5*32,N,10,48)
    out = {"members_per_seed": members, "n_seeds": len(seeds),
           "nll_standardised_by_step_mean_seeds": {
               f"step{s}": float(np.mean([n[s - 1] for n in nlls]))
               for s in STEPS},
           "coverage": {}, "spread_growth": {}}
    for s in STEPS:
        samp = samples[:, :, s - 1]  # (M,N,48)
        actual = fut[:, s - 1]
        cov = {}
        for level, (lo, hi) in ((50, (0.25, 0.75)), (80, (0.10, 0.90)),
                                (95, (0.025, 0.975))):
            qlo = np.quantile(samp, lo, axis=0)
            qhi = np.quantile(samp, hi, axis=0)
            cov[str(level)] = float(((actual >= qlo) & (actual <= qhi)).mean())
        out["coverage"][f"step{s}"] = cov
    traj_spread = {s: float(samples[:, :, s - 1].std(0).mean()) for s in STEPS}
    ens_spread = {s: float(np.stack(seed_means)[:, :, s - 1].std(0).mean())
                  for s in STEPS}
    out["spread_growth"] = {
        "trajectory_spread_by_step": {f"step{s}": traj_spread[s] for s in STEPS},
        "trajectory_spread_ratio_step10_step1": traj_spread[10] / traj_spread[1],
        "ensemble_spread_by_step": {f"step{s}": ens_spread[s] for s in STEPS},
        "ensemble_spread_ratio_step10_step1": ens_spread[10] / ens_spread[1],
    }
    return out


def stage5(train, val, gen, seeds, args):
    y_va, days_va = val["sustained"], val["days"]
    last_tr = train["seq_std"][:, 9].astype(np.float64)
    last_va = val["seq_std"][:, 9].astype(np.float64)
    v3 = gen["V3_det_hurdle"]
    traj_tr = traj_features(v3["train"], v3["gate_train"],
                            v3["resid_train"], last_tr)
    traj_va = traj_features(v3["val"], v3["gate_val"], v3["resid_val"],
                            last_va)
    out = {}
    scores = {}
    scores["lr490"] = lr490_scores(train, val)
    print("LR490 val PR-AUC", round(float(np.mean(
        [risk_row(y_va[:, j], scores["lr490"][:, j])["pr_auc"]
         for j in range(4)])), 4), flush=True)
    if args.skip_elastic or args.smoke:
        out["elastic_a_selection"] = {"skipped": True}
        scores["elastic_a"] = scores["lr490"]
    else:
        scores["elastic_a"], out["elastic_a_selection"] = elastic_a_scores(train, val)
        print("elastic-A val PR-AUC", round(float(np.mean(
            [risk_row(y_va[:, j], scores["elastic_a"][:, j])["pr_auc"]
             for j in range(4)])), 4), flush=True)
    scores["hybrid_baseline_plus_world_model"] = hybrid_scores(
        train, val, traj_tr, traj_va)
    # standalone readout, seed-matched to V3 dynamics seeds
    readout_scores = []
    for i, seed in enumerate(seeds):
        feats_tr = readout_feats(
            gen["V3_det_hurdle"]["per_seed_train"][i],
            v3["per_seed_gate_train"][i], v3["per_seed_resid_train"][i],
            last_tr)
        feats_va = readout_feats(
            gen["V3_det_hurdle"]["per_seed_val"][i],
            v3["per_seed_gate_val"][i], v3["per_seed_resid_val"][i],
            last_va)
        readout_scores.append(train_readout(
            seed, feats_tr, train["sustained"], feats_va,
            epochs=2 if args.smoke else 20))
    scores["standalone_generated_state"] = np.mean(readout_scores, 0)
    out["standalone_per_seed_pr_auc"] = [
        float(np.mean([risk_row(y_va[:, j], s[:, j])["pr_auc"]
                       for j in range(4)])) for s in readout_scores]
    for name, s in scores.items():
        out[name] = risk_block(y_va, s, days_va)
        print(name, "val PR-AUC mean horizons",
              round(out[name]["pr_auc_mean_horizons"], 4),
              "per-day", {d: round(v["pr_auc_mean_horizons"], 4)
                          for d, v in out[name]["per_day"].items()},
              flush=True)
    # onset exploratory (descriptive only, no lead-time claim)
    out["onset_exploratory"] = {
        name: {f"{sec}s": risk_row(val["onset"][:, j], s[:, j])
               for j, sec in enumerate(HSEC)}
        for name, s in scores.items()}
    out["onset_note"] = ("descriptive only; sustained-risk scores scored "
                         "against onset labels; no early-warning claim")
    # gates vs primary comparator elastic-A (+0.02), LR490 also reported
    for name in ("standalone_generated_state",
                 "hybrid_baseline_plus_world_model"):
        out[f"gate_{name}"] = {
            "delta_vs_elastic_a_primary": float(
                out[name]["pr_auc_mean_horizons"]
                - out["elastic_a"]["pr_auc_mean_horizons"])
            if not args.skip_elastic else None,
            "delta_vs_lr490": float(out[name]["pr_auc_mean_horizons"]
                                    - out["lr490"]["pr_auc_mean_horizons"]),
            "per_day_delta_vs_elastic_a": {
                d: float(out[name]["per_day"][d]["pr_auc_mean_horizons"]
                         - out["elastic_a"]["per_day"][d]
                         ["pr_auc_mean_horizons"]) for d in VAL_DAYS}
            if not args.skip_elastic else None,
            "gate_plus_0p02_vs_elastic_a": bool(
                not args.skip_elastic and not args.smoke and
                out[name]["pr_auc_mean_horizons"]
                - out["elastic_a"]["pr_auc_mean_horizons"] >= 0.02),
        }
    return out


if __name__ == "__main__":
    main()
