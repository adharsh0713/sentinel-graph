"""W2 stage progression forecast (ADR-0066 predeclared).

Weak episode-phase stage labels, leave-one-family-out inside
train+validation days only. Test days are sealed and never loaded.
Ordinal CORAL head on detached E_dyn rollout latents z_{t+k}
(per-fold v4 dynamics, labels never enter E_dyn), with the
predeclared detached-equivalent-features fallback if E_dyn
training projects > 15 min/fold. Writes
reports/stage_progression.json. No promotion.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.pipeline.world_model_v4 import COMPACT_IDX, WorldModelV4  # noqa: E402

STAGES = ("Reconnaissance", "Initial Access", "Lateral Movement",
          "Command and Control", "Exfiltration")
STAGE_BOUNDS = (2, 10, 30, 100)  # elapsed steps; ADR-0066
EPISODE_GAP = 3
HIST, FUT = 10, 10
KS = (1, 2, 4, 10)
FAMILIES = {
    "brute_force": ["Wednesday-14-02-2018"],
    "dos": ["Thursday-15-02-2018", "Friday-16-02-2018"],
    "ddos": ["Tuesday-20-02-2018", "Wednesday-21-02-2018"],
    "web": ["Thursday-22-02-2018", "Friday-23-02-2018"],
}
TEST_DAYS = {"Wednesday-28-02-2018", "Thursday-01-03-2018",
             "Friday-02-03-2018"}
ABSTAIN_CONF = 0.40
DYN_EPOCHS, HEAD_EPOCHS = 15, 30
HEAD_SEEDS = (42, 1, 7)
BOOT_REPS, BOOT_SEED = 2000, 20261223
# Fold checkpoints live in reports/ (durable across VM restarts,
# which wipe /tmp and killed earlier runs); removed on success.
# E_dyn weights cache is /tmp scratch only.
CACHE = ROOT / "reports"
EDYN_CACHE = Path("/tmp/stage_progression_cache")
torch.set_num_threads(2)


def seed_everything(seed: int) -> torch.Generator:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    g = torch.Generator()
    g.manual_seed(seed)
    return g


# ------------------------------------------------------------------ labels
def weak_stage_labels(attack: np.ndarray):
    """(stage, episode_id) per state; -1 where benign / no episode.

    Episodes merge attack runs separated by <= EPISODE_GAP benign
    states. Stage from elapsed steps since episode onset
    (ADR-0066 bounds). Benign states inside a merged gap keep
    stage -1 but carry the episode id.
    """
    attack = np.asarray(attack).astype(bool)
    n = len(attack)
    stage = np.full(n, -1, dtype=np.int64)
    ep_id = np.full(n, -1, dtype=np.int64)
    idx = np.flatnonzero(attack)
    if len(idx) == 0:
        return stage, ep_id
    # split where gap of benign states > EPISODE_GAP
    splits = np.flatnonzero(np.diff(idx) > EPISODE_GAP + 1)
    groups = np.split(idx, splits + 1)
    for eid, g in enumerate(groups):
        onset, end = int(g[0]), int(g[-1])
        ep_id[onset:end + 1] = eid
        elapsed = g - onset
        stage[g] = np.digitize(elapsed, STAGE_BOUNDS)
    return stage, ep_id


# ------------------------------------------------------------------ data
def load_day(day: str) -> dict:
    assert day not in TEST_DAYS, f"test day sealed: {day}"
    cfg = yaml.safe_load((ROOT / "config/pipeline.yaml").read_text())
    feats = cfg["features"]["names"]
    df = pd.read_parquet(
        ROOT / f"data/states_unified/{day}_TrafficForML_CICFlowMeter.parquet")
    agg = df[feats].to_numpy(dtype=np.float32)
    intensity = df["is_attack_mean"].to_numpy(dtype=np.float32)
    attack = (intensity > 0).astype(np.int8)
    host_path = ROOT / f"data/host_graph_full/{day}_host_features.npy"
    host = np.load(host_path).astype(np.float32) if host_path.exists() else None
    if host is not None:
        assert host.shape == (len(df), 24), (day, host.shape)
    stage, ep_id = weak_stage_labels(attack)
    return {"day": day, "agg": agg, "host": host, "attack": attack,
            "intensity": intensity, "stage": stage, "ep_id": ep_id}


def assemble(days_data: list[dict], host_mean: np.ndarray) -> list[dict]:
    """Attach 49-dim states; impute missing host with fold-train mean."""
    out = []
    for d in days_data:
        if d["host"] is None:
            host = np.tile(host_mean, (len(d["agg"]), 1)).astype(np.float32)
            mask = np.zeros((len(d["agg"]), 1), np.float32)
        else:
            host = d["host"]
            mask = np.ones((len(d["agg"]), 1), np.float32)
        x = np.concatenate([d["agg"], host, mask], axis=1).astype(np.float32)
        out.append({**d, "x": x})
    return out


def windows20(days_data: list[dict]) -> np.ndarray:
    """All (20,49) windows, never crossing days (E_dyn training)."""
    seqs = []
    for d in days_data:
        x = d["x"]
        n = len(x) - (HIST + FUT) + 1
        win = np.lib.stride_tricks.sliding_window_view(
            x, (HIST + FUT, x.shape[1]))[:, 0]
        seqs.append(np.ascontiguousarray(win[:n]))
    return np.concatenate(seqs)


def norm_stats(seq: np.ndarray):
    dim = seq.shape[2]
    mean = seq.reshape(-1, dim).mean(0)
    std = seq.reshape(-1, dim).std(0)
    std[std < 1e-6] = 1.0
    return mean.astype(np.float32), std.astype(np.float32)


def standardise(x: np.ndarray, mean, std) -> np.ndarray:
    return np.nan_to_num((x - mean) / std).astype(np.float32)


# ------------------------------------------------------------------ E_dyn
class DynTooSlow(Exception):
    pass


def train_edyn(seq_norm: np.ndarray, taus: np.ndarray, seed=42,
               epochs=DYN_EPOCHS, time_budget_s=900.0):
    """Dynamics-only v4. Raises DynTooSlow after epoch 1 if the
    projection exceeds the ADR-0066 budget (checked on fold 1)."""
    gen = seed_everything(seed)
    model = WorldModelV4()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=epochs, eta_min=1e-4)
    dl = DataLoader(TensorDataset(torch.tensor(seq_norm)), batch_size=256,
                    shuffle=True, generator=gen)
    taus_t = torch.tensor(taus, dtype=torch.float32)
    history = []
    for epoch in range(epochs):
        t0 = time.time()
        model.train()
        tot = 0.0
        for (x,) in dl:
            opt.zero_grad()
            loss, _ = model.dynamics_loss(x, taus=taus_t)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += float(loss.detach())
        sched.step()
        dt = time.time() - t0
        history.append({"epoch": epoch, "loss": tot / len(dl),
                        "seconds": dt})
        print(f"  edyn epoch {epoch} loss {tot/len(dl):.4f} {dt:.1f}s",
              flush=True)
        if epoch == 0 and dt * epochs > time_budget_s:
            raise DynTooSlow(
                f"epoch {dt:.1f}s x {epochs} = {dt*epochs:.0f}s "
                f"> budget {time_budget_s:.0f}s")
    model.eval()
    return model, history


@torch.no_grad()
def rollout_latents(model: WorldModelV4, hist_norm: np.ndarray) -> np.ndarray:
    """Detached z_{t+1..t+10} = concat(h,z): (n,10,256)."""
    outs = []
    for i in range(0, len(hist_norm), 512):
        hist = torch.tensor(hist_norm[i:i + 512])
        obs = model.observe(hist, sample=False)
        h, z = obs["h"], obs["z"]
        steps = []
        for _ in range(FUT):
            h, z = model._step_prior(h, z, sample=False)
            steps.append(torch.cat([h, z], -1))
        outs.append(torch.stack(steps, 1).numpy())
    return np.concatenate(outs).astype(np.float32)


def equivalent_features(hist_norm: np.ndarray) -> np.ndarray:
    """ADR-0066 fallback: detached features per k, (n,10,73).

    [compact last, history-mean compact, history slope compact,
     damped-persistence divergence summaries (4)].
    """
    idx = list(COMPACT_IDX)
    compact = hist_norm[:, :, idx]                     # (n,10,23)
    last = compact[:, -1]
    mean = compact.mean(1)
    slope = compact[:, -1] - compact[:, 0]
    base = np.concatenate([last, mean, slope], axis=1)  # (n,69)
    out = np.zeros((len(hist_norm), FUT, 73), np.float32)
    for k in range(1, FUT + 1):
        alpha = 1.0 - 0.95 ** k
        pred = last * (1.0 - alpha)  # damped toward standardised mean 0
        delta = pred - last
        div = np.stack([np.abs(delta).mean(1), np.abs(delta).max(1),
                        np.linalg.norm(delta, axis=1) / math.sqrt(23),
                        delta.mean(1)], axis=1)
        out[:, k - 1] = np.concatenate([base, div], axis=1)
    return out


# ------------------------------------------------------------------ CORAL
class CoralHead(nn.Module):
    def __init__(self, in_dim: int, hidden: int = 64, dropout: float = 0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, 1))
        self.bias0 = nn.Parameter(torch.zeros(1))
        self.bias_steps = nn.Parameter(torch.zeros(3))

    def cum_logits(self, x: torch.Tensor) -> torch.Tensor:
        """(n,4) logits for P(stage > j), monotone decreasing in j."""
        s = self.net(x)                                # (n,1)
        steps = F.softplus(self.bias_steps)            # > 0
        biases = torch.cat([self.bias0,
                            self.bias0 + torch.cumsum(steps, 0)])
        return s - biases.unsqueeze(0)


def cum_to_stage_probs(cum: np.ndarray) -> np.ndarray:
    """Cumulative P(stage>j) (n,4) -> stage probs (n,5)."""
    cum = np.clip(cum, 0.0, 1.0)
    cum = np.minimum.accumulate(cum, axis=1)
    probs = np.empty((len(cum), 5), dtype=np.float64)
    probs[:, 0] = 1.0 - cum[:, 0]
    probs[:, 1:4] = cum[:, :-1] - cum[:, 1:]
    probs[:, 4] = cum[:, 3]
    probs = np.clip(probs, 0.0, None)
    return probs / np.maximum(probs.sum(1, keepdims=True), 1e-12)


def train_head(feat: np.ndarray, y_stage: np.ndarray, seed: int,
               epochs=HEAD_EPOCHS) -> CoralHead:
    gen = seed_everything(seed)
    in_dim = feat.shape[1]
    model = CoralHead(in_dim)
    targets = (y_stage[:, None] > np.arange(4)[None, :]).astype(np.float32)
    prev = targets.mean(0)
    pos_w = torch.tensor(
        np.clip((1 - prev) / np.maximum(prev, 1e-4), 1, 10),
        dtype=torch.float32)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    dl = DataLoader(
        TensorDataset(torch.tensor(feat), torch.tensor(targets)),
        batch_size=256, shuffle=True, generator=gen)
    for _ in range(epochs):
        model.train()
        for x, t in dl:
            opt.zero_grad()
            loss = F.binary_cross_entropy_with_logits(
                model.cum_logits(x), t, pos_weight=pos_w)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
    model.eval()
    return model


@torch.no_grad()
def head_cum_probs(models, feat: np.ndarray) -> np.ndarray:
    outs = []
    for m in models:
        parts = [torch.sigmoid(m.cum_logits(torch.tensor(feat[i:i + 1024])))
                 .numpy() for i in range(0, len(feat), 1024)]
        outs.append(np.concatenate(parts))
    return np.mean(outs, axis=0)


# ------------------------------------------------------------------ metrics
def auc_score(scores: np.ndarray, labels: np.ndarray):
    labels = np.asarray(labels).astype(bool)
    if labels.all() or (~labels).all():
        return None
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty(len(scores), dtype=np.float64)
    ranks[order] = np.arange(1, len(scores) + 1)
    # average ranks for ties
    s_sorted = np.asarray(scores)[order]
    i = 0
    r_sorted = ranks[order]
    while i < len(s_sorted):
        j = i
        while j + 1 < len(s_sorted) and s_sorted[j + 1] == s_sorted[i]:
            j += 1
        if j > i:
            r_sorted[i:j + 1] = r_sorted[i:j + 1].mean()
        i = j + 1
    ranks[order] = r_sorted
    n_pos, n_neg = labels.sum(), (~labels).sum()
    return float((ranks[labels].sum() - n_pos * (n_pos + 1) / 2)
                 / (n_pos * n_neg))


def cluster_bootstrap_diff(correct_model, correct_base, clusters,
                           reps=BOOT_REPS, seed=BOOT_SEED):
    """Percentile CI for mean(correct_model - correct_base),
    resampling clusters with replacement."""
    correct_model = np.asarray(correct_model, dtype=np.float64)
    correct_base = np.asarray(correct_base, dtype=np.float64)
    clusters = np.asarray(clusters)
    uniq, inverse = np.unique(clusters, return_inverse=True)
    diff = correct_model - correct_base
    sums = np.bincount(inverse, weights=diff, minlength=len(uniq))
    counts = np.bincount(inverse, minlength=len(uniq)).astype(np.float64)
    point = float(diff.mean()) if len(diff) else None
    if len(uniq) < 2 or len(diff) == 0:
        return {"diff": point, "ci95": [None, None],
                "n_clusters": int(len(uniq)), "n": int(len(diff)),
                "degenerate": True}
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(uniq), size=(reps, len(uniq)))
    boot = sums[draws].sum(1) / counts[draws].sum(1)
    lo, hi = np.quantile(boot, [0.025, 0.975])
    return {"diff": point, "ci95": [float(lo), float(hi)],
            "n_clusters": int(len(uniq)), "n": int(len(diff)),
            "degenerate": False}


def summarise_records(records: list[dict]) -> dict:
    """records: scored window-k dicts for one family (or pooled)."""
    out = {}
    for k in KS:
        r = [x for x in records if x["k"] == k]
        if not r:
            out[str(k)] = {"n": 0}
            continue
        true = np.array([x["true"] for x in r])
        pred = np.array([x["pred"] for x in r])
        conf = np.array([x["conf"] for x in r])
        covered = conf >= ABSTAIN_CONF
        prog = [x for x in r if x["stage_t"] >= 0]
        entry = {
            "n": len(r),
            "episodes": len({x["cluster"] for x in r}),
            "days": len({x["day"] for x in r}),
            "stage_distribution": {
                STAGES[s]: int((true == s).sum()) for s in range(5)},
            "accuracy": {
                "model": float((pred == true).mean()),
                "persistence": float(np.mean(
                    [x["persistence"] == x["true"] for x in r])),
                "plus1": float(np.mean(
                    [x["plus1"] == x["true"] for x in r])),
                "base_rate": float(np.mean(
                    [x["base_rate"] == x["true"] for x in r])),
            },
            "abstention": {
                "coverage": float(covered.mean()),
                "selective_accuracy": (
                    float((pred[covered] == true[covered]).mean())
                    if covered.any() else None),
            },
            "mean_confidence_by_predicted_stage": {
                STAGES[s]: (float(conf[pred == s].mean())
                            if (pred == s).any() else None)
                for s in range(5)},
            "progression_auc": auc_score(
                np.array([x["p_advance"] for x in prog]),
                np.array([x["true"] > x["stage_t"] for x in prog]))
            if prog else None,
            "progression_n": len(prog),
            "progression_positive_rate": (
                float(np.mean([x["true"] > x["stage_t"] for x in prog]))
                if prog else None),
        }
        out[str(k)] = entry
    return out


# ------------------------------------------------------------------ folds
def _script_hash() -> str:
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16]


def fold_records_cached(family: str, all_data: dict, mode: str,
                        check_budget: bool = True):
    """Resumable fold: checkpoint records/mono/diag under CACHE,
    invalidated if this script changes. An interrupted run (e.g.
    VM restart drain) resumes at the next unfinished fold."""
    CACHE.mkdir(parents=True, exist_ok=True)
    ckpt = CACHE / f"stage_progression_checkpoint_{mode}_{family}.json"
    if ckpt.exists():
        saved = json.loads(ckpt.read_text())
        if saved.get("script_hash") == _script_hash():
            print(f"[{family}] fold checkpoint hit ({mode})", flush=True)
            return saved["records"], saved["mono"], saved["diag"]
        print(f"[{family}] stale checkpoint (script changed), rerun",
              flush=True)
    records, mono, diag = fold_records(family, all_data, mode,
                                       check_budget=check_budget)
    tmp = ckpt.with_suffix(".tmp")
    tmp.write_text(json.dumps({"script_hash": _script_hash(),
                               "records": records, "mono": mono,
                               "diag": diag}))
    tmp.replace(ckpt)
    return records, mono, diag


def fold_records(family: str, all_data: dict, mode: str,
                 check_budget: bool = True):
    """Train one LOFO fold; return (records, mono_windows, diag)."""
    held_days = FAMILIES[family]
    train_days = [d for fam, ds in FAMILIES.items() if fam != family
                  for d in ds]
    # host imputation mean from fold-train covered days only
    covered = [all_data[d]["host"] for d in train_days
               if all_data[d]["host"] is not None]
    host_mean = np.concatenate(covered).mean(0).astype(np.float32)
    train = assemble([all_data[d] for d in train_days], host_mean)
    held = assemble([all_data[d] for d in held_days], host_mean)

    seq = windows20(train)
    mean, std = norm_stats(seq)
    seq_norm = standardise(seq, mean, std)
    diag = {"train_days": train_days, "held_days": held_days,
            "mode": mode}

    edyn = None
    if mode == "edyn":
        last_c = seq_norm[:, HIST - 1][:, list(COMPACT_IDX)]
        taus = np.array([
            np.quantile(np.abs(
                seq_norm[:, HIST - 1 + s][:, list(COMPACT_IDX)] - last_c
            ).mean(1), 0.75) for s in range(1, FUT + 1)], dtype=np.float32)
        cache = EDYN_CACHE / f"edyn_{family}.pt"
        if cache.exists():
            edyn = WorldModelV4()
            edyn.load_state_dict(torch.load(cache, weights_only=True))
            edyn.eval()
            diag["edyn"] = "cache hit"
            print(f"[{family}] edyn cache hit", flush=True)
        else:
            print(f"[{family}] training E_dyn ({len(seq_norm)} windows)",
                  flush=True)
            # ADR-0066: timing check on the first fold's first epoch.
            edyn, hist = train_edyn(
                seq_norm, taus,
                time_budget_s=900.0 if check_budget else float("inf"))
            EDYN_CACHE.mkdir(parents=True, exist_ok=True)
            torch.save(edyn.state_dict(), cache)
            diag["edyn_history"] = hist

    def day_features(d: dict):
        """Per-window-end features (n_win,10,dim) + window end indices."""
        x_norm = standardise(d["x"], mean, std)
        ends = np.arange(HIST - 1, len(x_norm) - FUT)
        hist_win = np.stack([x_norm[e - HIST + 1:e + 1] for e in ends])
        if mode == "edyn":
            feat = rollout_latents(edyn, hist_win)
        else:
            feat = equivalent_features(hist_win)
        return ends, feat

    # head training samples: (window,k) with stage defined at t+k
    tr_feat, tr_y = [], []
    for d in train:
        ends, feat = day_features(d)
        for ki, k in enumerate(KS):
            true = d["stage"][ends + k]
            m = true >= 0
            f = np.concatenate(
                [feat[m, k - 1],
                 np.full((m.sum(), 1), math.log(k), np.float32)], axis=1)
            tr_feat.append(f)
            tr_y.append(true[m])
    tr_feat = np.concatenate(tr_feat).astype(np.float32)
    tr_y = np.concatenate(tr_y)
    diag["head_train_samples"] = int(len(tr_y))
    diag["head_train_stage_distribution"] = {
        STAGES[s]: int((tr_y == s).sum()) for s in range(5)}
    base_rate_stage = int(np.bincount(tr_y, minlength=5).argmax())
    diag["base_rate_stage"] = STAGES[base_rate_stage]
    print(f"[{family}] head train n={len(tr_y)} base={STAGES[base_rate_stage]}",
          flush=True)
    models = [train_head(tr_feat, tr_y, seed) for seed in HEAD_SEEDS]

    records, mono = [], []
    for d in held:
        ends, feat = day_features(d)
        # predict every k for every window (monotonicity needs all k)
        cum_by_k = {}
        for k in KS:
            f = np.concatenate(
                [feat[:, k - 1],
                 np.full((len(ends), 1), math.log(k), np.float32)], axis=1)
            cum_by_k[k] = head_cum_probs(models, f.astype(np.float32))
        pred_by_k = {k: (cum_by_k[k] > 0.5).sum(1) for k in KS}
        probs_by_k = {k: cum_to_stage_probs(cum_by_k[k]) for k in KS}
        for i, e in enumerate(ends):
            stage_t = int(d["stage"][e])
            persistence = stage_t if stage_t >= 0 else 0
            if d["stage"][e + FUT] >= 0:
                seq_pred = [int(pred_by_k[k][i]) for k in KS]
                mono.append({
                    "family": family, "day": d["day"],
                    "pred_stages": seq_pred,
                    "violation": bool(any(
                        seq_pred[j] > seq_pred[j + 1] for j in range(3))),
                })
            for k in KS:
                true = int(d["stage"][e + k])
                if true < 0:
                    continue
                probs = probs_by_k[k][i]
                pred = int(pred_by_k[k][i])
                cum = cum_by_k[k][i]
                p_advance = (float(cum[stage_t]) if 0 <= stage_t < 4
                             else (0.0 if stage_t == 4 else None))
                records.append({
                    "family": family, "day": d["day"],
                    "cluster": f"{d['day']}:ep{int(d['ep_id'][e + k])}",
                    "k": k, "true": true, "pred": pred,
                    "conf": float(probs.max()),
                    "stage_t": stage_t,
                    "persistence": int(persistence),
                    "plus1": int(min(persistence + 1, 4)),
                    "base_rate": base_rate_stage,
                    "p_advance": p_advance,
                    "probs": [float(p) for p in probs],
                })
    diag["held_records"] = len(records)
    diag["held_mono_windows"] = len(mono)
    return records, mono, diag


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["auto", "edyn", "equivalent"],
                    default="auto")
    ap.add_argument("--families", default=None,
                    help="comma list: run/checkpoint only these folds "
                         "and exit (resumable chunking); omit to "
                         "assemble the full report")
    args = ap.parse_args()
    wanted = ([f.strip() for f in args.families.split(",")]
              if args.families else list(FAMILIES))
    assert set(wanted) <= set(FAMILIES), wanted
    t_start = time.time()
    all_data = {}
    for fam, days in FAMILIES.items():
        for day in days:
            all_data[day] = load_day(day)
            d = all_data[day]
            print(day, fam, "states", len(d["attack"]),
                  "attack", int(d["attack"].sum()),
                  "episodes", int(d["ep_id"].max()) + 1,
                  "host", d["host"] is not None, flush=True)

    mode = "edyn" if args.mode in ("auto", "edyn") else "equivalent"
    deviation = None
    try:
        results = {}
        for fam in wanted:
            # ADR-0066 timing check: first fold (brute_force) only.
            results[fam] = fold_records_cached(
                fam, all_data, mode,
                check_budget=(fam == next(iter(FAMILIES))))
    except DynTooSlow as exc:
        if args.mode == "edyn":
            raise
        deviation = (f"E_dyn infeasible at modest CPU ({exc}); all folds "
                     "switched to ADR-0066 detached equivalent features.")
        print("DEVIATION:", deviation, flush=True)
        mode = "equivalent"
        results = {fam: fold_records_cached(fam, all_data, mode)
                   for fam in wanted}
    if set(wanted) != set(FAMILIES):
        print(f"checkpointed folds {wanted} mode={mode}; "
              "rerun without --families to assemble report")
        return

    per_family, all_records, all_mono = {}, [], []
    families_passing = []
    for fam, (records, mono, diag) in results.items():
        all_records += records
        all_mono += mono
        r_ge2 = [r for r in records if r["k"] >= 2]
        boot = cluster_bootstrap_diff(
            [r["pred"] == r["true"] for r in r_ge2],
            [r["persistence"] == r["true"] for r in r_ge2],
            [r["cluster"] for r in r_ge2])
        per_day_diff = {}
        for day in FAMILIES[fam]:
            rd = [r for r in r_ge2 if r["day"] == day]
            per_day_diff[day] = (
                float(np.mean([r["pred"] == r["true"] for r in rd])
                      - np.mean([r["persistence"] == r["true"] for r in rd]))
                if rd else None)
        ci_excludes_zero = (boot["ci95"][0] is not None
                            and boot["ci95"][0] > 0)
        day_ok = all(v is not None and v > 0 for v in per_day_diff.values())
        passes = bool(ci_excludes_zero and day_ok)
        if passes:
            families_passing.append(fam)
        per_family[fam] = {
            "diag": diag,
            "by_k": summarise_records(records),
            "k_ge2_model_minus_persistence_episode_bootstrap": boot,
            "k_ge2_per_day_diff": per_day_diff,
            "passes_decision_family_test": passes,
            "monotonicity": {
                "windows": len(mono),
                "windows_with_violation": int(sum(m["violation"]
                                                  for m in mono)),
                "window_violation_rate": (
                    float(np.mean([m["violation"] for m in mono]))
                    if mono else None),
            },
        }
        print(fam, "k>=2 diff", boot, "per_day", per_day_diff,
              "mono", per_family[fam]["monotonicity"], flush=True)

    pooled_ge2 = [r for r in all_records if r["k"] >= 2]
    pooled_day_boot = cluster_bootstrap_diff(
        [r["pred"] == r["true"] for r in pooled_ge2],
        [r["persistence"] == r["true"] for r in pooled_ge2],
        [r["day"] for r in pooled_ge2])
    pooled_mono_rate = float(np.mean([m["violation"] for m in all_mono]))
    validated = bool(len(families_passing) >= 2
                     and pooled_mono_rate <= 0.05)
    report = {
        "adr": "ADR-0066",
        "task": "W2 stage progression forecast, weak episode-phase labels",
        "label_warning": ("Weak labels are episode-phase proxies, not MITRE "
                          "stage ground truth. Conditional on attack at "
                          "t+k. Not early warning."),
        "test_sealed": True,
        "mode": mode,
        "deviation": deviation,
        "stages": list(STAGES),
        "stage_bounds_elapsed_steps": list(STAGE_BOUNDS),
        "episode_gap_states": EPISODE_GAP,
        "abstain_confidence": ABSTAIN_CONF,
        "per_family": per_family,
        "pooled": {
            "by_k": summarise_records(all_records),
            "k_ge2_model_minus_persistence_day_bootstrap": pooled_day_boot,
            "monotonicity": {
                "windows": len(all_mono),
                "windows_with_violation": int(sum(m["violation"]
                                                  for m in all_mono)),
                "window_violation_rate": pooled_mono_rate,
            },
        },
        "decision": {
            "rule": ("k>=2 beats persistence CI-excluding-zero on >=2 "
                     "families AND pooled violations <=5%"),
            "families_passing": families_passing,
            "pooled_window_violation_rate": pooled_mono_rate,
            "validated": validated,
            "framing": ("validated progression forecast" if validated
                        else "consistency-only framing retained "
                             "(ADR-0062/0063)"),
        },
        "runtime_seconds": time.time() - t_start,
    }
    out = ROOT / "reports/stage_progression.json"
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(report, indent=2))
    tmp.replace(out)  # atomic: no truncated report on interruption
    for fam in FAMILIES:  # checkpoints served their purpose
        (CACHE / f"stage_progression_checkpoint_{mode}_{fam}.json"
         ).unlink(missing_ok=True)
    print(json.dumps(report["decision"], indent=2))
    print("pooled day boot", pooled_day_boot)
    print("wrote", out, f"{report['runtime_seconds']:.0f}s")


if __name__ == "__main__":
    main()
