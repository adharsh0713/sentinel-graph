"""Probabilistic GRU challenger: dev training + validation report.

Stages 1-3 under ADR-0076/0077. Data discipline: ONLY train days
(gradient updates, statistics, baseline fitting) and validation days
(Stage A checkpoint selection on free-running NLL; uncertainty /
abstention setting selection) are loaded. Exposed test days are
never loaded by this script (hard guard below); sealed data does not
exist yet and requires the ADR-0077 addendum. No gate verdict is
produced here: validation numbers are development evidence only.

Resumable: per-seed Stage A / Stage B caches under
data/probabilistic_gru_cache/ keyed by config hash; rerunning skips
finished seeds. Foreground only.

Outputs: models/probabilistic_gru/{member_seed*.pt,manifest.json},
reports/probabilistic_gru_dev.json.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import yaml
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.dynamics_controls import ridge_fit, ridge_predict, tod_bin, tod_means  # noqa: E402
from src.pipeline.probabilistic_gru import (  # noqa: E402
    AGGREGATE_FEATURES, FEATURES, GROUP_IDX, HORIZON_STEPS, HOST_FEATURES,
    FeatureStats, Member, ProbabilisticGRU, ProbabilisticGRUEnsemble,
    RiskReadout, config_sha256, free_running_nll, one_step_nll,
    readout_features, save_member, scheduled_sampling_p, schema_sha256,
    stage_a_loss)
from src.pipeline.world_model_v3 import COMPACT_IDX  # noqa: E402

CACHE = ROOT / "data/probabilistic_gru_cache"
MODEL_DIR = ROOT / "models/probabilistic_gru"
REPORT = ROOT / "reports/probabilistic_gru_dev.json"
COVERED = {"Wednesday-14-02-2018", "Thursday-15-02-2018",
           "Friday-16-02-2018", "Thursday-22-02-2018",
           "Friday-23-02-2018"}
# Hard guard: exposed test days must never enter this script.
FORBIDDEN_DAYS = {"Wednesday-28-02-2018", "Thursday-01-03-2018",
                  "Friday-02-03-2018"}


def load_config() -> dict:
    cfg = yaml.safe_load(
        (ROOT / "config/probabilistic_gru.yaml").read_text())
    days = cfg["data"]["train_days"] + cfg["data"]["val_days"]
    bad = FORBIDDEN_DAYS.intersection(days)
    if bad:
        raise RuntimeError(f"exposed test days in dev config: {bad}")
    return cfg


# ------------------------------------------------------------------- data --
def day_arrays(cfg: dict) -> dict[str, dict]:
    """Per-day dev states (n,48)+mask+labels. Train/val days only."""
    train_days = cfg["data"]["train_days"]
    covered_train = [d for d in train_days if d in COVERED]
    host_means = np.concatenate([
        np.load(ROOT / f"data/host_graph_full/{d}_host_features.npy")
        for d in covered_train]).mean(0)
    out = {}
    for split in ("train_days", "val_days"):
        for day in cfg["data"][split]:
            if day in FORBIDDEN_DAYS:
                raise RuntimeError(f"refusing exposed day {day}")
            states = pd.read_parquet(
                ROOT / "data/states_unified"
                / f"{day}_TrafficForML_CICFlowMeter.parquet")
            agg = states[AGGREGATE_FEATURES].to_numpy(dtype=np.float32)
            if day in COVERED:
                host = np.load(
                    ROOT / f"data/host_graph_full/{day}_host_features.npy"
                ).astype(np.float32)
                assert host.shape == (len(states), 24), (day, host.shape)
                mask = np.ones(len(states), np.float32)
            else:  # Tue-20/Wed-21: train-mean imputed + mask 0
                host = np.tile(host_means, (len(states), 1)).astype(
                    np.float32)
                mask = np.zeros(len(states), np.float32)
            intensity = states["is_attack_mean"].to_numpy(np.float32)
            minutes = (states["timestamp"].dt.hour * 60
                       + states["timestamp"].dt.minute).to_numpy(float)
            out[day] = {
                "X": np.concatenate([agg, host], 1),
                "mask": mask, "intensity": intensity,
                "attack": (intensity > 0).astype(np.float32),
                "minutes": minutes,
                "split": "train" if split == "train_days" else "val",
            }
    out["_host_impute_mean"] = host_means.astype(np.float32)
    return out


def windows(arrays: dict, cfg: dict, split: str) -> dict:
    """20-state within-day windows with horizon labels."""
    seqs, masks, days, mins = [], [], [], []
    sustained, onset, intensity = [], [], []
    for day in cfg["data"][f"{split}_days"]:
        a = arrays[day]
        n = len(a["X"]) - 20 + 1
        win = np.lib.stride_tricks.sliding_window_view(
            a["X"], (20, 48))[:, 0]
        seqs.append(np.ascontiguousarray(win[:n]))
        mwin = np.lib.stride_tricks.sliding_window_view(a["mask"], 20)
        masks.append(np.ascontiguousarray(mwin[:n]))
        end = np.arange(n) + 9
        sustained.append(np.column_stack(
            [a["attack"][end + k] for k in HORIZON_STEPS]))
        onset.append(np.column_stack(
            [(a["attack"][end + k] > 0) & (a["attack"][end] == 0)
             for k in HORIZON_STEPS]).astype(np.float32))
        intensity.append(np.column_stack(
            [a["intensity"][end + k] for k in HORIZON_STEPS]))
        mins.append(np.column_stack(
            [a["minutes"][end + k] for k in range(1, 11)]))
        days += [day] * n
    return {"seq": np.concatenate(seqs), "masks": np.concatenate(masks),
            "sustained": np.concatenate(sustained),
            "onset": np.concatenate(onset),
            "intensity": np.concatenate(intensity),
            "target_minutes": np.concatenate(mins),
            "days": np.array(days)}


# ---------------------------------------------------------------- stage A --
def train_stage_a(seed: int, cfg: dict, stats: FeatureStats,
                  train: dict, val: dict, epochs: int,
                  cfg_hash: str) -> tuple[ProbabilisticGRU, dict]:
    cache = CACHE / f"stage_a_seed{seed}_{cfg_hash[:12]}.pt"
    arch = cfg["architecture"]
    model = ProbabilisticGRU(
        stats, proj_dim=arch["input_projection"],
        hidden=arch["gru_hidden"], head_hidden=tuple(arch["head_hidden"]),
        dropout=arch["dropout"])
    if cache.exists():
        payload = torch.load(cache, map_location="cpu", weights_only=True)
        model.load_state_dict(payload["state"])
        model.eval()
        print(f"stage A seed {seed}: cache hit "
              f"(best epoch {payload['info']['best_epoch']})", flush=True)
        return model, payload["info"]
    torch.manual_seed(seed)
    np.random.seed(seed)
    # Rebuild after seeding so init is seed-determined.
    model = ProbabilisticGRU(
        stats, proj_dim=arch["input_projection"],
        hidden=arch["gru_hidden"], head_hidden=tuple(arch["head_hidden"]),
        dropout=arch["dropout"])
    sa = cfg["stage_a"]
    opt = torch.optim.AdamW(model.parameters(), lr=sa["lr"],
                            weight_decay=sa["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=epochs, eta_min=1e-4)
    seq = torch.tensor(train["seq"])
    msk = torch.tensor(train["masks"])
    ss = sa["scheduled_sampling"]
    best_nll, best_epoch, best_state = float("inf"), -1, None
    history = []
    t0 = time.time()
    for epoch in range(epochs):
        model.train()
        p_ss = scheduled_sampling_p(epoch, ss["p_start"], ss["p_end"],
                                    ss["anneal_epochs"])
        gen = torch.Generator().manual_seed(seed * 100_000 + epoch)
        perm = torch.randperm(len(seq), generator=gen)
        losses, parts = [], []
        for i in range(0, len(seq), sa["batch_size"]):
            idx = perm[i:i + sa["batch_size"]]
            opt.zero_grad()
            loss, part = stage_a_loss(
                model, seq[idx], msk[idx], p_ss, gen,
                lambda_roll=sa["lambda_roll"])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),
                                           sa["grad_clip"])
            opt.step()
            losses.append(float(loss.detach()))
            parts.append(part)
        sched.step()
        val_nll = free_running_nll(
            model, val["seq"], val["masks"],
            trajectories=sa["val_rollout_trajectories"], seed=12345)
        history.append({
            "epoch": epoch, "p_ss": p_ss,
            "train_loss": float(np.mean(losses)),
            "train_l_1step": float(np.mean([p["l_1step"] for p in parts])),
            "train_l_roll": float(np.mean([p["l_roll"] for p in parts])),
            "val_free_running_nll": val_nll["weighted_nll"],
        })
        print(f"stage A seed {seed} epoch {epoch}/{epochs - 1} "
              f"p_ss={p_ss:.2f} loss={history[-1]['train_loss']:.4f} "
              f"val_roll_nll={val_nll['weighted_nll']:.4f} "
              f"({time.time() - t0:.0f}s)", flush=True)
        if val_nll["weighted_nll"] < best_nll:
            best_nll = val_nll["weighted_nll"]
            best_epoch = epoch
            best_state = {k: v.clone()
                          for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    model.eval()
    info = {"seed": seed, "best_epoch": best_epoch,
            "best_val_free_running_nll": best_nll,
            "history": history,
            "duration_seconds": round(time.time() - t0, 1)}
    CACHE.mkdir(parents=True, exist_ok=True)
    tmp = cache.with_suffix(".tmp")
    torch.save({"state": best_state, "info": info}, tmp)
    tmp.replace(cache)
    return model, info


# ---------------------------------------------------------------- stage B --
def generate_readout_data(member: Member, data: dict, trajectories: int,
                          seed: int) -> tuple[dict, np.ndarray]:
    """Generated-state readout samples + predictive-mean states.

    Labels are attached as targets only; features come solely from
    generated states / recurrent state / spread / last observed.
    """
    hist = data["seq"][:, :10]
    masks = data["masks"][:, :10]
    feats, horizon_idx, labels = [], [], []
    mean_states = np.zeros((len(hist), 10, 48), np.float64)
    for i in range(0, len(hist), 256):
        chunk_h, chunk_m = hist[i:i + 256], masks[i:i + 256]
        out = member.rollout_batch(
            chunk_h, chunk_m, horizon=10, mode="stochastic",
            trajectories=trajectories, seed=seed + i, return_h=True)
        states = out["states"]               # B,M,10,48
        mean_states[i:i + len(chunk_h)] = states.mean(1)
        spread = out["spread_by_step"]       # B,10,4
        for hi, k in enumerate(HORIZON_STEPS):
            b, m = states.shape[:2]
            h = torch.tensor(out["h_by_horizon"][k].reshape(b * m, -1))
            x_hat = torch.tensor(states[:, :, k - 1].reshape(b * m, 48))
            last = torch.tensor(
                out["last_observed"].reshape(b * m, 48))
            spread_k = torch.tensor(
                np.repeat(spread[:, k - 1][:, None, :], m, 1)
                .reshape(b * m, 4))
            feats.append(readout_features(
                member.dynamics, h, x_hat, last, spread_k).numpy())
            horizon_idx.append(np.full(b * m, hi, np.int64))
            lab = np.stack([
                np.repeat(data["sustained"][i:i + b, hi], m),
                np.repeat(data["onset"][i:i + b, hi], m),
                np.repeat(data["intensity"][i:i + b, hi], m)], 1)
            labels.append(lab)
    return ({"features": np.concatenate(feats).astype(np.float32),
             "horizon_idx": np.concatenate(horizon_idx),
             "labels": np.concatenate(labels).astype(np.float32)},
            mean_states.astype(np.float32))


def train_stage_b(seed: int, cfg: dict, dynamics: ProbabilisticGRU,
                  train: dict, cfg_hash: str
                  ) -> tuple[RiskReadout, dict, np.ndarray]:
    cache = CACHE / f"stage_b_seed{seed}_{cfg_hash[:12]}.pt"
    arch = cfg["architecture"]
    readout = RiskReadout(hidden=arch["gru_hidden"],
                          readout_hidden=tuple(arch["readout_hidden"]),
                          embedding_dim=arch["horizon_embedding"],
                          dropout=arch["dropout"])
    if cache.exists():
        payload = torch.load(cache, map_location="cpu", weights_only=True)
        readout.load_state_dict(payload["state"])
        readout.eval()
        print(f"stage B seed {seed}: cache hit", flush=True)
        mean_states = payload["train_mean_states"]
        if isinstance(mean_states, torch.Tensor):
            mean_states = mean_states.numpy()
        return readout, payload["info"], mean_states
    for p in dynamics.parameters():
        p.requires_grad_(False)
    dynamics.eval()
    member = Member(dynamics, None, seed=seed)
    t0 = time.time()
    data, mean_states = generate_readout_data(
        member, train, cfg["stage_b"]["trajectories_per_window"],
        seed=seed * 7919)
    print(f"stage B seed {seed}: generated {len(data['labels'])} "
          f"readout samples in {time.time() - t0:.0f}s", flush=True)
    torch.manual_seed(seed + 500_000)
    readout = RiskReadout(hidden=arch["gru_hidden"],
                          readout_hidden=tuple(arch["readout_hidden"]),
                          embedding_dim=arch["horizon_embedding"],
                          dropout=arch["dropout"])
    sb = cfg["stage_b"]
    opt = torch.optim.AdamW(readout.parameters(), lr=sb["lr"],
                            weight_decay=sb["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=sb["epochs"], eta_min=1e-4)
    feats = torch.tensor(data["features"])
    hidx = torch.tensor(data["horizon_idx"])
    labels = torch.tensor(data["labels"])
    pos_weights = []
    for col in (0, 1):  # sustained, onset: separate objectives
        prev = float(labels[:, col].mean())
        pos_weights.append(float(np.clip((1 - prev) / max(prev, 1e-4),
                                         1, 100)))
    pw = [torch.tensor(w) for w in pos_weights]
    history = []
    for epoch in range(sb["epochs"]):
        readout.train()
        gen = torch.Generator().manual_seed(seed * 10_000 + epoch)
        perm = torch.randperm(len(feats), generator=gen)
        tot = {"sustained": [], "onset": [], "intensity": []}
        for i in range(0, len(feats), sb["batch_size"]):
            idx = perm[i:i + sb["batch_size"]]
            opt.zero_grad()
            logits = readout(feats[idx], hidx[idx])
            loss_s = F.binary_cross_entropy_with_logits(
                logits[:, 0], labels[idx, 0], pos_weight=pw[0])
            loss_o = F.binary_cross_entropy_with_logits(
                logits[:, 1], labels[idx, 1], pos_weight=pw[1])
            loss_i = F.l1_loss(torch.sigmoid(logits[:, 2]),
                               labels[idx, 2])
            loss = loss_s + loss_o + sb["intensity_weight"] * loss_i
            loss.backward()
            opt.step()
            tot["sustained"].append(float(loss_s.detach()))
            tot["onset"].append(float(loss_o.detach()))
            tot["intensity"].append(float(loss_i.detach()))
        sched.step()
        history.append({"epoch": epoch,
                        **{k: float(np.mean(v)) for k, v in tot.items()}})
        print(f"stage B seed {seed} epoch {epoch} "
              f"sustained={history[-1]['sustained']:.4f} "
              f"onset={history[-1]['onset']:.4f} "
              f"intensity={history[-1]['intensity']:.4f}", flush=True)
    readout.eval()
    info = {"seed": seed, "pos_weights": {"sustained": pos_weights[0],
                                          "onset": pos_weights[1]},
            "readout_samples": int(len(labels)),
            "history": history,
            "duration_seconds": round(time.time() - t0, 1)}
    CACHE.mkdir(parents=True, exist_ok=True)
    tmp = cache.with_suffix(".tmp")
    torch.save({"state": readout.state_dict(), "info": info,
                "train_mean_states": torch.tensor(mean_states)}, tmp)
    tmp.replace(cache)
    return readout, info, mean_states


# ------------------------------------------------------------- evaluation --
def ensemble_val_rollout(ens: ProbabilisticGRUEnsemble, val: dict,
                         trajectories: int, seed: int = 20261226) -> dict:
    """Chunked val rollout: predictive mean, coverage, PIT, risk."""
    hist, masks = val["seq"][:, :10], val["masks"][:, :10]
    future = val["seq"][:, 10:]
    n = len(hist)
    mean_states = np.zeros((n, 10, 48), np.float64)
    risk = {name: np.zeros((n, len(ens.members), trajectories, 4),
                           np.float32)
            for name in ("sustained", "onset", "intensity")}
    spread_sum = np.zeros((10, 4))
    clip_rates = []
    levels = {50: (0.25, 0.75), 80: (0.10, 0.90), 95: (0.025, 0.975)}
    cover_hit = {lvl: np.zeros((4, 48)) for lvl in levels}
    cover_n = np.zeros(4)
    pit_hist = {g: np.zeros(10) for g in "ABCD"}
    for i in range(0, n, 128):
        chunk_h, chunk_m = hist[i:i + 128], masks[i:i + 128]
        r = ens.rollout(chunk_h, chunk_m, horizon=10,
                        mode="stochastic", trajectories=trajectories,
                        seed=seed + i)
        states = r.states  # B,members,traj,10,48
        b = len(chunk_h)
        mean_states[i:i + b] = states.mean(axis=(1, 2))
        spread_sum += r.spread_by_step.sum(0)
        clip_rates.append(r.clipping_rate)
        risk["sustained"][i:i + b] = r.sustained_risk
        risk["onset"][i:i + b] = r.onset_risk
        risk["intensity"][i:i + b] = r.intensity
        flat = states.reshape(b, -1, 10, 48)
        for hi, k in enumerate(HORIZON_STEPS):
            samples = flat[:, :, k - 1]              # B,S,48
            truth = future[i:i + b, k - 1]           # B,48
            for lvl, (lo_q, hi_q) in levels.items():
                lo = np.quantile(samples, lo_q, axis=1)
                hi_v = np.quantile(samples, hi_q, axis=1)
                cover_hit[lvl][hi] += ((truth >= lo)
                                        & (truth <= hi_v)).sum(0)
            cover_n[hi] += b
            pit = (samples <= truth[:, None, :]).mean(1)  # B,48
            for g, idx in GROUP_IDX.items():
                pit_hist[g] += np.histogram(
                    pit[:, idx].ravel(), bins=10,
                    range=(0, 1))[0]
    coverage = {}
    for lvl in levels:
        per_h = cover_hit[lvl] / cover_n[:, None]
        coverage[str(lvl)] = {
            "overall_by_horizon": {
                str(k): float(per_h[hi].mean())
                for hi, k in enumerate(HORIZON_STEPS)},
            "per_group_mean_over_horizons": {
                g: float(per_h[:, idx].mean())
                for g, idx in GROUP_IDX.items()},
        }
    return {
        "mean_states": mean_states.astype(np.float32),
        "risk": risk,
        "spread_by_step": (spread_sum / n).tolist(),
        "clipping_rate": float(np.mean(clip_rates)),
        "interval_coverage": coverage,
        "pit_histogram_per_group": {
            g: (pit_hist[g] / pit_hist[g].sum()).tolist()
            for g in pit_hist},
    }


def transition_metrics(mean_states: dict, data: dict,
                       train: dict, raw_mean: np.ndarray,
                       raw_std: np.ndarray) -> dict:
    """Compact-23 + full-48 MAE vs simple baselines (train-fit).

    mean_states: split -> challenger predictive-mean states
    (n, 10, 48). Baselines fit on train only; evaluated per split.
    Tau = train q75 of mean |compact change| per step (ADR-0077).
    """
    compact = list(COMPACT_IDX)

    def std_compact(x):
        return (x[..., compact] - raw_mean[compact]) / raw_std[compact]

    def std_full(x):
        return (x - raw_mean) / raw_std

    train_last = std_compact(train["seq"][:, 9])
    taus, damped_k, ridge_w, tod = {}, {}, {}, {}
    for step in range(1, 11):
        fut = std_compact(train["seq"][:, 9 + step])
        delta = np.abs(fut - train_last).mean(1)
        taus[step] = float(np.quantile(delta, 0.75))
        trans = delta > taus[step]
        best_k, best_mae = 0.0, float("inf")
        for k in np.arange(0.0, 0.51, 0.1):
            pred = train_last + k * (0.0 - train_last)
            mae = float(np.abs(pred[trans] - fut[trans]).mean())
            if mae < best_mae:
                best_k, best_mae = float(k), mae
        damped_k[step] = best_k
        ridge_w[step] = ridge_fit(train_last, fut)
        bins = tod_bin(train["target_minutes"][:, step - 1])
        tod[step] = tod_means(fut, bins, 48)[0]
    out = {"tau_train_q75": {str(k): v for k, v in taus.items()},
           "damped_k_train_chosen": {str(k): v
                                     for k, v in damped_k.items()},
           "splits": {}}
    for split, data_split in data.items():
        last = std_compact(data_split["seq"][:, 9])
        last_full = std_full(data_split["seq"][:, 9])
        per_step = {}
        for step in HORIZON_STEPS:
            fut = std_compact(data_split["seq"][:, 9 + step])
            fut_full = std_full(data_split["seq"][:, 9 + step])
            delta = np.abs(fut - last).mean(1)
            trans = delta > taus[step]
            bins = tod_bin(data_split["target_minutes"][:, step - 1])
            preds = {
                "probabilistic_gru": std_compact(
                    mean_states[split][:, step - 1]),
                "persistence": last,
                "damped_persistence": last + damped_k[step] * (0 - last),
                "train_mean": np.zeros_like(last),
                "time_of_day": tod[step][bins],
                "ridge_ar": ridge_predict(ridge_w[step], last),
            }
            rows = {}
            for name, pred in preds.items():
                err = np.abs(pred - fut).mean(1)
                rows[name] = {
                    "overall_mae": float(err.mean()),
                    "transition_mae": float(err[trans].mean()),
                    "quiet_mae": float(err[~trans].mean()),
                }
            full_pred = std_full(mean_states[split][:, step - 1])
            rows["probabilistic_gru"]["full48_overall_mae"] = float(
                np.abs(full_pred - fut_full).mean())
            rows["persistence"]["full48_overall_mae"] = float(
                np.abs(last_full - fut_full).mean())
            per_step[str(step)] = {
                "n": int(len(fut)), "transition_n": int(trans.sum()),
                "quiet_n": int((~trans).sum()), "predictors": rows}
        # Strongest simple baseline: lowest transition MAE, steps 1/2/4.
        baselines = ["persistence", "damped_persistence", "train_mean",
                     "time_of_day", "ridge_ar"]
        avg = {name: float(np.mean([
            per_step[str(s)]["predictors"][name]["transition_mae"]
            for s in (1, 2, 4)])) for name in baselines}
        challenger_avg = float(np.mean([
            per_step[str(s)]["predictors"]["probabilistic_gru"]
            ["transition_mae"] for s in (1, 2, 4)]))
        strongest = min(avg, key=avg.get)
        out["splits"][split] = {
            "per_step": per_step,
            "transition_mae_mean_steps_1_2_4": {
                **avg, "probabilistic_gru": challenger_avg},
            "strongest_simple_baseline": strongest,
            "relative_improvement_vs_strongest": float(
                (avg[strongest] - challenger_avg) / avg[strongest]),
        }
    return out


def risk_metrics(scores: np.ndarray, labels: np.ndarray) -> dict:
    """Per-horizon PR-AUC/ROC/F1@0.5/alarm/ECE/Brier + means."""
    per = {}
    for hi, k in enumerate(HORIZON_STEPS):
        y, p = labels[:, hi], scores[:, hi]
        pred = p >= 0.5
        tp = float((pred & (y > 0)).sum())
        fp = float((pred & (y == 0)).sum())
        fn = float((~pred & (y > 0)).sum())
        bins = np.clip((p * 10).astype(int), 0, 9)
        ece = 0.0
        for b in range(10):
            sel = bins == b
            if sel.any():
                ece += sel.mean() * abs(p[sel].mean() - y[sel].mean())
        per[str(k)] = {
            "pr_auc": float(average_precision_score(y, p)),
            "roc_auc": float(roc_auc_score(y, p)),
            "prevalence": float(y.mean()),
            "f1_at_0p5": float(2 * tp / max(2 * tp + fp + fn, 1)),
            "alarm_rate_at_0p5": float(pred.mean()),
            "ece": float(ece),
            "brier": float(np.mean((p - y) ** 2)),
        }
    return {"per_horizon_step": per,
            "mean_pr_auc": float(np.mean(
                [v["pr_auc"] for v in per.values()])),
            "mean_roc_auc": float(np.mean(
                [v["roc_auc"] for v in per.values()]))}


def lr_comparator(train: dict, val: dict, label_key: str) -> np.ndarray:
    """Matched LR: flattened 10x49, scaler train-only, per horizon."""
    def flat(data):
        hist = data["seq"][:, :10]
        mask = data["masks"][:, :10][:, :, None]
        return np.concatenate([hist, mask], 2).reshape(len(hist), -1)
    scaler = StandardScaler().fit(flat(train))
    x_train, x_val = scaler.transform(flat(train)), \
        scaler.transform(flat(val))
    scores = np.zeros_like(val[label_key], dtype=float)
    for hi in range(4):
        clf = LogisticRegression(solver="lbfgs",
                                 class_weight="balanced",
                                 max_iter=1000, random_state=42)
        clf.fit(x_train, train[label_key][:, hi].astype(int))
        scores[:, hi] = clf.predict_proba(x_val)[:, 1]
    return scores


def git_revision() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:
        return "unknown"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true",
                        help="1 seed, 2 epochs, no model/report write")
    parser.add_argument("--seeds", type=str, default="")
    args = parser.parse_args()
    torch.set_num_threads(2)  # small batches: more threads slower here
    t_start = time.time()
    cfg = load_config()
    cfg_hash = config_sha256(cfg)
    seeds = cfg["seeds"]
    epochs = cfg["stage_a"]["epochs"]
    if args.smoke:
        seeds, epochs = seeds[:1], 2
        cfg_hash = cfg_hash + "-smoke"
    if args.seeds:
        seeds = [int(s) for s in args.seeds.split(",")]
    print(f"config hash {cfg_hash[:16]} seeds {seeds} epochs {epochs}",
          flush=True)
    arrays = day_arrays(cfg)
    host_impute = arrays.pop("_host_impute_mean")
    train, val = windows(arrays, cfg, "train"), windows(arrays, cfg,
                                                        "val")
    print(f"windows train {len(train['seq'])} val {len(val['seq'])}",
          flush=True)
    train_states = np.concatenate(
        [arrays[d]["X"] for d in cfg["data"]["train_days"]])
    stats = FeatureStats.fit(train_states, host_impute)
    raw_mean = train_states.mean(0)
    raw_std = train_states.std(0)
    raw_std[raw_std < 1e-6] = 1.0

    members, stage_a_info, stage_b_info = [], {}, {}
    train_mean_states = []
    for seed in seeds:
        dynamics, info_a = train_stage_a(seed, cfg, stats, train, val,
                                         epochs, cfg_hash)
        readout, info_b, mean_states = train_stage_b(
            seed, cfg, dynamics, train, cfg_hash)
        members.append(Member(dynamics, readout, seed=seed))
        stage_a_info[str(seed)] = info_a
        stage_b_info[str(seed)] = info_b
        train_mean_states.append(mean_states)
    ens = ProbabilisticGRUEnsemble(members, version=cfg["version"])
    train_mean = np.mean(train_mean_states, 0)

    # One-step + free-running NLL on validation (Stage 1/2 evidence).
    nll_report = {}
    for member in members:
        nll_report[str(member.seed)] = {
            "one_step": one_step_nll(member.dynamics, val["seq"],
                                     val["masks"]),
            "free_running": free_running_nll(
                member.dynamics, val["seq"], val["masks"],
                trajectories=cfg["stage_a"]["val_rollout_trajectories"],
                seed=12345),
        }
    print("val NLL per seed:",
          {s: round(v["free_running"]["weighted_nll"], 4)
           for s, v in nll_report.items()}, flush=True)

    trajectories = cfg["inference"]["trajectories_per_member"]
    val_roll = ensemble_val_rollout(ens, val, trajectories)
    # Dev (train+val) transition surface for baseline naming (ADR-0077);
    # baselines fit on train only here -- sealed protocol refits on dev.
    dev_data = {
        "train": train, "val": val,
        "dev": {k: (np.concatenate([train[k], val[k]])
                    if isinstance(train[k], np.ndarray) else train[k])
                for k in train},
    }
    dev_mean = {"train": train_mean, "val": val_roll["mean_states"],
                "dev": np.concatenate([train_mean,
                                       val_roll["mean_states"]])}
    transitions = transition_metrics(dev_mean, dev_data, train,
                                     raw_mean, raw_std)

    sustained_scores = val_roll["risk"]["sustained"].mean(axis=(1, 2))
    onset_scores = val_roll["risk"]["onset"].mean(axis=(1, 2))
    intensity_scores = val_roll["risk"]["intensity"].mean(axis=(1, 2))
    lr_sustained = lr_comparator(train, val, "sustained")
    lr_onset = lr_comparator(train, val, "onset")
    risk = {
        "challenger_sustained": risk_metrics(sustained_scores,
                                             val["sustained"]),
        "lr_sustained": risk_metrics(lr_sustained, val["sustained"]),
        "challenger_onset_descriptive": risk_metrics(onset_scores,
                                                     val["onset"]),
        "lr_onset_context": risk_metrics(lr_onset, val["onset"]),
        "intensity_mae_by_horizon": {
            str(k): float(np.abs(intensity_scores[:, hi]
                                 - val["intensity"][:, hi]).mean())
            for hi, k in enumerate(HORIZON_STEPS)},
    }
    risk["sustained_pr_auc_diff_vs_lr"] = (
        risk["challenger_sustained"]["mean_pr_auc"]
        - risk["lr_sustained"]["mean_pr_auc"])

    # Uncertainty settings selected on validation (dev only):
    # trajectories/member by mean-risk stability; abstention width
    # threshold at the val q90 of risk q90-q10 width (~90% retained).
    flat_risk = val_roll["risk"]["sustained"].reshape(
        len(val["seq"]), len(members), trajectories, 4)
    stability = {}
    full = flat_risk.mean(axis=(1, 2))
    for m in (4, 8, 16, 32):
        if m <= trajectories:
            stability[str(m)] = float(np.abs(
                flat_risk[:, :, :m].mean(axis=(1, 2)) - full).mean())
    selected_m = next((m for m in (4, 8, 16, 32)
                       if stability.get(str(m), 1) < 0.005), trajectories)
    pooled = flat_risk.reshape(len(val["seq"]), -1, 4)
    width = (np.quantile(pooled, 0.9, axis=1)
             - np.quantile(pooled, 0.1, axis=1))
    abstention_width = float(np.quantile(width, 0.9))
    retained = width <= abstention_width
    retained_pr = []
    for hi in range(4):
        sel = retained[:, hi]
        if 0 < val["sustained"][sel, hi].sum() < sel.sum():
            retained_pr.append(float(average_precision_score(
                val["sustained"][sel, hi], sustained_scores[sel, hi])))
    uncertainty = {
        "spread_by_step_group_ABCD": val_roll["spread_by_step"],
        "spread_growth_step10_over_step1": float(
            np.mean(val_roll["spread_by_step"][-1])
            / max(np.mean(val_roll["spread_by_step"][0]), 1e-9)),
        "interval_coverage": val_roll["interval_coverage"],
        "pit_histogram_per_group": val_roll["pit_histogram_per_group"],
        "clipping_rate": val_roll["clipping_rate"],
        "trajectory_stability_mean_abs_risk_diff_vs_32": stability,
        "selected_trajectories_per_member": int(selected_m),
        "abstention_width_threshold_val_q90": abstention_width,
        "abstention_retained_fraction": float(retained.mean()),
        "retained_sustained_pr_auc_mean": (
            float(np.mean(retained_pr)) if retained_pr else None),
    }

    # Latency: single-window ensemble rollout p95 (CPU).
    lat = []
    for i in range(22):
        t0 = time.time()
        ens.rollout(val["seq"][i, :10], val["masks"][i, :10],
                    trajectories=trajectories, seed=i)
        lat.append(time.time() - t0)
    latency = {"single_window_rollout_seconds_median":
               float(np.median(lat[2:])),
               "single_window_rollout_seconds_p95":
               float(np.quantile(lat[2:], 0.95)),
               "trajectories_per_member": trajectories,
               "members": len(members)}

    if args.smoke:
        print(json.dumps({"smoke": True, "risk": risk["challenger_sustained"]["mean_pr_auc"],
                          "lr": risk["lr_sustained"]["mean_pr_auc"],
                          "transitions_val": transitions["splits"]["val"]["transition_mae_mean_steps_1_2_4"]},
                         indent=2))
        print(f"smoke done in {time.time() - t_start:.0f}s; "
              "no model/report written")
        return

    # Checkpoint + manifest (candidate only; registry untouched).
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    arch = cfg["architecture"]
    member_entries = []
    for member in members:
        fname = f"member_seed{member.seed}.pt"
        digest = save_member(
            MODEL_DIR / fname, member, stats, arch, seed=member.seed,
            extra={"stage_a_best_epoch":
                   stage_a_info[str(member.seed)]["best_epoch"],
                   "config_sha256": cfg_hash})
        member_entries.append({
            "seed": member.seed, "file": fname, "sha256": digest,
            "stage_a_best_epoch":
                stage_a_info[str(member.seed)]["best_epoch"],
            "stage_a_best_val_free_running_nll":
                stage_a_info[str(member.seed)]
                ["best_val_free_running_nll"],
        })
    manifest = {
        "version": cfg["version"],
        "status": "candidate_research_only_not_serving_default",
        "schema_version": cfg["schema_version"],
        "schema_sha256": schema_sha256(),
        "features": FEATURES,
        "mask_feature": "host_coverage_mask (conditioned, never generated)",
        "groups": {g: [FEATURES[i] for i in idx]
                   for g, idx in GROUP_IDX.items()},
        "architecture": arch,
        "config": cfg,
        "config_sha256": cfg_hash,
        "git_revision": git_revision(),
        "data_split": {"train_days": cfg["data"]["train_days"],
                       "val_days": cfg["data"]["val_days"],
                       "train_windows": int(len(train["seq"])),
                       "val_windows": int(len(val["seq"])),
                       "exposed_test_loaded": False,
                       "sealed_loaded": False},
        "transform_stats": stats.to_dict(),
        "raw_train_mean": raw_mean.tolist(),
        "raw_train_std": raw_std.tolist(),
        "members": member_entries,
        "abstention_risk_width": abstention_width,
        "selected_trajectories_per_member": int(selected_m),
        "thresholds": None,
        "caveats": [
            "Validation-selected checkpoint (free-running NLL) and "
            "uncertainty settings; no gate verdict (sealed stage later).",
            "No onset/early-warning or MITRE-stage claim.",
            "Champion sentinelnet-ens5-v1 untouched and still serving.",
        ],
    }
    (MODEL_DIR / "manifest.json").write_text(
        json.dumps(manifest, indent=2))

    report = {
        "protocol": ("ADR-0076/0077 Stages 1-3 dev build. Train days "
                     "fit, validation selects Stage A checkpoint + "
                     "uncertainty settings. Exposed test never loaded; "
                     "no sealed data; NO gate verdict."),
        "provenance": {
            "config_sha256": cfg_hash,
            "schema_sha256": schema_sha256(),
            "git_revision": git_revision(),
            "seeds": seeds,
            "checkpoint_sha256": {e["file"]: e["sha256"]
                                  for e in member_entries},
            "duration_seconds_total": round(time.time() - t_start, 1),
            "environment": {
                "python": platform.python_version(),
                "torch": torch.__version__,
                "numpy": np.__version__,
                "platform": platform.platform(),
                "torch_threads": torch.get_num_threads(),
            },
            "windows": {"train": int(len(train["seq"])),
                        "val": int(len(val["seq"]))},
        },
        "stage_a": stage_a_info,
        "stage_b": stage_b_info,
        "validation_nll_per_seed": nll_report,
        "validation_transition": transitions,
        "validation_risk": risk,
        "validation_uncertainty": uncertainty,
        "latency": latency,
    }
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(report, indent=2))
    print(json.dumps({
        "val_transition_steps_1_2_4":
            transitions["splits"]["val"]
            ["transition_mae_mean_steps_1_2_4"],
        "strongest_baseline_dev":
            transitions["splits"]["dev"]["strongest_simple_baseline"],
        "sustained_pr_auc_challenger":
            risk["challenger_sustained"]["mean_pr_auc"],
        "sustained_pr_auc_lr": risk["lr_sustained"]["mean_pr_auc"],
        "onset_pr_auc_challenger":
            risk["challenger_onset_descriptive"]["mean_pr_auc"],
        "spread_growth": uncertainty["spread_growth_step10_over_step1"],
        "selected_m": selected_m,
        "abstention_width": abstention_width,
        "latency_p95_s": latency["single_window_rollout_seconds_p95"],
    }, indent=2))
    print(f"wrote {MODEL_DIR}/manifest.json and {REPORT} "
          f"in {time.time() - t_start:.0f}s")


if __name__ == "__main__":
    main()
