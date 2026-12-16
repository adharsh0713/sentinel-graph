"""Owner programme: complete GRU -> host -> own formulation (ADR-0024..0026).

Locked protocol throughout: corrected timestamps (ADR-0019), chronological
5/2/3 day splits, horizons 30/60/120/300s, per-horizon thresholds chosen on
validation at FPR<=5%, class-weighted BCE + 2*L1 intensity, 20 epochs,
train-only normalisation. Selection of configurations uses validation only;
test is evaluated once per reported config. No promotion/swap.

Phases (argv[1]): A (GRU ensemble + temporal resolutions + capacity grid),
B (host ablation/coverage/GNN), C (own formulation). Reports:
reports/gru_programme.json, reports/host_programme.json,
reports/own_formulation.json. Score caches under data/programme_cache/.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (average_precision_score, brier_score_loss,
                             f1_score, roc_auc_score)
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.benchmark_challengers import FEATURES, choose_threshold, metrics  # noqa: E402
from scripts.benchmark_multiseed import alert_episodes, mean_sd  # noqa: E402
from scripts.benchmark_quiet_features import COVERED, day_host_features  # noqa: E402
from src.pipeline.data_pipeline import build_day_states_chunked, load_config  # noqa: E402
from src.pipeline.host_packet_features import FEATURES as HOST_FEATURES  # noqa: E402

SEEDS = (42, 1, 7, 123, 2024)
DAYS = {
    "train": ["Wednesday-14-02-2018", "Thursday-15-02-2018", "Friday-16-02-2018",
              "Tuesday-20-02-2018", "Wednesday-21-02-2018"],
    "val": ["Thursday-22-02-2018", "Friday-23-02-2018"],
    "test": ["Wednesday-28-02-2018", "Thursday-01-03-2018", "Friday-02-03-2018"],
}
HORIZON_SECONDS = (30, 60, 120, 300)
CACHE = ROOT / "data/programme_cache"
CACHE.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------- data ----
def states_for(day: str, resolution: int) -> pd.DataFrame:
    if resolution == 30:
        return pd.read_parquet(
            ROOT / "data/states_unified" / f"{day}_TrafficForML_CICFlowMeter.parquet")
    out_dir = ROOT / f"data/states_res{resolution}"
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{day}.parquet"
    if path.exists():
        return pd.read_parquet(path)
    build_all_resolutions(day)
    return pd.read_parquet(path)


def build_all_resolutions(day: str) -> None:
    """One raw pass per day -> states at 5/10/15/60s (30s canonical exists).

    Reuses chunked cleaning; aggregates each chunk at every resolution and
    merges exactly (sums add, maxes max, means flow-count weighted), the
    same merge as build_day_states_chunked.
    """
    from src.pipeline.data_pipeline import (COLUMN_MAP, _normalize_column_name,
                                            aggregate_network_states, clean_flows,
                                            engineer_flow_features)
    resolutions = [r for r in (5, 10, 15, 60)
                   if not (ROOT / f"data/states_res{r}" / f"{day}.parquet").exists()]
    if not resolutions:
        return
    config = load_config(ROOT / "config/pipeline.yaml")
    dataset = config["dataset"]
    raw = ROOT / "data/raw/CIC-IDS2018" / f"{day}_TrafficForML_CICFlowMeter.csv"
    wanted = set(COLUMN_MAP)
    per_res = {r: [] for r in resolutions}
    reader = pd.read_csv(raw, low_memory=False, encoding="utf-8-sig",
                         chunksize=400_000,
                         usecols=lambda c: _normalize_column_name(c) in wanted)
    for raw_chunk in reader:
        flows, _ = clean_flows(
            raw_chunk, raw.name,
            day_first=bool(dataset.get("timestamp_day_first", True)),
            year_min=int(dataset.get("timestamp_year_min", 2018)),
            year_max=int(dataset.get("timestamp_year_max", 2019)),
            correct_12h=bool(dataset.get("timestamp_12h_correction", True)))
        flows = engineer_flow_features(flows)
        for r in resolutions:
            per_res[r].append(aggregate_network_states(flows, window_seconds=r))
    for r in resolutions:
        all_states = pd.concat(per_res[r], ignore_index=True)
        sum_cols = [c for c in all_states.columns if c.endswith("_sum")] + \
            ["flow_count", "attack_flow_count"]
        max_cols = [c for c in all_states.columns if c.endswith("_max")]
        mean_cols = [c for c in all_states.columns
                     if c.endswith("_mean") and c != "is_attack_mean"]
        grouped = all_states.groupby("timestamp", sort=True)
        merged = grouped[sum_cols].sum()
        for c in max_cols:
            merged[c] = grouped[c].max()
        weights = all_states["flow_count"].to_numpy(dtype=float)
        for c in mean_cols:
            weighted = all_states[c].fillna(0).to_numpy(dtype=float) * weights
            tmp = pd.DataFrame({"timestamp": all_states["timestamp"], "w": weighted})
            merged[c] = tmp.groupby("timestamp")["w"].sum() / \
                merged["flow_count"].replace(0, np.nan)
        merged = merged.reset_index()
        freq = f"{r}s"
        full = pd.date_range(merged["timestamp"].min(),
                             merged["timestamp"].max(), freq=freq, name="timestamp")
        merged = merged.set_index("timestamp").reindex(full).reset_index()
        empty = merged["flow_count"].isna() | merged["flow_count"].eq(0)
        feature_cols = [c for c in merged.columns if c not in
                        ("timestamp", "flow_count", "attack_flow_count",
                         "is_empty_window", "is_attack_mean")]
        merged.loc[empty, feature_cols] = 0.0
        merged["flow_count"] = merged["flow_count"].fillna(0).astype("int64")
        merged["attack_flow_count"] = merged["attack_flow_count"].fillna(0).astype("int64")
        merged["is_attack_mean"] = np.where(
            merged["flow_count"] > 0,
            merged["attack_flow_count"] / merged["flow_count"], 0.0)
        merged["is_empty_window"] = empty.to_numpy(dtype=bool)
        out_dir = ROOT / f"data/states_res{r}"
        out_dir.mkdir(parents=True, exist_ok=True)
        merged.to_parquet(out_dir / f"{day}.parquet", index=False)
        print("built states", day, r, len(merged), flush=True)


def horizon_steps(resolution: int) -> list[int]:
    # 60s states cannot express a 30s horizon; nearest step (60s) documented.
    return [max(1, round(s / resolution)) for s in HORIZON_SECONDS]


def sequences(states: pd.DataFrame, feature_names: list[str], seq_len: int,
              resolution: int) -> dict:
    frame = states.sort_values("timestamp").reset_index(drop=True)
    values = frame[feature_names].to_numpy(dtype=np.float32)
    intensity = frame["is_attack_mean"].to_numpy(dtype=np.float32)
    attack = (intensity > 0).astype(np.int8)
    steps = horizon_steps(resolution)
    max_h = max(steps)
    n = max(0, len(frame) - seq_len - max_h + 1)
    windows = np.lib.stride_tricks.sliding_window_view(
        values, (seq_len, len(feature_names)))[:, 0]
    X = np.ascontiguousarray(windows[:n])
    end = np.arange(n) + seq_len - 1
    y = np.column_stack([attack[end + h] for h in steps]).astype(np.float32)
    r = np.column_stack([intensity[end + h] for h in steps]).astype(np.float32)
    onset_next = ((attack[end + 1] == 1) & (attack[end] == 0)).astype(np.int8) \
        if n else np.empty(0, np.int8)
    return {"X": X, "y": y, "r": r, "onset": onset_next,
            "last_attack": attack[end],
            "onset_h": ((y == 1) & (attack[end][:, None] == 0)).astype(np.float32)}


def host_block(day: str, states30: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Host features + coverage mask on the 30s grid (ADR-0023 handling)."""
    if day in COVERED:
        return day_host_features(day, states30), np.ones(len(states30), np.float32)
    means = []
    for d in DAYS["train"]:
        if d in COVERED:
            means.append(day_host_features(d, states_for(d, 30)))
    host = np.tile(np.concatenate(means).mean(0), (len(states30), 1))
    return host.astype(np.float32), np.zeros(len(states30), np.float32)


def load_data(seq_len: int = 10, resolution: int = 30, augmented: bool = False,
              host_groups: list[str] | None = None) -> tuple[dict, dict, dict]:
    """host_groups: subset of HOST_FEATURES to keep (others mean-imputed)."""
    splits = {}
    for split, days in DAYS.items():
        parts = []
        for day in days:
            states = states_for(day, resolution)
            frame = states.copy()
            names = list(FEATURES)
            if augmented:
                states30 = states_for(day, 30)
                host, mask = host_block(day, states30)
                if host_groups is not None:
                    keep = [HOST_FEATURES.index(g) for g in host_groups]
                    means = []
                    for d in DAYS["train"]:
                        if d in COVERED:
                            means.append(day_host_features(d, states_for(d, 30)))
                    col_mean = np.concatenate(means).mean(0)
                    dropped = [j for j in range(len(HOST_FEATURES)) if j not in keep]
                    host = host.copy()
                    host[:, dropped] = col_mean[dropped]
                if resolution != 30:
                    # Map each finer/coarser state to its containing 30s bin.
                    # Real observed host features at coarser granularity,
                    # labelled as such; never interpolated values.
                    t0 = states30["timestamp"].iloc[0]
                    idx = ((states["timestamp"] - t0).dt.total_seconds()
                           // 30).astype(int).clip(0, len(states30) - 1).to_numpy()
                    host, mask = host[idx], mask[idx]
                for j, name in enumerate(HOST_FEATURES):
                    frame[f"host_{name}"] = host[:, j]
                frame["host_coverage_mask"] = mask
                names += [f"host_{n}" for n in HOST_FEATURES] + ["host_coverage_mask"]
            seq = sequences(frame, names, seq_len, resolution)
            seq["days"] = np.array([day] * len(seq["X"]))
            parts.append(seq)
        splits[split] = {k: np.concatenate([p[k] for p in parts])
                         for k in parts[0]}
    return splits["train"], splits["val"], splits["test"]


# --------------------------------------------------------------- models ----
class GRUForecaster(nn.Module):
    def __init__(self, input_dim=24, hidden_dim=64, dropout=0.2, layers=2):
        super().__init__()
        self.encoder = nn.GRU(input_dim, hidden_dim, num_layers=layers,
                              batch_first=True, dropout=dropout if layers > 1 else 0.0)
        self.risk_heads = nn.ModuleList([nn.Linear(hidden_dim, 1) for _ in range(4)])
        self.intensity_heads = nn.ModuleList(
            [nn.Sequential(nn.Linear(hidden_dim, 1), nn.Sigmoid()) for _ in range(4)])

    def forward(self, x):
        out, _ = self.encoder(x)
        z = out[:, -1]
        return (torch.cat([h(z) for h in self.risk_heads], 1),
                torch.cat([h(z) for h in self.intensity_heads], 1))


class SentinelNet(nn.Module):
    """Own formulation (Phase C): dual-stream delta-attention forecaster.

    Input channels split into aggregate (first 24) and host (rest, incl.
    coverage mask). Each stream sees [x, delta x] projected to d_model,
    encoded by a GRU; temporal attention pooling (learned query) replaces
    last-step readout; streams fused by concatenation + MLP heads.
    Ablation switches: use_delta, use_attention, dual_stream.
    Onset weighting lives in the loss, not the architecture.
    """

    def __init__(self, input_dim=49, agg_dim=24, d_model=48, hidden=64,
                 dropout=0.2, use_delta=True, use_attention=True,
                 dual_stream=True):
        super().__init__()
        self.agg_dim, self.use_delta = agg_dim, use_delta
        self.use_attention, self.dual_stream = use_attention, dual_stream
        mult = 2 if use_delta else 1
        if dual_stream:
            self.proj_agg = nn.Linear(agg_dim * mult, d_model)
            self.proj_host = nn.Linear((input_dim - agg_dim) * mult, d_model)
            self.gru_agg = nn.GRU(d_model, hidden, batch_first=True)
            self.gru_host = nn.GRU(d_model, hidden, batch_first=True)
            fused = hidden * 2
        else:
            self.proj = nn.Linear(input_dim * mult, d_model)
            self.gru = nn.GRU(d_model, hidden, batch_first=True)
            fused = hidden
        self.query = nn.Parameter(torch.randn(fused) * 0.1)
        self.fuse = nn.Sequential(nn.Linear(fused, hidden), nn.ReLU(),
                                  nn.Dropout(dropout))
        self.risk_heads = nn.ModuleList([nn.Linear(hidden, 1) for _ in range(4)])
        self.intensity_heads = nn.ModuleList(
            [nn.Sequential(nn.Linear(hidden, 1), nn.Sigmoid()) for _ in range(4)])

    def _augment(self, x):
        if not self.use_delta:
            return x
        delta = torch.cat([torch.zeros_like(x[:, :1]), x[:, 1:] - x[:, :-1]], 1)
        return torch.cat([x, delta], 2)

    def _pool(self, out):
        if not self.use_attention:
            return out[:, -1]
        scores = torch.einsum("bth,h->bt", out, self.query[:out.size(2)]) \
            / (out.size(2) ** 0.5)
        weights = torch.softmax(scores, 1)
        return torch.einsum("bt,bth->bh", weights, out)

    def forward(self, x):
        if self.dual_stream:
            a = self.gru_agg(self.proj_agg(self._augment(x[:, :, :self.agg_dim])))[0]
            h = self.gru_host(self.proj_host(self._augment(x[:, :, self.agg_dim:])))[0]
            # attention over fused per-step representations
            fused_steps = torch.cat([a, h], 2)
            z = self._pool(fused_steps) if self.use_attention else fused_steps[:, -1]
        else:
            out = self.gru(self.proj(self._augment(x)))[0]
            z = self._pool(out)
        z = self.fuse(z)
        return (torch.cat([hd(z) for hd in self.risk_heads], 1),
                torch.cat([hd(z) for hd in self.intensity_heads], 1))


# -------------------------------------------------------------- training ----
def train_model(factory, data, seed, epochs=20, onset_weight=0.0,
                train_stride=1, return_model=False):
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
    weights = 1.0 + onset_weight * torch.tensor(train_d["onset_h"], dtype=torch.float32)
    idx = torch.arange(0, len(xt), train_stride)
    model = factory(dim)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    train_dl = DataLoader(
        TensorDataset(xt[idx], torch.tensor(train_d["y"])[idx],
                      torch.tensor(train_d["r"])[idx], weights[idx]),
        batch_size=256, shuffle=True)
    val_dl = DataLoader(TensorDataset(xv, torch.tensor(val["y"]),
                                      torch.tensor(val["r"])), batch_size=256)
    best, best_state = float("inf"), None
    for _ in range(epochs):
        model.train()
        for x, y, r, w in train_dl:
            opt.zero_grad()
            logits, inten = model(x)
            bce = nn.functional.binary_cross_entropy_with_logits(
                logits, y, pos_weight=pw, reduction="none")
            loss = (bce * w).mean() + 2 * nn.functional.l1_loss(inten, r)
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
        pv = torch.cat([torch.sigmoid(model(xv[i:i + 1024])[0])
                        for i in range(0, len(xv), 1024)]).numpy()
        pt = torch.cat([torch.sigmoid(model(xe[i:i + 1024])[0])
                        for i in range(0, len(xe), 1024)]).numpy()
    if return_model:
        return pv, pt, model, mean, std
    return pv, pt


def ece(y, p, bins=10):
    edges = np.linspace(0, 1, bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (p > lo) & (p <= hi) if lo > 0 else (p >= lo) & (p <= hi)
        if mask.sum():
            total += mask.mean() * abs(y[mask].mean() - p[mask].mean())
    return float(total)


def evaluate(pv, pt, val, test, resolution=30):
    horizons = {}
    for i, sec in enumerate(HORIZON_SECONDS):
        thr, vfpr = choose_threshold(val["y"][:, i], pv[:, i])
        horizons[f"{sec}s"] = {
            "threshold": thr, "validation_threshold_fpr": vfpr,
            "validation_roc_auc": float(roc_auc_score(val["y"][:, i], pv[:, i])),
            "validation_f1_at_threshold": float(f1_score(
                val["y"][:, i], pv[:, i] >= thr, zero_division=0)),
            "test": metrics(test["y"][:, i], pt[:, i], thr),
            "test_ece_10bin": ece(test["y"][:, i], pt[:, i]),
            "test_brier": float(brier_score_loss(test["y"][:, i], pt[:, i])),
            "per_day_f1": {d: float(f1_score(
                test["y"][test["days"] == d, i],
                pt[test["days"] == d, i] >= thr, zero_division=0))
                for d in DAYS["test"]},
        }
    thr1 = horizons["30s"]["threshold"]
    total_onsets = caught = episodes = false_ep = 0
    trajectory = {}
    for offset_sec in (-60, -30, 0, 30, 60, 120):
        vals = []
        for day in DAYS["test"]:
            mask = np.where(test["days"] == day)[0]
            for oi in np.where(test["onset"][mask] == 1)[0]:
                j = oi + round(offset_sec / resolution)
                if 0 <= j < len(mask):
                    vals.append(float(pt[mask[j], 0]))
        trajectory[f"{offset_sec:+d}s"] = float(np.mean(vals)) if vals else None
    for day in DAYS["test"]:
        mask = test["days"] == day
        alert = pt[mask, 0] >= thr1
        ep, fep = alert_episodes(alert, test["y"][mask, 0])
        episodes += ep
        false_ep += fep
        onsets = np.where(test["onset"][mask] == 1)[0]
        total_onsets += len(onsets)
        caught += int(alert[onsets].sum()) if len(onsets) else 0
    return {
        "horizons": horizons,
        "mean_test_f1": float(np.mean([v["test"]["f1"] for v in horizons.values()])),
        "mean_test_fpr": float(np.mean([v["test"]["fpr"] for v in horizons.values()])),
        "mean_test_roc_auc": float(np.mean([v["test"]["roc_auc"] for v in horizons.values()])),
        "mean_test_pr_auc": float(np.mean([v["test"]["pr_auc"] for v in horizons.values()])),
        "mean_val_roc_auc": float(np.mean(
            [v["validation_roc_auc"] for v in horizons.values()])),
        "mean_val_f1": float(np.mean(
            [v["validation_f1_at_threshold"] for v in horizons.values()])),
        "mean_test_ece": float(np.mean([v["test_ece_10bin"] for v in horizons.values()])),
        "per_day_h1_f1": horizons["30s"]["per_day_f1"],
        "quiet_day_h1_f1_mean": float(np.mean(
            [horizons["30s"]["per_day_f1"][d] for d in DAYS["test"][:2]])),
        "onsets": {"total": int(total_onsets), "caught_at_or_before": int(caught)},
        "onset_risk_trajectory": trajectory,
        "alert_episodes_test_h1": int(episodes),
        "false_alert_episodes_h1": int(false_ep),
        "test_windows": int(len(test["y"])),
        "test_prevalence_h1": float(test["y"][:, 0].mean()),
    }


def summarise(runs):
    keys = ["mean_test_f1", "mean_test_fpr", "mean_test_roc_auc",
            "mean_test_pr_auc", "mean_val_roc_auc", "mean_val_f1",
            "mean_test_ece", "quiet_day_h1_f1_mean",
            "alert_episodes_test_h1", "false_alert_episodes_h1"]
    out = {k: mean_sd([r[k] for r in runs]) for k in keys}
    out["per_day_h1_f1"] = {d: mean_sd([r["per_day_h1_f1"][d] for r in runs])
                            for d in DAYS["test"]}
    out["onsets_caught_per_seed"] = [r["onsets"]["caught_at_or_before"] for r in runs]
    out["onsets_total"] = runs[0]["onsets"]["total"]
    out["onset_risk_trajectory_mean"] = {
        k: float(np.mean([r["onset_risk_trajectory"][k] for r in runs
                          if r["onset_risk_trajectory"][k] is not None]))
        for k in runs[0]["onset_risk_trajectory"]}
    out["runs"] = runs
    return out


def make_factory(spec):
    if spec["kind"] == "gru":
        return lambda d: GRUForecaster(d, spec.get("hidden", 64),
                                       spec.get("dropout", 0.2))
    return lambda d: SentinelNet(d, **spec.get("kwargs", {}))


def _run_one(args):
    spec, data, seed, kw = args
    torch.set_num_threads(1)
    return train_model(make_factory(spec), data, seed, **kw)


def run_seeds(spec, data, seeds=SEEDS, resolution=30, label="", **kw):
    import multiprocessing as mp
    runs, pvs, pts = [], [], []
    t0 = time.time()
    with mp.get_context("fork").Pool(min(4, len(seeds))) as pool:
        results = pool.map(_run_one, [(spec, data, s, kw) for s in seeds])
    for seed, (pv, pt) in zip(seeds, results):
        runs.append(evaluate(pv, pt, data[1], data[2], resolution))
        pvs.append(pv)
        pts.append(pt)
        print(label, "seed", seed, "F1", round(runs[-1]["mean_test_f1"], 4),
              "valROC", round(runs[-1]["mean_val_roc_auc"], 4),
              "quiet", round(runs[-1]["quiet_day_h1_f1_mean"], 4),
              "onsets", runs[-1]["onsets"], flush=True)
    print(label, f"wall {time.time() - t0:.0f}s", flush=True)
    ensemble = evaluate(np.mean(pvs, 0), np.mean(pts, 0), data[1], data[2], resolution)
    print(label, "ENSEMBLE F1", round(ensemble["mean_test_f1"], 4),
          "quiet", round(ensemble["quiet_day_h1_f1_mean"], 4),
          "ECE", round(ensemble["mean_test_ece"], 4),
          "episodes", ensemble["alert_episodes_test_h1"], flush=True)
    return {"seeds": list(seeds), **summarise(runs), "ensemble": ensemble,
            "_pv": np.mean(pvs, 0), "_pt": np.mean(pts, 0)}


def strip_private(obj):
    if isinstance(obj, dict):
        return {k: strip_private(v) for k, v in obj.items()
                if not k.startswith("_")}
    if isinstance(obj, list):
        return [strip_private(v) for v in obj]
    return obj


def decision_row(model, result):
    e = result.get("ensemble", result)
    return {"model": model, "f1": e["mean_test_f1"],
            "roc": e["mean_test_roc_auc"], "val_roc": e["mean_val_roc_auc"],
            "quiet": e["quiet_day_h1_f1_mean"],
            "onsets": f"{e['onsets']['caught_at_or_before']}/{e['onsets']['total']}",
            "ece": e["mean_test_ece"],
            "episodes": e["alert_episodes_test_h1"]}


def write_report(name, report):
    (ROOT / "reports" / name).write_text(json.dumps(strip_private(report), indent=2))
    print("wrote reports/" + name, flush=True)


# ---------------------------------------------------------------- phase A --
def phase_a():
    report = {"protocol": (
        "GRU programme. A1 seed-ensembles aggregate vs aggregate+host (30s, "
        "10 steps). A2 temporal resolutions 5/10/15/30/60s, constant-history "
        "(300s) and constant-steps (10) designs, 3-seed screening, top-2 by "
        "validation (mean val ROC + val F1) confirmed at 5 seeds; training "
        "anchor stride = max(1,30/res) for finer resolutions to hold sample "
        "count comparable, val/test evaluated on all windows. Horizons fixed "
        "30/60/120/300s (60s states: nearest step, 30s horizon becomes 60s). "
        "A3 hidden/dropout grid screened on validation only (3 seeds), best "
        "confirmed 5 seeds. Thresholds val FPR<=5% throughout; no test "
        "tuning; no promotion.")}
    # A1
    data_agg = load_data(10, 30, augmented=False)
    data_host = load_data(10, 30, augmented=True)
    report["a1_ensembles"] = {
        "gru_aggregate": run_seeds({"kind": "gru"}, data_agg,
                                   label="A1 gru-agg"),
        "gru_host": run_seeds({"kind": "gru"}, data_host,
                              label="A1 gru-host"),
    }
    # A2 screening
    configs = []
    for res in (5, 10, 15, 30, 60):
        configs.append((res, max(1, round(300 / res)), "constant_history_300s"))
        if round(300 / res) != 10:
            configs.append((res, 10, "constant_steps_10"))
    screening = {}
    for res, seq_len, design in configs:
        if res == 30 and seq_len == 10:
            screening[f"{res}s_x{seq_len}"] = {
                "resolution_seconds": res, "seq_len": seq_len, "design": design,
                "note": "identical to A1 gru_aggregate; 5-seed result reused",
                "mean_val_roc_auc": report["a1_ensembles"]["gru_aggregate"]["mean_val_roc_auc"],
                "mean_val_f1": report["a1_ensembles"]["gru_aggregate"]["mean_val_f1"],
                "mean_test_f1": report["a1_ensembles"]["gru_aggregate"]["mean_test_f1"],
                "quiet_day_h1_f1_mean": report["a1_ensembles"]["gru_aggregate"]["quiet_day_h1_f1_mean"],
                "onsets_caught_per_seed": report["a1_ensembles"]["gru_aggregate"]["onsets_caught_per_seed"],
                "onsets_total": report["a1_ensembles"]["gru_aggregate"]["onsets_total"],
                "onset_risk_trajectory_mean": report["a1_ensembles"]["gru_aggregate"]["onset_risk_trajectory_mean"],
            }
            continue
        data = load_data(seq_len, res, augmented=False)
        stride = max(1, round(30 / res)) if res < 30 else 1
        t0 = time.time()
        result = run_seeds({"kind": "gru"}, data, seeds=SEEDS[:3],
                           resolution=res, label=f"A2 {res}s x{seq_len}",
                           train_stride=stride)
        result.update({"resolution_seconds": res, "seq_len": seq_len,
                       "design": design, "history_seconds": res * seq_len,
                       "train_stride": stride,
                       "train_windows": int(len(data[0]["y"])),
                       "test_windows": int(len(data[2]["y"])),
                       "test_onsets_next_step": int(data[2]["onset"].sum()),
                       "runtime_seconds": round(time.time() - t0, 1)})
        screening[f"{res}s_x{seq_len}"] = result
    report["a2_resolution_screening_3seed"] = screening
    # top-2 by validation score, confirm 5 seeds (fresh full run)
    ranked = sorted(screening.items(),
                    key=lambda kv: kv[1]["mean_val_roc_auc"]["mean"]
                    + kv[1]["mean_val_f1"]["mean"], reverse=True)
    report["a2_validation_ranking"] = [
        {"config": k, "val_score": v["mean_val_roc_auc"]["mean"] + v["mean_val_f1"]["mean"]}
        for k, v in ranked]
    confirm = {}
    for name, cfg in ranked[:2]:
        if name == "30s_x10":
            confirm[name] = {"note": "5-seed result is A1 gru_aggregate"}
            continue
        res, seq_len = cfg["resolution_seconds"], cfg["seq_len"]
        data = load_data(seq_len, res, augmented=False)
        stride = max(1, round(30 / res)) if res < 30 else 1
        confirm[name] = run_seeds({"kind": "gru"}, data,
                                  resolution=res, label=f"A2-confirm {name}",
                                  train_stride=stride)
    report["a2_confirm_5seed"] = confirm
    # A3 capacity/dropout grid, validation screening
    grid = {}
    for hidden in (32, 64, 128):
        for dropout in (0.1, 0.2, 0.3):
            if hidden == 64 and dropout == 0.2:
                grid[f"h{hidden}_d{dropout}"] = {
                    "hidden": hidden, "dropout": dropout,
                    "note": "baseline; A1 gru_aggregate 5-seed reused",
                    "mean_val_roc_auc": report["a1_ensembles"]["gru_aggregate"]["mean_val_roc_auc"],
                    "mean_val_f1": report["a1_ensembles"]["gru_aggregate"]["mean_val_f1"],
                    "mean_test_f1": report["a1_ensembles"]["gru_aggregate"]["mean_test_f1"]}
                continue
            result = run_seeds(
                {"kind": "gru", "hidden": hidden, "dropout": dropout},
                data_agg, seeds=SEEDS[:3], label=f"A3 h{hidden} d{dropout}")
            result.update({"hidden": hidden, "dropout": dropout})
            grid[f"h{hidden}_d{dropout}"] = result
    report["a3_grid_screening_3seed"] = grid
    ranked_grid = sorted(grid.items(),
                         key=lambda kv: kv[1]["mean_val_roc_auc"]["mean"]
                         + kv[1]["mean_val_f1"]["mean"], reverse=True)
    report["a3_validation_ranking"] = [
        {"config": k, "val_score": v["mean_val_roc_auc"]["mean"] + v["mean_val_f1"]["mean"]}
        for k, v in ranked_grid]
    best_name, best_cfg = ranked_grid[0]
    if best_name == "h64_d0.2":
        report["a3_confirm_5seed"] = {"note": "baseline best on validation; A1 result stands",
                                      "best": best_name}
        report["best_gru_config"] = {"hidden": 64, "dropout": 0.2,
                                     "resolution_seconds": 30, "seq_len": 10}
    else:
        result = run_seeds(
            {"kind": "gru", "hidden": best_cfg["hidden"],
             "dropout": best_cfg["dropout"]},
            data_agg, label=f"A3-confirm {best_name}")
        report["a3_confirm_5seed"] = {"best": best_name, **result}
        report["best_gru_config"] = {"hidden": best_cfg["hidden"],
                                     "dropout": best_cfg["dropout"],
                                     "resolution_seconds": 30, "seq_len": 10}
    report["decision_rows"] = [
        decision_row("GRU aggregate ensemble", report["a1_ensembles"]["gru_aggregate"]),
        decision_row("GRU +host ensemble", report["a1_ensembles"]["gru_host"]),
    ] + [decision_row(f"GRU {k} (screen)", v)
         for k, v in screening.items() if "ensemble" in v]
    write_report("gru_programme.json", report)
    return report


# ---------------------------------------------------------------- phase B --
HOST_GROUPS = {
    "activity": ["log_active_src_hosts", "log_active_dst_hosts",
                 "log_distinct_src_all", "log_distinct_dst_all"],
    "novelty": ["log_new_src_hosts", "new_src_rate", "log_new_edges",
                "new_edge_rate"],
    "concentration_fan": ["log_edge_count", "log_fan_out_max", "log_fan_in_max",
                          "max_host_packet_share", "log_external_peers_max"],
    "flags": ["syn_ratio_host_max", "rst_ratio_host_max", "syn_noack_frac"],
    "ports": ["dst_port_entropy", "log_distinct_dst_ports",
              "rare_port_packet_frac", "log_rare_port_hosts"],
    "packet_shape_coverage": ["small_packet_frac", "burstiness_cv",
                              "log_coverage_packets", "coverage_ratio"],
}


def phase_b():
    gru = json.loads((ROOT / "reports/gru_programme.json").read_text())
    best = gru["best_gru_config"]
    report = {"protocol": (
        "Host phase. B1 best GRU config (Phase A, validation-selected) + host "
        "features, 5-seed ensemble; leave-one-group-out ablation 3 seeds "
        "(group mean-imputed, mask retained). B2 temporal GNN subset retrain "
        "5 seeds at 30s graph grid (host graph exists only at 30s; finer "
        "graph would need packet re-aggregation, documented). B3 coverage "
        "sensitivity by host-feature noise/masking resampling on ensemble "
        "inputs is not possible post-hoc, so coverage is probed by training "
        "with host block degraded toward train mean at fractions "
        "0/0.25/0.5/0.75 (simulating thinner coverage), 3 seeds. "
        "No promotion.")}
    data_host = load_data(10, 30, augmented=True)
    factory = {"kind": "gru", "hidden": best["hidden"],
               "dropout": best["dropout"]}
    report["b1_best_gru_host_ensemble"] = run_seeds(factory, data_host,
                                                    label="B1 best-gru-host")
    ablation = {}
    for group, members in HOST_GROUPS.items():
        keep = [f for f in HOST_FEATURES if f not in members]
        data = load_data(10, 30, augmented=True, host_groups=keep)
        ablation[f"without_{group}"] = run_seeds(
            factory, data, seeds=SEEDS[:3], label=f"B1 minus-{group}")
    report["b1_leave_one_group_out_3seed"] = ablation
    write_report("host_programme.json", report)
    report["host_groups"] = HOST_GROUPS
    # B3 coverage degradation: shrink host block toward covered-train mean
    degradation = {}
    for frac in (0.25, 0.5, 0.75):
        data = load_data(10, 30, augmented=True)
        degraded = []
        for split in data:
            X = split["X"].copy()
            host = X[:, :, 24:48]
            mean = data[0]["X"][:, :, 24:48].reshape(-1, 24).mean(0)
            X[:, :, 24:48] = mean + (1 - frac) * (host - mean)
            degraded.append({**split, "X": X})
        degradation[f"host_signal_removed_{frac}"] = run_seeds(
            factory, tuple(degraded), seeds=SEEDS[:3],
            label=f"B3 degrade-{frac}")
    report["b3_coverage_degradation_3seed"] = degradation
    write_report("host_programme.json", report)
    report["b2_gnn"] = gnn_multiseed()
    report["decision_rows"] = [
        decision_row("Best GRU +host ensemble", report["b1_best_gru_host_ensemble"]),
        decision_row("Temporal GNN subset ensemble", report["b2_gnn"]),
    ] + [decision_row(k.replace("_", " "), v)
         for k, v in ablation.items()]
    write_report("host_programme.json", report)
    return report


def gnn_multiseed(seeds=SEEDS):
    """Temporal GNN subset (ADR-0017/0018) retrained across seeds."""
    from scripts.benchmark_gnn import TemporalGNN, batch, metrics as gnn_metrics
    from scripts.benchmark_gnn import prepare, sequences as gnn_sequences
    train_days = ["Wednesday-14-02-2018", "Thursday-15-02-2018", "Friday-16-02-2018"]
    val_days, test_days = DAYS["val"], DAYS["test"]
    data = prepare(train_days + val_days + test_days)
    samples, targets, onsets, day_ids = {}, {}, {}, {}
    for split, days in (("train", train_days), ("val", val_days), ("test", test_days)):
        samples[split], tg, on, di = [], [], [], []
        for day in days:
            starts, t, o = gnn_sequences(data[day])
            samples[split] += [(day, int(s)) for s in starts]
            tg.append(t); on.append(o); di += [day] * len(starts)
        targets[split] = np.concatenate(tg)
        onsets[split] = np.concatenate(on)
        day_ids[split] = np.array(di)

    def predict(model, split):
        model.eval()
        out = []
        with torch.no_grad():
            for i in range(0, len(samples[split]), 32):
                feats, edges = batch(data, samples[split][i:i + 32], None, None)
                out.append(torch.sigmoid(model(feats, edges)).numpy())
        return np.concatenate(out)

    runs, pvs, pts = [], [], []
    for seed in seeds:
        torch.manual_seed(seed)
        np.random.seed(seed)
        model = TemporalGNN(data[train_days[0]]["node_features"].shape[2])
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
        y_train = torch.tensor(targets["train"].astype(np.float32))
        pos = y_train.mean(0).clamp(0.01, 0.99)
        loss_fn = nn.BCEWithLogitsLoss(pos_weight=(1 - pos) / pos)
        best_val, best_state = 1e9, None
        rng = np.random.default_rng(seed)
        for _ in range(20):
            model.train()
            order = rng.permutation(len(samples["train"]))
            for i in range(0, len(order), 32):
                idx = order[i:i + 32]
                feats, edges = batch(data, [samples["train"][j] for j in idx],
                                     None, None)
                loss = loss_fn(model(feats, edges), y_train[idx])
                opt.zero_grad(); loss.backward(); opt.step()
            val_p = predict(model, "val")
            val_loss = float(nn.BCELoss()(torch.tensor(val_p),
                                          torch.tensor(targets["val"].astype(np.float32))))
            if val_loss < best_val:
                best_val = val_loss
                best_state = {k: v.clone() for k, v in model.state_dict().items()}
        model.load_state_dict(best_state)
        pv, pt = predict(model, "val"), predict(model, "test")
        pvs.append(pv); pts.append(pt)
        val_d = {"y": targets["val"].astype(np.float32)}
        test_d = {"y": targets["test"].astype(np.float32),
                  "days": day_ids["test"], "onset": onsets["test"]}
        runs.append(evaluate(pv, pt, val_d, test_d))
        print("B2 gnn seed", seed, "F1", round(runs[-1]["mean_test_f1"], 4),
              "ROC", round(runs[-1]["mean_test_roc_auc"], 4), flush=True)
    val_d = {"y": targets["val"].astype(np.float32)}
    test_d = {"y": targets["test"].astype(np.float32),
              "days": day_ids["test"], "onset": onsets["test"]}
    ensemble = evaluate(np.mean(pvs, 0), np.mean(pts, 0), val_d, test_d)
    return {"coverage": "subset hosts ~23/440 per day, 3/2/3 days (Tue-20/Wed-21 "
                        "uncovered), 30s graph grid, same windows as champion",
            "seeds": list(seeds), **summarise(runs), "ensemble": ensemble}


# ---------------------------------------------------------------- phase C --
def phase_c():
    report = {"protocol": (
        "Own formulation SentinelNet: dual-stream (aggregate|host) delta-"
        "augmented GRU encoders, learned-query attention pooling, MLP fusion, "
        "onset-weighted BCE (weight 1+4*onset_h per horizon). Ablations remove "
        "one component each. 5 seeds, aggregate+host 30s x10, val FPR<=5% "
        "thresholds. No promotion; owner decides champion.")}
    data = load_data(10, 30, augmented=True)
    variants = {
        "sentinelnet_full": ({"kind": "sentinelnet"}, {"onset_weight": 4.0}),
        "no_delta": ({"kind": "sentinelnet", "kwargs": {"use_delta": False}},
                     {"onset_weight": 4.0}),
        "no_attention": ({"kind": "sentinelnet",
                          "kwargs": {"use_attention": False}},
                         {"onset_weight": 4.0}),
        "no_onset_weight": ({"kind": "sentinelnet"}, {"onset_weight": 0.0}),
        "single_stream": ({"kind": "sentinelnet",
                           "kwargs": {"dual_stream": False}},
                          {"onset_weight": 4.0}),
    }
    results = {}
    for name, (factory, kw) in variants.items():
        results[name] = run_seeds(factory, data, label=f"C {name}", **kw)
    report["variants"] = results
    # parameter count of full model
    model = SentinelNet(data[0]["X"].shape[2])
    report["sentinelnet_parameters"] = int(sum(p.numel() for p in model.parameters()))
    report["decision_rows"] = [decision_row(k.replace("_", " "), v)
                               for k, v in results.items()]
    write_report("own_formulation.json", report)
    return report


if __name__ == "__main__":
    phase = sys.argv[1].upper()
    {"A": phase_a, "B": phase_b, "C": phase_c}[phase]()
