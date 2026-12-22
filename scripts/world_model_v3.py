"""World model v3 training/evaluation (ADR-0044 predeclared).

Compact 23-dim moving predicted state, transition-weighted rollout
state loss, deterministic prior-mean rollout, packet block excluded.
Locked protocol: 5/2/3, corrected grid, 5 seeds, 60 epochs, val
FPR<=5% thresholds, rollout steps 1/2/4/10. Resumable per-seed
cache; run in foreground (detached processes die in this VM).
No promotion (owner rule 2026-12-19).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import scripts.programme_gru_host_own as prog  # noqa: E402
from scripts.benchmark_challengers import FEATURES  # noqa: E402
from scripts.world_model_v2 import day_arrays as day_arrays_v2  # noqa: E402
from src.pipeline.host_packet_features import FEATURES as HOST_FEATURES  # noqa: E402
from src.pipeline.world_model_v3 import (  # noqa: E402
    COMPACT_IDX, HORIZON_STEPS, WorldModelV3, dynamics_report)

SEEDS = prog.SEEDS
HIST, FUT, EPOCHS = 10, 10, 60
FEATURE_NAMES = (list(FEATURES) + [f"host_{n}" for n in HOST_FEATURES]
                 + ["coverage_mask"])
COMPACT_NAMES = [FEATURE_NAMES[i] for i in COMPACT_IDX]
CACHE = ROOT / "data/world_model_v3_cache"


def day_arrays() -> dict[str, dict]:
    """Per-day (n,49) states: agg24+host24+mask (packet excluded)."""
    out = {}
    for day, a in day_arrays_v2().items():
        X = np.concatenate([a["X"][:, :48], a["X"][:, 72:73]], 1)
        out[day] = {"X": X, "intensity": a["intensity"],
                    "attack": a["attack"]}
    return out


def split_windows(arrays: dict, split: str) -> dict:
    seqs, ys, rs, days, onsets = [], [], [], [], []
    y20, r20 = [], []
    for day in prog.DAYS[split]:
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
        days += [day] * n
        for key, acc in (("attack", y20), ("intensity", r20)):
            acc.append(np.ascontiguousarray(
                np.lib.stride_tricks.sliding_window_view(
                    a[key], HIST + FUT)[:n]))
    return {"seq": np.concatenate(seqs), "y": np.concatenate(ys),
            "r": np.concatenate(rs), "days": np.array(days),
            "onset": np.concatenate(onsets),
            "y20": np.concatenate(y20), "r20": np.concatenate(r20)}


def prepare():
    arrays = day_arrays()
    splits = {s: split_windows(arrays, s) for s in prog.DAYS}
    dim = splits["train"]["seq"].shape[2]
    assert dim == 49, dim
    mean = splits["train"]["seq"].reshape(-1, dim).mean(0)
    std = splits["train"]["seq"].reshape(-1, dim).std(0)
    std[std < 1e-6] = 1.0
    prev = float(splits["train"]["y"].mean())
    pos_weight = float(np.clip((1 - prev) / max(prev, 1e-4), 1, 100))
    return splits, mean, std, pos_weight


def transition_taus(splits, mean, std) -> dict[int, float]:
    """Validation q75 of mean |compact change from last observed|."""
    val = np.nan_to_num((splits["val"]["seq"] - mean) / std)
    last = val[:, HIST - 1][:, list(COMPACT_IDX)]
    taus = {}
    for step in range(1, FUT + 1):
        fut = val[:, HIST - 1 + step][:, list(COMPACT_IDX)]
        delta = np.abs(fut - last).mean(1)
        taus[step] = float(np.quantile(delta, 0.75))
    return taus


def damped_k(splits, mean, std, taus) -> dict[int, float]:
    """Validation-chosen damping k per horizon step (ADR-0044)."""
    val = np.nan_to_num((splits["val"]["seq"] - mean) / std)
    last = val[:, HIST - 1][:, list(COMPACT_IDX)]
    train_mean_c = np.zeros(len(COMPACT_IDX))  # standardised space
    out = {}
    for step in HORIZON_STEPS:
        fut = val[:, HIST - 1 + step][:, list(COMPACT_IDX)]
        trans = np.abs(fut - last).mean(1) > taus[step]
        best_k, best_mae = 0.0, float("inf")
        for k in np.arange(0.0, 0.51, 0.1):
            pred = last + k * (train_mean_c - last)
            mae = float(np.abs(pred[trans] - fut[trans]).mean())
            if mae < best_mae:
                best_k, best_mae = float(k), mae
        out[step] = best_k
    return out


def train_one(args) -> dict:
    seed, epochs, data, taus = args
    CACHE.mkdir(parents=True, exist_ok=True)
    cache_path = CACHE / f"v3_seed{seed}.pkl"
    if cache_path.exists():
        import pickle
        print("cache hit", cache_path.name, flush=True)
        return pickle.loads(cache_path.read_bytes())
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    np.random.seed(seed)
    splits, mean, std, pos_weight = data
    norm = lambda X: torch.tensor(  # noqa: E731
        np.nan_to_num((X - mean) / std), dtype=torch.float32)
    xt = norm(splits["train"]["seq"])
    xv, xe = norm(splits["val"]["seq"]), norm(splits["test"]["seq"])
    yt = torch.tensor(splits["train"]["y20"])
    rt = torch.tensor(splits["train"]["r20"])
    yv = torch.tensor(splits["val"]["y20"])
    rv = torch.tensor(splits["val"]["r20"])
    pw = torch.tensor(pos_weight, dtype=torch.float32)
    tau_t = torch.tensor([taus[s] for s in range(1, FUT + 1)],
                         dtype=torch.float32)
    model = WorldModelV3()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=epochs, eta_min=1e-4)
    train_dl = DataLoader(TensorDataset(xt, yt, rt), batch_size=256,
                          shuffle=True)
    best, best_state, history = float("inf"), None, []
    for epoch in range(epochs):
        model.train()
        for x, y, r in train_dl:
            opt.zero_grad()
            loss, _ = model.loss(x, y, r, pw, HIST, taus=tau_t)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()
        model.eval()
        with torch.no_grad():
            vlosses = []
            for i in range(0, len(xv), 512):
                torch.manual_seed(10_000 + epoch)
                loss, _ = model.loss(xv[i:i + 512], yv[i:i + 512],
                                     rv[i:i + 512], pw, HIST, taus=tau_t)
                vlosses.append(float(loss))
            score = float(np.mean(vlosses))
        history.append({"epoch": epoch, "val_loss": score})
        print("v3 seed", seed, "epoch", epoch, "val", round(score, 4),
              flush=True)
        if score < best:
            best = score
            best_state = {k: v.clone()
                          for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    model.eval()

    def predict(x):
        with torch.no_grad():
            outs = [model.forecast(x[i:i + 512, :HIST])
                    for i in range(0, len(x), 512)]
        return {
            "horizon_risk": torch.cat(
                [o["horizon_risk"] for o in outs]).numpy(),
            "risk_timeline": torch.cat(
                [o["risk_timeline"] for o in outs]).numpy(),
            "predicted_states": torch.cat(
                [o["predicted_states"] for o in outs]).numpy(),
        }

    pv, pt = predict(xv), predict(xe)
    result = {"seed": seed, "best_val_loss": best, "history": history,
              "state_dict": {k: v.numpy() for k, v in best_state.items()},
              "pv": pv["horizon_risk"], "pt": pt["horizon_risk"],
              "test_timeline": pt["risk_timeline"],
              "test_predicted_states": pt["predicted_states"]}
    import pickle
    tmp = cache_path.with_suffix(".tmp")
    tmp.write_bytes(pickle.dumps(result))
    tmp.replace(cache_path)
    return result


def smoke() -> None:
    """Code-path proof only. NOT a result."""
    print("SMOKE ONLY (ADR-0044): 1 seed, subset. Never quote as a result.")
    splits, mean, std, pos_weight = prepare()
    for s, d in splits.items():
        print(s, d["seq"].shape, flush=True)
    taus = transition_taus(splits, mean, std)
    print("taus", {k: round(v, 4) for k, v in taus.items()})
    print("damped_k", damped_k(splits, mean, std, taus))
    sub = {s: dict(d) for s, d in splits.items()}
    for key in ("seq", "y", "r", "y20", "r20", "days", "onset"):
        sub["train"][key] = sub["train"][key][:1024]
    torch.manual_seed(42)
    norm = lambda X: torch.tensor(  # noqa: E731
        np.nan_to_num((X - mean) / std), dtype=torch.float32)
    xt = norm(sub["train"]["seq"])
    yt = torch.tensor(sub["train"]["y20"])
    rt = torch.tensor(sub["train"]["r20"])
    pw = torch.tensor(pos_weight, dtype=torch.float32)
    tau_t = torch.tensor([taus[s] for s in range(1, FUT + 1)],
                         dtype=torch.float32)
    model = WorldModelV3()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    dl = DataLoader(TensorDataset(xt, yt, rt), batch_size=256, shuffle=True)
    for x, y, r in dl:
        opt.zero_grad()
        loss, parts = model.loss(x, y, r, pw, HIST, taus=tau_t)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        print("smoke batch loss", round(float(loss.detach()), 4), parts,
              flush=True)
    model.eval()
    with torch.no_grad():
        out = model.forecast(norm(splits["test"]["seq"][:8, :HIST]))
    print("smoke forecast shapes",
          {k: tuple(v.shape) for k, v in out.items()})
    print("SMOKE OK — code path proven, no result claimed.")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    if args.smoke:
        smoke()
        return

    t0 = time.time()
    splits, mean, std, pos_weight = prepare()
    for s, d in splits.items():
        print(s, d["seq"].shape, "prevalence h1",
              round(float(d["y"][:, 0].mean()), 3), flush=True)
    taus = transition_taus(splits, mean, std)
    dk = damped_k(splits, mean, std, taus)
    print("taus", {k: round(v, 4) for k, v in taus.items()}, "damped_k", dk,
          flush=True)
    data = (splits, mean, std, pos_weight)

    import multiprocessing as mp
    with mp.get_context("fork").Pool(2) as pool:
        results = pool.map(train_one,
                           [(s, EPOCHS, data, taus) for s in SEEDS])
    runs = [prog.evaluate(r["pv"], r["pt"], splits["val"], splits["test"])
            for r in results]
    for seed, run in zip(SEEDS, runs):
        print("v3 seed", seed, "F1", round(run["mean_test_f1"], 4),
              "quiet", round(run["quiet_day_h1_f1_mean"], 4),
              "onsets", run["onsets"], flush=True)
    ensemble = prog.evaluate(np.mean([r["pv"] for r in results], 0),
                             np.mean([r["pt"] for r in results], 0),
                             splits["val"], splits["test"])
    print("v3 ENSEMBLE F1", round(ensemble["mean_test_f1"], 4),
          "quiet", round(ensemble["quiet_day_h1_f1_mean"], 4),
          "ECE", round(ensemble["mean_test_ece"], 4),
          "episodes", ensemble["alert_episodes_test_h1"],
          "onsets", ensemble["onsets"], flush=True)

    test = splits["test"]
    actual_full = np.nan_to_num(
        (test["seq"][:, HIST:, :48] - mean[:48]) / std[:48])
    last_full = np.nan_to_num(
        (test["seq"][:, HIST - 1, :48] - mean[:48]) / std[:48])
    predicted = np.mean([r["test_predicted_states"] for r in results], 0)
    dyn = dynamics_report(
        predicted, actual_full, last_full, taus,
        test["y20"][:, HIST:], test["y20"][:, HIST - 1],
        np.zeros(48), dk)
    print("dynamics", json.dumps(dyn, indent=1), flush=True)

    model_dir = ROOT / "models/world_model_v3"
    model_dir.mkdir(parents=True, exist_ok=True)
    for r in results:
        torch.save({k: torch.tensor(v) for k, v in r["state_dict"].items()},
                   model_dir / f"seed_{r['seed']}.pt")
    np.savez(model_dir / "normalisation.npz", mean=mean, std=std,
             feature_names=np.array(FEATURE_NAMES),
             compact_names=np.array(COMPACT_NAMES),
             compact_idx=np.array(COMPACT_IDX))

    report = {
        "protocol": ("ADR-0044 predeclared. RSSM v3 latent dynamics, "
                     "aggregate24+host24+mask 49-feature input, compact "
                     "23-dim moving predicted state, transition-weighted "
                     "rollout state loss, deterministic mean rollout, "
                     "5/2/3, 5 seeds, 60 epochs, val FPR<=5% thresholds, "
                     "rollout steps 1/2/4/10 = 30/60/120/300s. Dynamics "
                     "criterion: beat persistence on transition subset "
                     "(val q75 delta) at steps 1/2/4. No promotion."),
        "compact_state_features": COMPACT_NAMES,
        "transition_taus_validation_q75": {str(k): v for k, v in taus.items()},
        "damped_k_validation": {str(k): v for k, v in dk.items()},
        "comparators": {
            "gru_host_full_coverage": {"f1": 0.757, "quiet": 0.674,
                                       "onsets": "1/5", "episodes": 39},
            "sentinelnet_full_coverage": {"f1": 0.739, "quiet": 0.623,
                                          "onsets": "1/5", "episodes": 42},
            "world_model_v2": {"f1": 0.732, "quiet": 0.656,
                               "onsets": "1/5", "episodes": 61},
            "champion": {"f1": 0.707, "quiet": 0.213,
                         "onsets": "0/5", "episodes": 16},
            "world_model_v1": {"f1": 0.685, "quiet": 0.620,
                               "onsets": "1/5", "episodes": 54}},
        "decision_rows": [
            prog.decision_row("World model v3 RSSM rollout (ADR-0044)",
                              {"ensemble": ensemble})],
        "dynamics_state_mae_test": dyn,
        "seeds": list(SEEDS),
        **prog.summarise(runs),
        "ensemble": ensemble,
        "best_val_loss_per_seed": [r["best_val_loss"] for r in results],
        "runtime_seconds": round(time.time() - t0, 1),
    }
    (ROOT / "reports/world_model_v3.json").write_text(
        json.dumps(prog.strip_private(report), indent=2))
    print("wrote reports/world_model_v3.json",
          "runtime", report["runtime_seconds"], flush=True)


if __name__ == "__main__":
    main()
