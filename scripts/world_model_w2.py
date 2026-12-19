"""Phase W2 world-model training/evaluation (ADR-0039 predeclared).

RSSM latent dynamics on full-coverage aggregate+host 49-feature
states. Locked protocol identical to prior arms: 5/2/3, corrected
grid, 5 seeds, 20 epochs, val FPR<=5% thresholds, horizons
30/60/120/300s read off prior-rollout steps 1/2/4/10.
Primary arm + predeclared no-rollout-loss ablation.
Writes reports/world_model_w2.json; saves ensemble members to
models/world_model_w2/. No promotion (owner decision, ADR-0033).
"""
from __future__ import annotations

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
from scripts.benchmark_quiet_features import COVERED  # noqa: E402
from scripts.full_coverage_retrain import full_host_features  # noqa: E402
from src.pipeline.host_packet_features import FEATURES as HOST_FEATURES  # noqa: E402
from src.pipeline.world_model import HORIZON_STEPS, WorldModel  # noqa: E402

SEEDS = prog.SEEDS
HIST, FUT = 10, 10
FEATURE_NAMES = list(FEATURES) + [f"host_{n}" for n in HOST_FEATURES] \
    + ["host_coverage_mask"]


def day_arrays() -> dict[str, dict]:
    """Per-day (n,49) states + attack/intensity, full-coverage host."""
    out = {}
    covered_train = [d for d in prog.DAYS["train"] if d in COVERED]
    host_means = np.concatenate(
        [full_host_features(d, prog.states_for(d, 30))
         for d in covered_train]).mean(0)
    for days in prog.DAYS.values():
        for day in days:
            states = prog.states_for(day, 30)
            agg = states[list(FEATURES)].to_numpy(dtype=np.float32)
            if day in COVERED:
                host = full_host_features(day, states)
                mask = np.ones((len(states), 1), np.float32)
            else:
                host = np.tile(host_means, (len(states), 1)).astype(np.float32)
                mask = np.zeros((len(states), 1), np.float32)
            intensity = states["is_attack_mean"].to_numpy(dtype=np.float32)
            out[day] = {"X": np.concatenate([agg, host, mask], 1),
                        "intensity": intensity,
                        "attack": (intensity > 0).astype(np.float32)}
    return out


def split_windows(arrays: dict, split: str) -> dict:
    """20-state sequences; eval dict matches prog.evaluate windows."""
    seqs, ys, rs, days, onsets = [], [], [], [], []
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
    return {"seq": np.concatenate(seqs), "y": np.concatenate(ys),
            "r": np.concatenate(rs), "days": np.array(days),
            "onset": np.concatenate(onsets)}


def state_labels(arrays: dict, split: str) -> tuple[np.ndarray, np.ndarray]:
    """Per-sequence 20-step attack/intensity for dynamics supervision."""
    ys, rs = [], []
    for day in prog.DAYS[split]:
        a = arrays[day]
        n = len(a["X"]) - (HIST + FUT) + 1
        for key, acc in (("attack", ys), ("intensity", rs)):
            win = np.lib.stride_tricks.sliding_window_view(
                a[key], HIST + FUT)[:n]
            acc.append(np.ascontiguousarray(win))
    return np.concatenate(ys), np.concatenate(rs)


CACHE = ROOT / "data/world_model_cache"


def train_one(args) -> dict:
    seed, rollout_weight, data = args
    CACHE.mkdir(parents=True, exist_ok=True)
    cache_path = CACHE / f"rw{rollout_weight}_seed{seed}.pkl"
    if cache_path.exists():
        import pickle
        print("cache hit", cache_path.name, flush=True)
        return pickle.loads(cache_path.read_bytes())
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    np.random.seed(seed)
    train_d, val, test, mean, std, pos_weight = data
    norm = lambda X: torch.tensor(  # noqa: E731
        np.nan_to_num((X - mean) / std), dtype=torch.float32)
    xt, xv, xe = norm(train_d["seq"]), norm(val["seq"]), norm(test["seq"])
    yt = torch.tensor(train_d["y20"]); rt = torch.tensor(train_d["r20"])
    yv = torch.tensor(val["y20"]); rv = torch.tensor(val["r20"])
    pw = torch.tensor(pos_weight, dtype=torch.float32)
    model = WorldModel(input_dim=xt.shape[2])
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    train_dl = DataLoader(TensorDataset(xt, yt, rt), batch_size=256,
                          shuffle=True)
    best, best_state, history = float("inf"), None, []
    for epoch in range(20):
        model.train()
        for x, y, r in train_dl:
            opt.zero_grad()
            loss, _ = model.loss(x, y, r, pw, rollout_weight, HIST)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        model.eval()
        with torch.no_grad():
            vlosses, parts = [], {}
            for i in range(0, len(xv), 512):
                # deterministic val loss: posterior/prior means via
                # sample=False path is not in loss(); seed fixed per
                # epoch so selection noise is bounded and comparable
                torch.manual_seed(10_000 + epoch)
                loss, p = model.loss(xv[i:i + 512], yv[i:i + 512],
                                     rv[i:i + 512], pw, rollout_weight, HIST)
                vlosses.append(float(loss))
                for k, v in p.items():
                    parts[k] = parts.get(k, 0.0) + v
            score = float(np.mean(vlosses))
        history.append({"epoch": epoch, "val_loss": score})
        print("rw", rollout_weight, "seed", seed, "epoch", epoch,
              "val", round(score, 4), flush=True)
        if score < best:
            best = score
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    model.eval()

    def predict(x):
        with torch.no_grad():
            outs = [model.forecast(x[i:i + 512, :HIST])
                    for i in range(0, len(x), 512)]
        return {
            "horizon_risk": torch.cat([o["horizon_risk"] for o in outs]).numpy(),
            "risk_timeline": torch.cat(
                [o["risk_timeline"] for o in outs]).numpy(),
            "predicted_states": torch.cat(
                [o["predicted_states"] for o in outs]).numpy(),
        }

    pv, pt = predict(xv), predict(xe)
    result = {"seed": seed, "rollout_weight": rollout_weight,
            "best_val_loss": best, "history": history,
            "state_dict": {k: v.numpy() for k, v in best_state.items()},
            "pv": pv["horizon_risk"], "pt": pt["horizon_risk"],
            "test_timeline": pt["risk_timeline"],
            "test_predicted_states": pt["predicted_states"]}
    import pickle
    tmp = cache_path.with_suffix(".tmp")
    tmp.write_bytes(pickle.dumps(result))
    tmp.replace(cache_path)
    return result


def dynamics_mae(results: list[dict], test: dict, mean, std) -> dict:
    """Decoded rollout state MAE vs persistence, standardised space."""
    actual = np.nan_to_num((test["seq"][:, HIST:, :] - mean) / std)
    persist = np.nan_to_num((test["seq"][:, HIST - 1:HIST, :] - mean) / std)
    out = {}
    for step in (1, 2, 4, 10):
        i = step - 1
        model_mae = float(np.mean([
            np.abs(r["test_predicted_states"][:, i, :] - actual[:, i, :]).mean()
            for r in results]))
        persist_mae = float(np.abs(persist[:, 0, :] - actual[:, i, :]).mean())
        out[f"step_{step}"] = {"world_model_mae": model_mae,
                               "persistence_mae": persist_mae,
                               "beats_persistence": model_mae < persist_mae}
    return out


def attribution_example(results, test, mean, std) -> dict:
    """Gradient x input for one sustained-attack test window (seed 42)."""
    model = WorldModel(input_dim=len(FEATURE_NAMES))
    model.load_state_dict({k: torch.tensor(v)
                           for k, v in results[0]["state_dict"].items()})
    model.eval()
    idx = int(np.argmax(test["y"].sum(1) + test["r"].sum(1)))
    hist = torch.tensor(
        np.nan_to_num((test["seq"][idx:idx + 1, :HIST, :] - mean) / std),
        dtype=torch.float32, requires_grad=True)
    out = model.forecast(hist)
    per_horizon = {}
    for j, sec in enumerate((30, 60, 120, 300)):
        grad = torch.autograd.grad(out["horizon_risk"][0, j], hist,
                                   retain_graph=True)[0]
        attr = (grad * hist.detach())[0].numpy()  # (10, 49)
        feat = np.abs(attr).sum(0)
        top = np.argsort(feat)[::-1][:6]
        per_horizon[f"{sec}s"] = {
            "risk": float(out["horizon_risk"][0, j].detach()),
            "top_features": [{"feature": FEATURE_NAMES[t],
                              "attribution": float(attr[:, t].sum())}
                             for t in top]}
    return {"window_day": str(test["days"][idx]),
            "window_index_in_split": idx,
            "method": "gradient x input (not SHAP)",
            "risk_timeline_10_steps": [float(v) for v in
                                       out["risk_timeline"][0].detach()],
            "horizons": per_horizon}


def main() -> None:
    t0 = time.time()
    arrays = day_arrays()
    splits = {s: split_windows(arrays, s) for s in prog.DAYS}
    for s, d in splits.items():
        d["y20"], d["r20"] = state_labels(arrays, s)
        print(s, d["seq"].shape, "prevalence h1",
              round(float(d["y"][:, 0].mean()), 3), flush=True)
    dim = splits["train"]["seq"].shape[2]
    mean = splits["train"]["seq"].reshape(-1, dim).mean(0)
    std = splits["train"]["seq"].reshape(-1, dim).std(0)
    std[std < 1e-6] = 1.0
    # pos_weight scalar per ADR-0039 loss (mean horizon prevalence)
    prev = float(splits["train"]["y"].mean())
    pos_weight = float(np.clip((1 - prev) / max(prev, 1e-4), 1, 100))
    data = (splits["train"], splits["val"], splits["test"],
            mean, std, pos_weight)

    import multiprocessing as mp
    arms = {}
    for name, rw in (("world_model", 1.0), ("world_model_no_rollout_loss", 0.0)):
        with mp.get_context("fork").Pool(2) as pool:
            results = pool.map(train_one, [(s, rw, data) for s in SEEDS])
        runs = [prog.evaluate(r["pv"], r["pt"], splits["val"], splits["test"])
                for r in results]
        for seed, run in zip(SEEDS, runs):
            print(name, "seed", seed, "F1", round(run["mean_test_f1"], 4),
                  "valROC", round(run["mean_val_roc_auc"], 4),
                  "quiet", round(run["quiet_day_h1_f1_mean"], 4),
                  "onsets", run["onsets"], flush=True)
        ensemble = prog.evaluate(np.mean([r["pv"] for r in results], 0),
                                 np.mean([r["pt"] for r in results], 0),
                                 splits["val"], splits["test"])
        print(name, "ENSEMBLE F1", round(ensemble["mean_test_f1"], 4),
              "quiet", round(ensemble["quiet_day_h1_f1_mean"], 4),
              "ECE", round(ensemble["mean_test_ece"], 4),
              "episodes", ensemble["alert_episodes_test_h1"],
              "onsets", ensemble["onsets"], flush=True)
        arms[name] = {"results": results, "runs": runs, "ensemble": ensemble}

    primary = arms["world_model"]
    dyn = dynamics_mae(primary["results"], splits["test"], mean, std)
    print("dynamics MAE", json.dumps(dyn, indent=1), flush=True)

    # Save primary ensemble members for console/research serving.
    model_dir = ROOT / "models/world_model_w2"
    model_dir.mkdir(parents=True, exist_ok=True)
    for r in primary["results"]:
        torch.save({k: torch.tensor(v) for k, v in r["state_dict"].items()},
                   model_dir / f"seed_{r['seed']}.pt")
    np.savez(model_dir / "normalisation.npz", mean=mean, std=std,
             feature_names=np.array(FEATURE_NAMES))

    report = {
        "protocol": ("ADR-0039 predeclared. RSSM latent dynamics, "
                     "aggregate+host full-coverage 49-feature states, "
                     "5/2/3, 5 seeds, 20 epochs, val FPR<=5% thresholds, "
                     "rollout steps 1/2/4/10 = 30/60/120/300s. "
                     "No promotion."),
        "comparators": {
            "gru_host_full_coverage": {"f1": 0.757, "quiet": 0.674,
                                       "onsets": "1/5", "episodes": 39},
            "sentinelnet_full_coverage": {"f1": 0.739, "quiet": 0.623,
                                          "onsets": "1/5", "episodes": 42},
            "champion": {"f1": 0.707, "quiet": 0.213,
                         "onsets": "0/5", "episodes": 16},
            "logistic_baseline": {"f1": 0.012}},
        "decision_rows": [
            prog.decision_row("World model RSSM rollout (W2)",
                              {"ensemble": primary["ensemble"]}),
            prog.decision_row(
                "World model no-rollout-loss ablation",
                {"ensemble": arms["world_model_no_rollout_loss"]["ensemble"]}),
        ],
        "dynamics_state_mae_test": dyn,
        "attribution_example": attribution_example(
            primary["results"], splits["test"], mean, std),
        "arms": {name: {"seeds": list(SEEDS),
                        **prog.summarise(arm["runs"]),
                        "ensemble": arm["ensemble"],
                        "best_val_loss_per_seed": [
                            r["best_val_loss"] for r in arm["results"]]}
                 for name, arm in arms.items()},
        "runtime_seconds": round(time.time() - t0, 1),
    }
    (ROOT / "reports/world_model_w2.json").write_text(
        json.dumps(prog.strip_private(report), indent=2))
    print("wrote reports/world_model_w2.json",
          "runtime", report["runtime_seconds"], flush=True)


if __name__ == "__main__":
    main()
