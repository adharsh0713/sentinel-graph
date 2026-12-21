"""World model v2 training/evaluation (ADR-0041 predeclared).

Final training refuses to run until W1 packet merge is complete
(coverage 1.0 all 8 covered days). --smoke proves the code path on
aggregate+host with packet block zero-imputed; smoke output is
labelled and never a result. Locked protocol: 5/2/3, corrected
grid, 5 seeds, 60 epochs, val FPR<=5% thresholds, rollout steps
1/2/4/10. Resumable per-seed cache; run in foreground (detached
processes die in this VM). No promotion (owner rule 2026-12-19).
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
from scripts.benchmark_quiet_features import COVERED  # noqa: E402
from scripts.full_coverage_retrain import full_host_features  # noqa: E402
from scripts.packet_feature_retrain import packet_block  # noqa: E402
from src.pipeline.host_packet_features import FEATURES as HOST_FEATURES  # noqa: E402
from src.pipeline.packet_features import FEATURES as PACKET_FEATURES  # noqa: E402
from src.pipeline.world_model_v2 import (  # noqa: E402
    HORIZON_STEPS, WorldModelV2, dynamics_mae)

SEEDS = prog.SEEDS
HIST, FUT, EPOCHS = 10, 10, 60
FEATURE_NAMES = (list(FEATURES) + [f"host_{n}" for n in HOST_FEATURES]
                 + [f"packet_{n}" for n in PACKET_FEATURES]
                 + ["coverage_mask"])
CACHE = ROOT / "data/world_model_v2_cache"
COVERAGE_REPORT = ROOT / "reports/pcap_packet_coverage.json"


def packet_ready() -> tuple[bool, str]:
    """W1 trigger: coverage report 1.0 everywhere + merged arrays."""
    if not COVERAGE_REPORT.exists():
        return False, "no coverage report yet (W1 merge not done)"
    coverage = json.loads(COVERAGE_REPORT.read_text())
    incomplete = {d: v["coverage_fraction"]
                  for d, v in coverage["days"].items()
                  if v["coverage_fraction"] < 1.0}
    if incomplete:
        return False, f"packet coverage incomplete: {incomplete}"
    missing = [d for d in COVERED
               if not (ROOT / f"data/packet_features_full/{d}_packet_features.npy").exists()]
    if missing:
        return False, f"merged packet arrays missing: {missing}"
    return True, "packet coverage 1.0, merged arrays present"


def day_arrays(smoke: bool = False) -> dict[str, dict]:
    """Per-day (n,73) states: agg24+host24+packet24+mask."""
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
            if smoke:
                packet = np.zeros((len(states), len(PACKET_FEATURES)),
                                  np.float32)
            else:
                packet = packet_block(day, states)
            intensity = states["is_attack_mean"].to_numpy(dtype=np.float32)
            out[day] = {"X": np.concatenate([agg, host, packet, mask], 1),
                        "intensity": intensity,
                        "attack": (intensity > 0).astype(np.float32)}
    return out


def split_windows(arrays: dict, split: str) -> dict:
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
    out = {"seq": np.concatenate(seqs), "y": np.concatenate(ys),
           "r": np.concatenate(rs), "days": np.array(days),
           "onset": np.concatenate(onsets)}
    y20, r20 = [], []
    for day in prog.DAYS[split]:
        a = arrays[day]
        n = len(a["X"]) - (HIST + FUT) + 1
        for key, acc in (("attack", y20), ("intensity", r20)):
            acc.append(np.ascontiguousarray(
                np.lib.stride_tricks.sliding_window_view(
                    a[key], HIST + FUT)[:n]))
    out["y20"], out["r20"] = np.concatenate(y20), np.concatenate(r20)
    return out


def prepare(smoke: bool = False):
    arrays = day_arrays(smoke=smoke)
    splits = {s: split_windows(arrays, s) for s in prog.DAYS}
    dim = splits["train"]["seq"].shape[2]
    assert dim == 73, dim
    mean = splits["train"]["seq"].reshape(-1, dim).mean(0)
    std = splits["train"]["seq"].reshape(-1, dim).std(0)
    std[std < 1e-6] = 1.0
    prev = float(splits["train"]["y"].mean())
    pos_weight = float(np.clip((1 - prev) / max(prev, 1e-4), 1, 100))
    return splits, mean, std, pos_weight


def train_one(args) -> dict:
    seed, epochs, data = args
    CACHE.mkdir(parents=True, exist_ok=True)
    cache_path = CACHE / f"v2_seed{seed}.pkl"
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
    model = WorldModelV2()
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
            loss, _ = model.loss(x, y, r, pw, HIST)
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
                                     rv[i:i + 512], pw, HIST)
                vlosses.append(float(loss))
            score = float(np.mean(vlosses))
        history.append({"epoch": epoch, "val_loss": score})
        print("v2 seed", seed, "epoch", epoch, "val", round(score, 4),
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
    """Code-path proof only. NOT a result; packet block zero-imputed."""
    print("SMOKE ONLY (ADR-0041): packet block zero-imputed, "
          "1 seed, 1 epoch, subset. Never quote as a result.")
    splits, mean, std, pos_weight = prepare(smoke=True)
    for s, d in splits.items():
        print(s, d["seq"].shape, flush=True)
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
    model = WorldModelV2()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    dl = DataLoader(TensorDataset(xt, yt, rt), batch_size=256, shuffle=True)
    for x, y, r in dl:
        opt.zero_grad()
        loss, parts = model.loss(x, y, r, pw, HIST)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        print("smoke batch loss", round(float(loss.detach()), 4), parts, flush=True)
    model.eval()
    with torch.no_grad():
        out = model.forecast(norm(splits["test"]["seq"][:8, :HIST]))
    print("smoke forecast shapes",
          {k: tuple(v.shape) for k, v in out.items()})
    print("SMOKE OK — code path proven, no result claimed.")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--check", action="store_true",
                    help="print W1 trigger state as JSON and exit")
    args = ap.parse_args()
    ready, reason = packet_ready()
    if args.check:
        print(json.dumps({"ready": ready, "reason": reason}))
        return
    if args.smoke:
        smoke()
        return
    assert ready, f"refusing final v2 training: {reason}"

    t0 = time.time()
    splits, mean, std, pos_weight = prepare()
    for s, d in splits.items():
        print(s, d["seq"].shape, "prevalence h1",
              round(float(d["y"][:, 0].mean()), 3), flush=True)
    data = (splits, mean, std, pos_weight)

    import multiprocessing as mp
    with mp.get_context("fork").Pool(2) as pool:
        results = pool.map(train_one, [(s, EPOCHS, data) for s in SEEDS])
    runs = [prog.evaluate(r["pv"], r["pt"], splits["val"], splits["test"])
            for r in results]
    for seed, run in zip(SEEDS, runs):
        print("v2 seed", seed, "F1", round(run["mean_test_f1"], 4),
              "quiet", round(run["quiet_day_h1_f1_mean"], 4),
              "onsets", run["onsets"], flush=True)
    ensemble = prog.evaluate(np.mean([r["pv"] for r in results], 0),
                             np.mean([r["pt"] for r in results], 0),
                             splits["val"], splits["test"])
    print("v2 ENSEMBLE F1", round(ensemble["mean_test_f1"], 4),
          "quiet", round(ensemble["quiet_day_h1_f1_mean"], 4),
          "ECE", round(ensemble["mean_test_ece"], 4),
          "episodes", ensemble["alert_episodes_test_h1"],
          "onsets", ensemble["onsets"], flush=True)

    test = splits["test"]
    actual = np.nan_to_num((test["seq"][:, HIST:, :] - mean) / std)
    last = np.nan_to_num((test["seq"][:, HIST - 1, :] - mean) / std)
    predicted = np.mean([r["test_predicted_states"] for r in results], 0)
    dyn = dynamics_mae(predicted, actual, last)
    print("dynamics MAE", json.dumps(dyn, indent=1), flush=True)

    model_dir = ROOT / "models/world_model_v2"
    model_dir.mkdir(parents=True, exist_ok=True)
    for r in results:
        torch.save({k: torch.tensor(v) for k, v in r["state_dict"].items()},
                   model_dir / f"seed_{r['seed']}.pt")
    np.savez(model_dir / "normalisation.npz", mean=mean, std=std,
             feature_names=np.array(FEATURE_NAMES))

    packet_arms = None
    pkt_report = ROOT / "reports/packet_feature_retrain.json"
    if pkt_report.exists():
        packet_arms = json.loads(pkt_report.read_text()).get("decision_matrix")
    report = {
        "protocol": ("ADR-0041 predeclared. RSSM v2 latent dynamics, "
                     "aggregate24+host24+packet24+mask 73-feature states, "
                     "5/2/3, 5 seeds, 60 epochs, val FPR<=5% thresholds, "
                     "rollout steps 1/2/4/10 = 30/60/120/300s. "
                     "No promotion (final decision after all model tests)."),
        "comparators": {
            "gru_host_full_coverage": {"f1": 0.757, "quiet": 0.674,
                                       "onsets": "1/5", "episodes": 39},
            "sentinelnet_full_coverage": {"f1": 0.739, "quiet": 0.623,
                                          "onsets": "1/5", "episodes": 42},
            "champion": {"f1": 0.707, "quiet": 0.213,
                         "onsets": "0/5", "episodes": 16},
            "world_model_v1": {"f1": 0.685, "quiet": 0.620,
                               "onsets": "1/5", "episodes": 54},
            "w1_packet_arms": packet_arms},
        "decision_rows": [
            prog.decision_row("World model v2 RSSM rollout (ADR-0041)",
                              {"ensemble": ensemble})],
        "dynamics_state_mae_test": dyn,
        "seeds": list(SEEDS),
        **prog.summarise(runs),
        "ensemble": ensemble,
        "best_val_loss_per_seed": [r["best_val_loss"] for r in results],
        "runtime_seconds": round(time.time() - t0, 1),
    }
    (ROOT / "reports/world_model_v2.json").write_text(
        json.dumps(prog.strip_private(report), indent=2))
    print("wrote reports/world_model_v2.json",
          "runtime", report["runtime_seconds"], flush=True)


if __name__ == "__main__":
    main()
