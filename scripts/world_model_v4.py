"""World model v4 training/evaluation (ADR-0046 predeclared).

Fixes v3 blockers: two-stage training (dynamics-only stage A
epochs 0-39, frozen risk-head stage B epochs 40-59), checkpoint
selection on validation transition rollout MAE (stage A) and
validation mean-horizon ROC (stage B), live KL (no free-bits
floor), anchor-conditioned decoder. Locked protocol: 5/2/3,
5 seeds, val FPR<=5% thresholds, steps 1/2/4/10. Dynamics PASS
requires beating persistence AND damped persistence on the
transition subset at steps 1/2/4. Resumable per-seed cache;
foreground only. No promotion (owner rule 2026-12-19).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import scripts.programme_gru_host_own as prog  # noqa: E402
from scripts.world_model_v3 import (  # noqa: E402
    COMPACT_NAMES, FEATURE_NAMES, damped_k, prepare, transition_taus)
from src.pipeline.world_model_v4 import (  # noqa: E402
    COMPACT_IDX, HORIZON_STEPS, WorldModelV4, dynamics_report)

SEEDS = prog.SEEDS
HIST, FUT = 10, 10
STAGE_A_EPOCHS, STAGE_B_EPOCHS = 40, 20
CACHE = ROOT / "data/world_model_v4_cache"


def _norm_fn(mean, std):
    return lambda X: torch.tensor(  # noqa: E731
        np.nan_to_num((X - mean) / std), dtype=torch.float32)


def val_transition_mae(model, xv, taus) -> dict:
    """Validation transition-subset rollout MAE, steps 1/2/4/10."""
    model.eval()
    with torch.no_grad():
        preds = torch.cat([
            model.forecast(xv[i:i + 512, :HIST])["predicted_states"]
            for i in range(0, len(xv), 512)]).numpy()
    last = xv[:, HIST - 1][:, list(COMPACT_IDX)].numpy()
    out = {}
    for step in HORIZON_STEPS:
        fut = xv[:, HIST - 1 + step][:, list(COMPACT_IDX)].numpy()
        trans = np.abs(fut - last).mean(1) > taus[step]
        out[step] = {
            "model": float(np.abs(preds[trans, step - 1] - fut[trans]).mean()),
            "persistence": float(np.abs(last[trans] - fut[trans]).mean()),
            "n": int(trans.sum()),
        }
    out["score"] = float(np.mean([out[s]["model"] for s in (1, 2, 4)]))
    return out


def train_one(args) -> dict:
    seed, data, taus, dk = args
    CACHE.mkdir(parents=True, exist_ok=True)
    cache_path = CACHE / f"v4_seed{seed}.pkl"
    if cache_path.exists():
        import pickle
        print("cache hit", cache_path.name, flush=True)
        return pickle.loads(cache_path.read_bytes())
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    np.random.seed(seed)
    splits, mean, std, pos_weight = data
    norm = _norm_fn(mean, std)
    xt = norm(splits["train"]["seq"])
    xv, xe = norm(splits["val"]["seq"]), norm(splits["test"]["seq"])
    yt = torch.tensor(splits["train"]["y20"])
    rt = torch.tensor(splits["train"]["r20"])
    pw = torch.tensor(pos_weight, dtype=torch.float32)
    tau_t = torch.tensor([taus[s] for s in range(1, FUT + 1)],
                         dtype=torch.float32)
    model = WorldModelV4()
    train_dl = DataLoader(TensorDataset(xt, yt, rt), batch_size=256,
                          shuffle=True)
    history = []

    # Stage A: dynamics only, select on val transition MAE
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=STAGE_A_EPOCHS, eta_min=1e-4)
    best_a, best_state_a, best_epoch_a = float("inf"), None, -1
    for epoch in range(STAGE_A_EPOCHS):
        model.train()
        agg = {}
        for x, y, r in train_dl:
            opt.zero_grad()
            loss, parts = model.dynamics_loss(x, HIST, taus=tau_t)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            for k, v in parts.items():
                agg[k] = agg.get(k, 0.0) + v
        sched.step()
        agg = {k: v / len(train_dl) for k, v in agg.items()}
        vm = val_transition_mae(model, xv, taus)
        history.append({"stage": "A", "epoch": epoch, "train": agg,
                        "val_transition": {str(s): vm[s]
                                           for s in HORIZON_STEPS},
                        "val_transition_score": vm["score"]})
        print("v4 seed", seed, "A epoch", epoch, "state_huber",
              round(agg["rollout_state_huber"], 4), "kl",
              round(agg["kl"], 4), "val_trans_mae",
              round(vm["score"], 4), flush=True)
        if vm["score"] < best_a:
            best_a, best_epoch_a = vm["score"], epoch
            best_state_a = {k: v.clone()
                            for k, v in model.state_dict().items()}
    model.load_state_dict(best_state_a)
    val_dyn_best = val_transition_mae(model, xv, taus)
    print("v4 seed", seed, "stage A selected epoch", best_epoch_a,
          "val transition MAE", round(best_a, 4), flush=True)

    # Stage B: risk head only, select on val mean ROC
    for name, p in model.named_parameters():
        p.requires_grad = name.startswith("risk.")
    opt = torch.optim.AdamW(model.risk.parameters(), lr=1e-3,
                            weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=STAGE_B_EPOCHS, eta_min=1e-4)
    yv_h = splits["val"]["y"]
    best_b, best_state_b, best_epoch_b = -1.0, None, -1
    for epoch in range(STAGE_B_EPOCHS):
        model.eval()
        model.risk.train()
        for x, y, r in train_dl:
            opt.zero_grad()
            loss, _ = model.risk_loss(x, y, r, pw, HIST)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.risk.parameters(), 1.0)
            opt.step()
        sched.step()
        model.eval()
        with torch.no_grad():
            pv = torch.cat([
                model.forecast(xv[i:i + 512, :HIST])["horizon_risk"]
                for i in range(0, len(xv), 512)]).numpy()
        roc = float(np.mean([roc_auc_score(yv_h[:, i], pv[:, i])
                             for i in range(len(HORIZON_STEPS))]))
        history.append({"stage": "B", "epoch": epoch, "val_roc": roc})
        print("v4 seed", seed, "B epoch", epoch, "val_roc",
              round(roc, 4), flush=True)
        if roc > best_b:
            best_b, best_epoch_b = roc, epoch
            best_state_b = {k: v.clone()
                            for k, v in model.state_dict().items()}
    model.load_state_dict(best_state_b)
    model.eval()
    print("v4 seed", seed, "stage B selected epoch", best_epoch_b,
          "val ROC", round(best_b, 4), flush=True)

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
    result = {"seed": seed, "history": history,
              "stage_a_best_epoch": best_epoch_a,
              "stage_a_best_val_transition_mae": best_a,
              "stage_a_val_transition_at_best": {
                  str(s): val_dyn_best[s] for s in HORIZON_STEPS},
              "stage_b_best_epoch": best_epoch_b,
              "stage_b_best_val_roc": best_b,
              "state_dict": {k: v.numpy() for k, v in best_state_b.items()},
              "pv": pv["horizon_risk"], "pt": pt["horizon_risk"],
              "test_timeline": pt["risk_timeline"],
              "test_predicted_states": pt["predicted_states"]}
    import pickle
    tmp = cache_path.with_suffix(".tmp")
    tmp.write_bytes(pickle.dumps(result))
    tmp.replace(cache_path)
    return result


def smoke() -> None:
    """ADR-0046 sanity gate. NOT a result, never quote."""
    print("SMOKE GATE (ADR-0046): 1 seed, stage A 12 epochs. "
          "Never quote as a result.")
    splits, mean, std, pos_weight = prepare()
    taus = transition_taus(splits, mean, std)
    dk = damped_k(splits, mean, std, taus)
    print("taus", {k: round(taus[k], 4) for k in HORIZON_STEPS},
          "damped_k", dk, flush=True)
    norm = _norm_fn(mean, std)
    xt = norm(splits["train"]["seq"])
    xv = norm(splits["val"]["seq"])
    yt = torch.tensor(splits["train"]["y20"])
    rt = torch.tensor(splits["train"]["r20"])
    tau_t = torch.tensor([taus[s] for s in range(1, FUT + 1)],
                         dtype=torch.float32)
    last = xv[:, HIST - 1][:, list(COMPACT_IDX)].numpy()
    for step in HORIZON_STEPS:
        fut = xv[:, HIST - 1 + step][:, list(COMPACT_IDX)].numpy()
        trans = np.abs(fut - last).mean(1) > taus[step]
        damped = last * (1.0 - dk[step])
        print(f"val step {step}: persistence "
              f"{np.abs(last[trans]-fut[trans]).mean():.4f} damped "
              f"{np.abs(damped[trans]-fut[trans]).mean():.4f} "
              f"(k={dk[step]})", flush=True)
    torch.manual_seed(42)
    np.random.seed(42)
    model = WorldModelV4()
    vm0 = val_transition_mae(model, xv, taus)
    print("val transition before training:",
          {s: round(vm0[s]["model"], 4) for s in HORIZON_STEPS},
          flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=STAGE_A_EPOCHS, eta_min=1e-4)
    dl = DataLoader(TensorDataset(xt, yt, rt), batch_size=256, shuffle=True)
    best, best_epoch = float("inf"), -1
    for epoch in range(12):
        model.train()
        agg = {}
        for x, y, r in dl:
            opt.zero_grad()
            loss, parts = model.dynamics_loss(x, HIST, taus=tau_t)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            for k, v in parts.items():
                agg[k] = agg.get(k, 0.0) + v
        sched.step()
        agg = {k: v / len(dl) for k, v in agg.items()}
        vm = val_transition_mae(model, xv, taus)
        if vm["score"] < best:
            best, best_epoch = vm["score"], epoch
        print("gate epoch", epoch, "state_huber",
              round(agg["rollout_state_huber"], 4), "recon",
              round(agg["recon"], 4), "kl", round(agg["kl"], 4),
              "val_trans", {s: round(vm[s]["model"], 4)
                            for s in HORIZON_STEPS},
              "score", round(vm["score"], 4), flush=True)
    print("gate best epoch", best_epoch, "best val transition score",
          round(best, 4), flush=True)
    print("SMOKE GATE DONE — no result claimed.")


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
    print("taus", {k: round(v, 4) for k, v in taus.items()},
          "damped_k", dk, flush=True)
    data = (splits, mean, std, pos_weight)
    import multiprocessing as mp
    with mp.get_context("fork").Pool(2) as pool:
        results = pool.map(train_one, [(s, data, taus, dk) for s in SEEDS])
    runs = [prog.evaluate(r["pv"], r["pt"], splits["val"], splits["test"])
            for r in results]
    for seed, run, r in zip(SEEDS, runs, results):
        print("v4 seed", seed, "F1", round(run["mean_test_f1"], 4),
              "quiet", round(run["quiet_day_h1_f1_mean"], 4),
              "onsets", run["onsets"], "stageA_epoch",
              r["stage_a_best_epoch"], "stageB_epoch",
              r["stage_b_best_epoch"], flush=True)
    ensemble = prog.evaluate(np.mean([r["pv"] for r in results], 0),
                             np.mean([r["pt"] for r in results], 0),
                             splits["val"], splits["test"])
    print("v4 ENSEMBLE F1", round(ensemble["mean_test_f1"], 4),
          "quiet", round(ensemble["quiet_day_h1_f1_mean"], 4),
          "ECE", round(ensemble["mean_test_ece"], 4), "episodes",
          ensemble["alert_episodes_test_h1"], "onsets",
          ensemble["onsets"], flush=True)
    test = splits["test"]
    actual_full = np.nan_to_num(
        (test["seq"][:, HIST:, :48] - mean[:48]) / std[:48])
    last_full = np.nan_to_num(
        (test["seq"][:, HIST - 1, :48] - mean[:48]) / std[:48])
    predicted = np.mean([r["test_predicted_states"] for r in results], 0)
    dyn = dynamics_report(predicted, actual_full, last_full, taus,
                          test["y20"][:, HIST:], test["y20"][:, HIST - 1],
                          np.zeros(48), dk)
    print("dynamics", json.dumps(dyn, indent=1), flush=True)
    model_dir = ROOT / "models/world_model_v4"
    model_dir.mkdir(parents=True, exist_ok=True)
    for r in results:
        torch.save({k: torch.tensor(v) for k, v in r["state_dict"].items()},
                   model_dir / f"seed_{r['seed']}.pt")
    np.savez(model_dir / "normalisation.npz", mean=mean, std=std,
             feature_names=np.array(FEATURE_NAMES),
             compact_names=np.array(COMPACT_NAMES),
             compact_idx=np.array(COMPACT_IDX))
    report = {
        "protocol": ("ADR-0046 predeclared. RSSM v4, agg24+host24+mask, "
                     "compact 23-dim state, two-stage training (dynamics "
                     "40 epochs selected on val transition rollout MAE; "
                     "frozen risk head 20 epochs selected on val ROC), "
                     "live KL no free-bits floor, anchor-conditioned "
                     "decoder, 5/2/3, 5 seeds, val FPR<=5% thresholds, "
                     "steps 1/2/4/10. Dynamics PASS requires beating "
                     "persistence AND damped persistence on transition "
                     "subset at steps 1/2/4. No promotion."),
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
            "world_model_v3": {"f1": 0.685, "quiet": 0.659,
                               "onsets": "1/5", "episodes": 80},
            "world_model_v1": {"f1": 0.685, "quiet": 0.620,
                               "onsets": "1/5", "episodes": 54}},
        "decision_rows": [
            prog.decision_row("World model v4 RSSM rollout (ADR-0046)",
                              {"ensemble": ensemble})],
        "dynamics_state_mae_test": dyn,
        "seeds": list(SEEDS),
        "stage_a_best_epoch_per_seed": [r["stage_a_best_epoch"]
                                        for r in results],
        "stage_b_best_epoch_per_seed": [r["stage_b_best_epoch"]
                                        for r in results],
        "stage_a_best_val_transition_mae_per_seed": [
            r["stage_a_best_val_transition_mae"] for r in results],
        "kl_train_per_seed_epoch": [
            [h["train"]["kl"] for h in r["history"] if h["stage"] == "A"]
            for r in results],
        "val_transition_score_per_seed_epoch": [
            [h["val_transition_score"] for h in r["history"]
             if h["stage"] == "A"] for r in results],
        **prog.summarise(runs),
        "ensemble": ensemble,
        "runtime_seconds": round(time.time() - t0, 1),
    }
    (ROOT / "reports/world_model_v4.json").write_text(
        json.dumps(prog.strip_private(report), indent=2))
    print("wrote reports/world_model_v4.json", "runtime",
          report["runtime_seconds"], flush=True)


if __name__ == "__main__":
    main()
