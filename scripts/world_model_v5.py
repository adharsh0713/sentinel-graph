"""World model v5 training/evaluation (ADR-0048 predeclared).

Frozen v4 dynamics (bit-identical checkpoints) + richer readout
MLP on rollout features, selected on validation mean PR-AUC,
40 fixed epochs. Quiet-step delta shrinkage alphas chosen on
validation ensemble predictions. Locked protocol: 5/2/3,
5 seeds, val FPR<=5% thresholds. Dynamics must re-pass the v4
bar (beat persistence AND damped persistence on transitions
1/2/4). Resumable per-seed cache; foreground only. No promotion.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import scripts.programme_gru_host_own as prog  # noqa: E402
from scripts.world_model_v3 import (  # noqa: E402
    COMPACT_NAMES, FEATURE_NAMES, damped_k, prepare, transition_taus)
from src.pipeline.world_model_v4 import (  # noqa: E402
    COMPACT_IDX, HORIZON_STEPS, WorldModelV4, dynamics_report)
from src.pipeline.world_model_v5 import WorldModelV5, shrink_alphas  # noqa: E402

SEEDS = prog.SEEDS
HIST, FUT = 10, 10
READOUT_EPOCHS = 40
CACHE = ROOT / "data/world_model_v5_cache"


def _norm_fn(mean, std):
    return lambda X: torch.tensor(  # noqa: E731
        np.nan_to_num((X - mean) / std), dtype=torch.float32)


def _hash_params(module) -> str:
    h = hashlib.sha256()
    for k, v in sorted(module.state_dict().items()):
        h.update(k.encode())
        h.update(v.numpy().tobytes())
    return h.hexdigest()


def load_v5(seed: int) -> WorldModelV5:
    dyn = WorldModelV4()
    dyn.load_state_dict(torch.load(
        ROOT / f"models/world_model_v4/seed_{seed}.pt",
        map_location="cpu", weights_only=True))
    dyn.eval()
    return WorldModelV5(dyn)


def extract(model: WorldModelV5, x: torch.Tensor) -> dict:
    feats, preds = [], []
    for i in range(0, len(x), 512):
        out = model.rollout_features(x[i:i + 512, :HIST])
        feats.append(out["features"])
        preds.append(out["predicted_states"])
    return {"features": torch.cat(feats), "predicted_states": torch.cat(preds)}


def horizon_labels(split: dict, key: str) -> np.ndarray:
    return np.stack([split[key][:, HIST - 1 + s]
                     for s in HORIZON_STEPS], 1).astype(np.float32)


def train_readout(model, feats_tr, y_tr, r_tr, feats_val, y_val,
                  pos_weight, epochs, seed):
    torch.manual_seed(seed)
    idx = [s - 1 for s in HORIZON_STEPS]
    X = feats_tr[:, idx].reshape(-1, feats_tr.size(-1))
    y = torch.tensor(y_tr).reshape(-1)
    r = torch.tensor(r_tr).reshape(-1)
    dl = DataLoader(TensorDataset(X, y, r), batch_size=512, shuffle=True)
    opt = torch.optim.AdamW(model.readout.parameters(), lr=1e-3,
                            weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=epochs, eta_min=1e-4)
    pw = torch.tensor(pos_weight, dtype=torch.float32)
    history, best_pr, best_state, best_epoch = [], -1.0, None, -1
    for epoch in range(epochs):
        model.readout.train()
        agg, nb = 0.0, 0
        for xb, yb, rb in dl:
            opt.zero_grad()
            raw = model.readout(xb)
            loss = F.binary_cross_entropy_with_logits(
                raw[:, 0], yb, pos_weight=pw) \
                + F.l1_loss(torch.sigmoid(raw[:, 1]), rb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.readout.parameters(), 1.0)
            opt.step()
            agg += float(loss.detach()); nb += 1
        sched.step()
        model.readout.eval()
        with torch.no_grad():
            pv = torch.sigmoid(
                model.readout(feats_val[:, idx])[:, :, 0]).numpy()
        pr = float(np.mean([average_precision_score(y_val[:, i], pv[:, i])
                            for i in range(len(HORIZON_STEPS))]))
        roc = float(np.mean([roc_auc_score(y_val[:, i], pv[:, i])
                             for i in range(len(HORIZON_STEPS))]))
        history.append({"epoch": epoch, "train_loss": agg / nb,
                        "val_pr": pr, "val_roc": roc})
        if pr > best_pr:
            best_pr, best_epoch = pr, epoch
            best_state = {k: v.clone()
                          for k, v in model.readout.state_dict().items()}
    model.readout.load_state_dict(best_state)
    model.readout.eval()
    return history, best_epoch, best_pr


def predict_risk(model, feats):
    idx = [s - 1 for s in HORIZON_STEPS]
    with torch.no_grad():
        timeline = torch.sigmoid(model.readout(feats)[:, :, 0]).numpy()
    return timeline[:, idx], timeline


def train_one(args) -> dict:
    seed, data, taus, dk = args
    CACHE.mkdir(parents=True, exist_ok=True)
    cache_path = CACHE / f"v5_seed{seed}.pkl"
    if cache_path.exists():
        import pickle
        print("cache hit", cache_path.name, flush=True)
        return pickle.loads(cache_path.read_bytes())
    torch.set_num_threads(1)
    np.random.seed(seed)
    splits, mean, std, pos_weight = data
    norm = _norm_fn(mean, std)
    xt = norm(splits["train"]["seq"])
    xv, xe = norm(splits["val"]["seq"]), norm(splits["test"]["seq"])
    model = load_v5(seed)
    hash_before = _hash_params(model.dynamics)
    ftr, fv, fe = extract(model, xt), extract(model, xv), extract(model, xe)
    history, best_epoch, best_pr = train_readout(
        model, ftr["features"],
        horizon_labels(splits["train"], "y20"),
        horizon_labels(splits["train"], "r20"),
        fv["features"], horizon_labels(splits["val"], "y20"),
        pos_weight, READOUT_EPOCHS, seed)
    hash_after = _hash_params(model.dynamics)
    assert hash_before == hash_after, "dynamics changed during readout training"
    pv, _ = predict_risk(model, fv["features"])
    pt, timeline = predict_risk(model, fe["features"])
    print("v5 seed", seed, "readout best epoch", best_epoch,
          "val PR", round(best_pr, 4), "val ROC",
          round(history[best_epoch]["val_roc"], 4), flush=True)
    result = {"seed": seed, "history": history,
              "best_epoch": best_epoch, "best_val_pr": best_pr,
              "dynamics_hash": hash_after,
              "readout_state": {k: v.numpy() for k, v in
                                model.readout.state_dict().items()},
              "pv": pv, "pt": pt, "test_timeline": timeline,
              "val_predicted_states": fv["predicted_states"].numpy(),
              "test_predicted_states": fe["predicted_states"].numpy()}
    import pickle
    tmp = cache_path.with_suffix(".tmp")
    tmp.write_bytes(pickle.dumps(result))
    tmp.replace(cache_path)
    return result


def smoke() -> None:
    """ADR-0048 sanity gate. NOT a result, never quote."""
    print("SMOKE GATE (ADR-0048): 1 seed, readout 10 epochs. "
          "Never quote as a result.")
    splits, mean, std, pos_weight = prepare()
    taus = transition_taus(splits, mean, std)
    dk = damped_k(splits, mean, std, taus)
    norm = _norm_fn(mean, std)
    xt, xv = norm(splits["train"]["seq"]), norm(splits["val"]["seq"])
    model = load_v5(42)
    hash_before = _hash_params(model.dynamics)
    ftr, fv = extract(model, xt), extract(model, xv)
    history, best_epoch, best_pr = train_readout(
        model, ftr["features"], horizon_labels(splits["train"], "y20"),
        horizon_labels(splits["train"], "r20"), fv["features"],
        horizon_labels(splits["val"], "y20"), pos_weight, 10, 42)
    for h in history:
        print("gate epoch", h["epoch"], "loss", round(h["train_loss"], 4),
              "val_pr", round(h["val_pr"], 4),
              "val_roc", round(h["val_roc"], 4), flush=True)
    print("gate best epoch", best_epoch, "dynamics hash identical",
          hash_before == _hash_params(model.dynamics), flush=True)
    # Validation transition MAE with shrinkage vs damped
    val = splits["val"]
    actual_c = np.nan_to_num(
        (val["seq"][:, HIST:, :48] - mean[:48]) / std[:48])[:, :, list(COMPACT_IDX)]
    anchor = np.nan_to_num(
        (val["seq"][:, HIST - 1, :48] - mean[:48]) / std[:48])[:, list(COMPACT_IDX)]
    pred = fv["predicted_states"].numpy()
    alphas = shrink_alphas(pred, actual_c, anchor, taus)
    print("gate alphas", alphas, flush=True)
    for step in HORIZON_STEPS:
        i = step - 1
        trans = np.abs(actual_c[:, i] - anchor).mean(1) > taus[step]
        shrunk = anchor + alphas[step] * (pred[:, i] - anchor)
        damped = anchor * (1.0 - dk[step])
        print(f"val step {step}: model "
              f"{np.abs(shrunk[trans]-actual_c[trans,i]).mean():.4f} "
              f"damped {np.abs(damped[trans]-actual_c[trans,i]).mean():.4f}",
              flush=True)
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
        print("v5 seed", seed, "F1", round(run["mean_test_f1"], 4),
              "quiet", round(run["quiet_day_h1_f1_mean"], 4),
              "onsets", run["onsets"], "readout_epoch", r["best_epoch"],
              flush=True)
    ensemble = prog.evaluate(np.mean([r["pv"] for r in results], 0),
                             np.mean([r["pt"] for r in results], 0),
                             splits["val"], splits["test"])
    print("v5 ENSEMBLE F1", round(ensemble["mean_test_f1"], 4),
          "quiet", round(ensemble["quiet_day_h1_f1_mean"], 4),
          "ECE", round(ensemble["mean_test_ece"], 4), "episodes",
          ensemble["alert_episodes_test_h1"], "onsets",
          ensemble["onsets"], flush=True)
    # Shrinkage alphas from validation ensemble predictions (ADR-0048)
    val = splits["val"]
    val_actual_c = np.nan_to_num(
        (val["seq"][:, HIST:, :48] - mean[:48]) / std[:48])[:, :, list(COMPACT_IDX)]
    val_anchor = np.nan_to_num(
        (val["seq"][:, HIST - 1, :48] - mean[:48]) / std[:48])[:, list(COMPACT_IDX)]
    val_pred = np.mean([r["val_predicted_states"] for r in results], 0)
    alphas = shrink_alphas(val_pred, val_actual_c, val_anchor, taus)
    print("shrinkage alphas (validation-chosen)", alphas, flush=True)
    test = splits["test"]
    actual_full = np.nan_to_num(
        (test["seq"][:, HIST:, :48] - mean[:48]) / std[:48])
    last_full = np.nan_to_num(
        (test["seq"][:, HIST - 1, :48] - mean[:48]) / std[:48])
    predicted_raw = np.mean([r["test_predicted_states"] for r in results], 0)
    anchor_c = last_full[:, list(COMPACT_IDX)]
    alpha_vec = np.array([alphas[s] for s in range(1, FUT + 1)])
    predicted = anchor_c[:, None, :] + alpha_vec[None, :, None] * (
        predicted_raw - anchor_c[:, None, :])
    dyn = dynamics_report(predicted, actual_full, last_full, taus,
                          test["y20"][:, HIST:], test["y20"][:, HIST - 1],
                          np.zeros(48), dk)
    dyn_unshrunk = dynamics_report(predicted_raw, actual_full, last_full,
                                   taus, test["y20"][:, HIST:],
                                   test["y20"][:, HIST - 1],
                                   np.zeros(48), dk)
    print("dynamics (shrunk)", json.dumps(dyn, indent=1), flush=True)
    model_dir = ROOT / "models/world_model_v5"
    model_dir.mkdir(parents=True, exist_ok=True)
    for r in results:
        torch.save({k: torch.tensor(v) for k, v in r["readout_state"].items()},
                   model_dir / f"readout_seed_{r['seed']}.pt")
    np.savez(model_dir / "normalisation.npz", mean=mean, std=std,
             feature_names=np.array(FEATURE_NAMES),
             compact_names=np.array(COMPACT_NAMES),
             compact_idx=np.array(COMPACT_IDX),
             shrinkage_alphas=alpha_vec)
    report = {
        "protocol": ("ADR-0048 predeclared. Frozen v4 dynamics "
                     "(bit-identical checkpoints) + richer readout MLP "
                     "on rollout features [h,z,last49,anchor,pred,delta], "
                     "40 epochs selected on validation mean PR-AUC, "
                     "quiet-step delta shrinkage alphas validation-chosen, "
                     "5/2/3, 5 seeds, val FPR<=5% thresholds. Dynamics "
                     "PASS requires beating persistence AND damped "
                     "persistence on transition subset at steps 1/2/4. "
                     "Forecasting recovery bar F1>=0.707, episodes<=61. "
                     "No promotion."),
        "compact_state_features": COMPACT_NAMES,
        "transition_taus_validation_q75": {str(k): v for k, v in taus.items()},
        "damped_k_validation": {str(k): v for k, v in dk.items()},
        "shrinkage_alphas_validation": {str(k): v for k, v in alphas.items()},
        "comparators": {
            "gru_host_full_coverage": {"f1": 0.757, "quiet": 0.674,
                                       "onsets": "1/5", "episodes": 39},
            "sentinelnet_full_coverage": {"f1": 0.739, "quiet": 0.623,
                                          "onsets": "1/5", "episodes": 42},
            "world_model_v2": {"f1": 0.732, "quiet": 0.656,
                               "onsets": "1/5", "episodes": 61},
            "champion": {"f1": 0.707, "quiet": 0.213,
                         "onsets": "0/5", "episodes": 16},
            "world_model_v4": {"f1": 0.566, "quiet": 0.564,
                               "onsets": "1/5", "episodes": 69},
            "world_model_v3": {"f1": 0.685, "quiet": 0.659,
                               "onsets": "1/5", "episodes": 80}},
        "decision_rows": [
            prog.decision_row("World model v5 frozen-v4 + readout (ADR-0048)",
                              {"ensemble": ensemble})],
        "dynamics_state_mae_test": dyn,
        "dynamics_state_mae_test_unshrunk": dyn_unshrunk,
        "seeds": list(SEEDS),
        "readout_best_epoch_per_seed": [r["best_epoch"] for r in results],
        "readout_best_val_pr_per_seed": [r["best_val_pr"] for r in results],
        "dynamics_hash_per_seed": [r["dynamics_hash"] for r in results],
        **prog.summarise(runs),
        "ensemble": ensemble,
        "runtime_seconds": round(time.time() - t0, 1),
    }
    (ROOT / "reports/world_model_v5.json").write_text(
        json.dumps(prog.strip_private(report), indent=2))
    print("wrote reports/world_model_v5.json", "runtime",
          report["runtime_seconds"], flush=True)


if __name__ == "__main__":
    main()
