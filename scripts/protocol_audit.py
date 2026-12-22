"""Protocol audit (ADR-0056 companion): split manifest, onset
definition counts, v2 loss decomposition + gradient norms (#7,
instrumented retrain seed 42, identical recipe; historical runs
logged only total val_loss), rollout health KL/MSE z per step
on validation for v2/v4 checkpoints (#8). No test selection.
Writes reports/protocol_audit.json.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import scripts.programme_gru_host_own as prog  # noqa: E402
from scripts.lofo_detached_v6 import FAMILIES, windows  # noqa: E402
from scripts.world_model_v2 import day_arrays as day_arrays73  # noqa: E402
from scripts.world_model_v2 import prepare as prepare73  # noqa: E402
from scripts.world_model_v3 import day_arrays as day_arrays49  # noqa: E402
from src.pipeline.world_model_v2 import WorldModelV2  # noqa: E402
from src.pipeline.world_model_v4 import WorldModelV4  # noqa: E402

HIST = 10
torch.set_num_threads(1)


def split_manifest() -> dict:
    arrays = day_arrays49()
    out = {}
    for split, days in prog.DAYS.items():
        w = windows(arrays, days)
        out[split] = {
            "days": days, "windows": int(len(w["y"])),
            "onsets_h1": int(w["onset"].sum()),
            "positive_windows_h1": int(w["y"][:, 0].sum()),
            "prevalence_h1": float(w["y"][:, 0].mean()),
            "prevalence_mean_horizons": float(w["y"].mean()),
            "per_day": {d: {
                "windows": int((w["days"] == d).sum()),
                "onsets_h1": int(w["onset"][w["days"] == d].sum()),
                "positive_h1": int(w["y"][w["days"] == d, 0].sum()),
                "prevalence_h1": float(w["y"][w["days"] == d, 0].mean()),
            } for d in days},
        }
    fam = {}
    for name, days in FAMILIES.items():
        w = windows(arrays, days)
        fam[name] = {"days": days, "windows": int(len(w["y"])),
                     "onsets_h1": int(w["onset"].sum()),
                     "positive_windows_h1": int(w["y"][:, 0].sum()),
                     "prevalence_h1": float(w["y"][:, 0].mean())}
    out["train_families"] = fam
    # Positives inside [t-H, t] around onsets, H=10 windows (5 min):
    # onset window index i forecasts first attack state at i+HIST;
    # count attack states in the 10 observed states before it.
    for split in ("val", "test"):
        w = windows(arrays, prog.DAYS[split])
        on = np.where(w["onset"] == 1)[0]
        inside = [int(w["y20"][i, :HIST].sum()) for i in on]
        out[split]["onset_pre_window_attack_states_H10"] = inside
    return out


def v2_loss_parts(model, x, y, r, pw):
    """Decompose WorldModelV2.loss into dynamics vs readout."""
    obs = model.observe(x, sample=True)
    recon = F.huber_loss(obs["x_hat"], x)
    kl = torch.clamp(obs["kl"], min=0.01 * model.latent).mean()
    bce = F.binary_cross_entropy_with_logits(obs["logits"], y, pos_weight=pw)
    inten = F.l1_loss(obs["intensity"], r)
    hist = model.observe(x[:, :HIST], sample=True)
    roll = model.rollout(hist["h"], hist["z"], x[:, HIST - 1],
                         steps=x.size(1) - HIST, sample=True)
    fut_x, fut_y, fut_r = x[:, HIST:], y[:, HIST:], r[:, HIST:]
    state = F.huber_loss(roll["x_hat"], fut_x)
    idx = [s - 1 for s in (1, 2, 4, 10)]
    rbce = F.binary_cross_entropy_with_logits(
        roll["logits"][:, idx], fut_y[:, idx], pos_weight=pw)
    rinten = F.l1_loss(roll["intensity"][:, idx], fut_r[:, idx])
    # Weights from src/pipeline/world_model_v2.py loss().
    dyn = 2.0 * recon + 0.1 * kl + 5.0 * state
    read = bce + inten + rbce + rinten
    return dyn, read, {"recon": float(recon.detach()),
                       "kl": float(kl.detach()),
                       "rollout_state": float(state.detach()),
                       "bce": float(bce.detach()),
                       "intensity": float(inten.detach()),
                       "rollout_bce": float(rbce.detach()),
                       "rollout_intensity": float(rinten.detach())}


def v2_instrumented_retrain(seed=42, epochs=60) -> dict:
    splits, mean, std, pos_weight = prepare73()
    norm = lambda X: torch.tensor(  # noqa: E731
        np.nan_to_num((X - mean) / std), dtype=torch.float32)
    xt = norm(splits["train"]["seq"])
    yt = torch.tensor(splits["train"]["y20"])
    rt = torch.tensor(splits["train"]["r20"])
    pw = torch.tensor(pos_weight, dtype=torch.float32)
    torch.set_num_threads(1)
    torch.manual_seed(seed); np.random.seed(seed)
    model = WorldModelV2()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=epochs, eta_min=1e-4)
    dl = DataLoader(TensorDataset(xt, yt, rt), batch_size=256, shuffle=True)
    rows = []
    for epoch in range(epochs):
        model.train()
        agg = {}
        dn = rn = tn = 0.0
        for bi, (x, y, r) in enumerate(dl):
            opt.zero_grad()
            dyn, read, parts = v2_loss_parts(model, x, y, r, pw)
            if bi == 0:
                # Gradient norms per loss term, first batch each
                # epoch (full-epoch double backward is prohibitive).
                g_dyn = torch.autograd.grad(
                    dyn, list(model.parameters()), retain_graph=True,
                    allow_unused=True)
                g_read = torch.autograd.grad(
                    read, list(model.parameters()), retain_graph=True,
                    allow_unused=True)
                dn = float(np.sqrt(sum(float((g ** 2).sum())
                                       for g in g_dyn if g is not None)))
                rn = float(np.sqrt(sum(float((g ** 2).sum())
                                       for g in g_read if g is not None)))
            opt.zero_grad()
            (dyn + read).backward()
            tn += float(torch.nn.utils.clip_grad_norm_(
                model.parameters(), 1.0))
            opt.step()
            for k, v in parts.items():
                agg[k] = agg.get(k, 0.0) + v / len(dl)
            agg["dynamics_weighted"] = agg.get("dynamics_weighted", 0.0) \
                + float(dyn.detach()) / len(dl)
            agg["readout_weighted"] = agg.get("readout_weighted", 0.0) \
                + float(read.detach()) / len(dl)
        sched.step()
        rows.append({"epoch": epoch, **agg,
                     "grad_norm_dynamics_first_batch": dn,
                     "grad_norm_readout_first_batch": rn,
                     "grad_ratio_readout_over_dynamics":
                         (rn / max(dn, 1e-9))})
        print("audit v2 epoch", epoch,
              round(agg["dynamics_weighted"], 3),
              round(agg["readout_weighted"], 3),
              "grad ratio", round(rn / max(dn, 1e-9), 3), flush=True)
    return {"seed": seed, "epochs": epochs,
            "note": "instrumented retrain, identical recipe to "
                    "scripts/world_model_v2.py train_one; historical "
                    "runs logged only total val_loss per epoch",
            "per_epoch": rows}


def rollout_health(model, x_val: torch.Tensor) -> dict:
    """KL(prior_k || posterior at t+k) and MSE(pred z_k, actual z)
    on validation, deterministic prior-mean rollout from history,
    posterior means from observing the true future states."""
    model.eval()
    steps = 10
    kl_sum = np.zeros(steps); mse_sum = np.zeros(steps); n = 0
    with torch.no_grad():
        for i in range(0, len(x_val), 512):
            x = x_val[i:i + 512]
            obs = model.observe(x[:, :HIST], sample=False)
            h, z = obs["h"], obs["z"]
            # Actual posterior trajectory over full window.
            full = model.observe(x, sample=False)
            # Recompute per-step posterior means for future states by
            # observing incrementally from the history state.
            h_a, z_a = obs["h"], obs["z"]
            for k in range(steps):
                h, z = model._step_prior(h, z, sample=False)
                pm, ps = model._dist(model.prior(h))
                enc = model.encode(x[:, HIST + k])
                h_a = model.gru(torch.cat([z_a, enc], -1), h_a)
                qm, qs = model._dist(
                    model.posterior(torch.cat([h_a, enc], -1)))
                kl = model._kl(pm, ps, qm, qs).sum(-1)
                kl_sum[k] += float(kl.sum())
                mse_sum[k] += float(((pm - qm) ** 2).mean(1).sum())
                z_a = qm
            n += len(x)
    return {"n_val_windows": n,
            "kl_prior_vs_posterior_per_step": (kl_sum / n).tolist(),
            "mse_pred_z_vs_actual_z_per_step": (mse_sum / n).tolist()}


def health_all() -> dict:
    out = {}
    splits73, mean73, std73, _ = prepare73()
    xv73 = torch.tensor(np.nan_to_num(
        (splits73["val"]["seq"] - mean73) / std73), dtype=torch.float32)
    for seed in prog.SEEDS:
        m = WorldModelV2()
        m.load_state_dict(torch.load(
            ROOT / f"models/world_model_v2/seed_{seed}.pt",
            map_location="cpu", weights_only=True))
        out[f"v2_seed{seed}"] = rollout_health(m, xv73)
        print("health v2", seed, flush=True)
    from scripts.world_model_v3 import prepare as prepare49
    splits49, mean49, std49, _ = prepare49()
    xv49 = torch.tensor(np.nan_to_num(
        (splits49["val"]["seq"] - mean49) / std49), dtype=torch.float32)
    for seed in prog.SEEDS:
        m = WorldModelV4()
        m.load_state_dict(torch.load(
            ROOT / f"models/world_model_v4/seed_{seed}.pt",
            map_location="cpu", weights_only=True))
        out[f"v4_seed{seed}"] = rollout_health(m, xv49)
        print("health v4", seed, flush=True)
    for name in ("v2", "v4"):
        kl = np.mean([out[f"{name}_seed{s}"]
                      ["kl_prior_vs_posterior_per_step"]
                      for s in prog.SEEDS], 0)
        mse = np.mean([out[f"{name}_seed{s}"]
                       ["mse_pred_z_vs_actual_z_per_step"]
                       for s in prog.SEEDS], 0)
        out[f"{name}_mean"] = {
            "kl_per_step": kl.tolist(), "mse_z_per_step": mse.tolist(),
            "kl_step10_over_step1": float(kl[-1] / max(kl[0], 1e-9)),
            "mse_step10_over_step1": float(mse[-1] / max(mse[0], 1e-9))}
    return out


def main():
    t0 = time.time()
    report = {"split_manifest": split_manifest(),
              "rollout_health_val": health_all(),
              "v2_loss_decomposition": v2_instrumented_retrain(),
              "runtime_seconds": time.time() - t0}
    out = ROOT / "reports/protocol_audit.json"
    out.write_text(json.dumps(report, indent=1))
    print("wrote", out)


if __name__ == "__main__":
    main()
