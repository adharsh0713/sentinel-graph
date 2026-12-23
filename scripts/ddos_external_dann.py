"""W3 DANN arm (ADR-0068 conditional + amendment, predeclared)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.ddos_external import (  # noqa: E402
    SEEDS, TRAIN_DAYS, ZIPS, cse_arrays, evaluate_arm, load_external,
    load_report, norm_stats, paired_delta_bootstrap, predict,
    save_report, seed_everything, to_tensor, windows)
from src.pipeline.sentinelnet import SentinelNet  # noqa: E402


class GradReverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lamb):
        ctx.lamb = lamb
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad):
        return -ctx.lamb * grad, None


class DANNNet(SentinelNet):
    def __init__(self):
        super().__init__(input_dim=49)
        self.domain_head = nn.Sequential(
            nn.Linear(64, 64), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(64, 1))

    def encode(self, x):
        a = self.gru_agg(self.proj_agg(
            self._augment(x[:, :, :self.agg_dim])))[0]
        h = self.gru_host(self.proj_host(
            self._augment(x[:, :, self.agg_dim:])))[0]
        fused = torch.cat([a, h], 2)
        z = self._pool(fused)
        return self.fuse(z)

    def forward(self, x, lamb=0.0):
        z = self.encode(x)
        risk = torch.cat([hd(z) for hd in self.risk_heads], 1)
        inten = torch.cat([hd(z) for hd in self.intensity_heads], 1)
        domain = self.domain_head(GradReverse.apply(z, lamb))
        return risk, inten, domain


def train_dann(source_w, target_w, seed, epochs=20):
    gen = seed_everything(seed)
    mean, std = norm_stats(source_w["seq"])
    xs = to_tensor(source_w["seq"], mean, std)
    xt = to_tensor(target_w["seq"], mean, std)
    model = DANNNet()
    pw = torch.tensor(
        np.clip((1 - source_w["y"].mean(0))
                / np.maximum(source_w["y"].mean(0), 1e-4), 1, 100),
        dtype=torch.float32)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    src_dl = DataLoader(
        TensorDataset(xs, torch.tensor(source_w["y"]),
                      torch.tensor(source_w["r"])),
        batch_size=128, shuffle=True, generator=gen)
    tgt_dl = DataLoader(TensorDataset(xt), batch_size=128, shuffle=True,
                        generator=gen)
    total_steps = epochs * len(src_dl)
    step = 0
    for _ in range(epochs):
        model.train()
        tgt_iter = iter(tgt_dl)
        for x, y, r in src_dl:
            try:
                (xtb,) = next(tgt_iter)
            except StopIteration:
                tgt_iter = iter(tgt_dl)
                (xtb,) = next(tgt_iter)
            p = step / max(total_steps - 1, 1)
            lamb = float(2.0 / (1.0 + np.exp(-10 * p)) - 1.0)
            opt.zero_grad()
            logits, inten, dom_s = model(x, lamb)
            _, _, dom_t = model(xtb, lamb)
            loss = (F.binary_cross_entropy_with_logits(
                        logits, y, pos_weight=pw)
                    + 2 * F.l1_loss(inten, r)
                    + F.binary_cross_entropy_with_logits(
                        dom_s, torch.zeros_like(dom_s))
                    + F.binary_cross_entropy_with_logits(
                        dom_t, torch.ones_like(dom_t)))
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            step += 1
    model.eval()
    return model, mean, std


class _PredictAdapter:
    """predict() expects model(x) -> (logits, intensity)."""
    def __init__(self, model):
        self.model = model

    def __call__(self, x):
        risk, inten, _ = self.model(x, 0.0)
        return risk, inten


def stage_dann():
    ext = load_external()
    cse = cse_arrays(TRAIN_DAYS)
    source_w = windows(cse, TRAIN_DAYS)
    ext_w = {d: windows(ext, [d]) for d in ZIPS}
    days = list(ZIPS)
    per_day = {}
    for i, target_day in enumerate(days):
        eval_day = days[1 - i]
        probs = []
        for seed in SEEDS:
            model, mean, std = train_dann(source_w, ext_w[target_day], seed)
            probs.append(predict(_PredictAdapter(model),
                                 ext_w[eval_day], mean, std)[:, 0])
            print(f"DANN target {target_day} seed {seed} done", flush=True)
        per_day[eval_day] = {"y": ext_w[eval_day]["y"][:, 0],
                             "p": np.mean(probs, axis=0),
                             "inten": ext_w[eval_day]["r"][:, 0]}
    report = load_report()
    report["dann"] = evaluate_arm(per_day)
    # paired delta vs A1 needs A1 scores; recompute deterministically
    from scripts.ddos_external import ensemble_predict
    a1_per_day, _ = ensemble_predict("sentinelnet", source_w, ext_w)
    report["dann_minus_A1_paired_day_bootstrap"] = \
        paired_delta_bootstrap(a1_per_day, per_day)
    save_report(report)
    print(json.dumps(report["dann"], indent=2))
    print(json.dumps(report["dann_minus_A1_paired_day_bootstrap"],
                     indent=2))


if __name__ == "__main__":
    stage_dann()
