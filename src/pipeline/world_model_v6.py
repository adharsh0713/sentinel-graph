"""World model v6 (ADR-0056): detached latent injection.

E_dyn = v4 RSSM dynamics, trained only by dynamics loss
(transition-weighted rollout + reconstruction + live KL).
E_read = small supervised GRU on raw agg+host history.
Head consumes concat(E_read(x), proj(stopgrad(E_dyn h,z)),
rollout divergence summary per horizon step). Readout loss
gradients into E_dyn are exactly zero by construction;
dynamics loss gradients into E_read/head are exactly zero.
Labels are never inputs to E_dyn.
"""
from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F

from src.pipeline.world_model_v4 import (
    COMPACT_DIM, HORIZON_STEPS, WorldModelV4)

HIST = 10
DIVERGENCE_DIM = 4  # mean|d|, max|d|, L2, mean signed d vs anchor


class WorldModelV6(nn.Module):
    def __init__(self, eread_hidden: int = 64, eread_dropout: float = 0.2,
                 dyn_dropout: float = 0.1):
        super().__init__()
        self.dyn = WorldModelV4(dropout=dyn_dropout)
        self.eread_hidden = eread_hidden
        self.eread_proj = nn.Sequential(
            nn.Linear(49, 48), nn.ReLU(), nn.Dropout(eread_dropout))
        self.eread_gru = nn.GRU(48, eread_hidden, batch_first=True)
        self.dyn_proj = nn.Sequential(
            nn.Linear(self.dyn.hidden + self.dyn.latent, 64), nn.ReLU())
        head_in = eread_hidden + 64 + DIVERGENCE_DIM
        self.head = nn.Sequential(
            nn.Linear(head_in, 64), nn.ReLU(), nn.Dropout(eread_dropout),
            nn.Linear(64, 2))

    # ------------------------------------------------------------- pieces
    def eread(self, history: torch.Tensor) -> torch.Tensor:
        out, _ = self.eread_gru(self.eread_proj(history))
        return out[:, -1]

    def detached_features(self, history: torch.Tensor,
                          steps: int = 10) -> dict:
        """Per-step head features; dynamics part fully detached."""
        dyn = self.dyn
        with torch.no_grad():
            obs = dyn.observe(history, sample=False)
            h, z = obs["h"], obs["z"]
            anchor = dyn.compact(history[:, -1])
            prev = anchor
            hz_list, div_list, preds = [], [], []
            for _ in range(steps):
                h, z = dyn._step_prior(h, z, sample=False)
                x_hat, _, _ = dyn._readout(h, z, prev)
                delta = x_hat - anchor
                div = torch.stack([
                    delta.abs().mean(-1), delta.abs().max(-1).values,
                    delta.norm(dim=-1) / (COMPACT_DIM ** 0.5),
                    delta.mean(-1)], -1)
                hz_list.append(torch.cat([h, z], -1))
                div_list.append(div)
                preds.append(x_hat)
                prev = x_hat
        hz = torch.stack(hz_list, 1).detach()
        div = torch.stack(div_list, 1).detach()
        return {"hz": hz, "divergence": div,
                "predicted_states": torch.stack(preds, 1).detach()}

    def head_logits(self, history: torch.Tensor, steps: int = 10,
                    zero_eread: bool = False,
                    zero_dyn: bool = False) -> dict:
        feats = self.detached_features(history, steps)
        er = self.eread(history)
        if zero_eread:
            er = torch.zeros_like(er)
        er = er.unsqueeze(1).expand(-1, steps, -1)
        dyn_part = self.dyn_proj(feats["hz"])
        div = feats["divergence"]
        if zero_dyn:
            dyn_part = torch.zeros_like(dyn_part)
            div = torch.zeros_like(div)
        raw = self.head(torch.cat([er, dyn_part, div], -1))
        return {"logits": raw[:, :, 0],
                "intensity": torch.sigmoid(raw[:, :, 1]),
                "predicted_states": feats["predicted_states"]}

    def forecast(self, history: torch.Tensor, steps: int = 10) -> dict:
        out = self.head_logits(history, steps)
        risk = torch.sigmoid(out["logits"])
        idx = [s - 1 for s in HORIZON_STEPS]
        return {"risk_timeline": risk,
                "intensity_timeline": out["intensity"],
                "predicted_states": out["predicted_states"],
                "horizon_risk": risk[:, idx],
                "horizon_intensity": out["intensity"][:, idx]}

    # -------------------------------------------------------------- losses
    def dynamics_loss(self, x, history: int = HIST, taus=None):
        return self.dyn.dynamics_loss(x, history=history, taus=taus)

    def readout_loss(self, x, y, r, pos_weight, history: int = HIST):
        """y/r: (B,20); supervise horizon steps of the rollout."""
        out = self.head_logits(x[:, :history], steps=x.size(1) - history)
        idx = [s - 1 for s in HORIZON_STEPS]
        fut_y, fut_r = y[:, history:], r[:, history:]
        bce = F.binary_cross_entropy_with_logits(
            out["logits"][:, idx], fut_y[:, idx], pos_weight=pos_weight)
        inten = F.l1_loss(out["intensity"][:, idx], fut_r[:, idx])
        return bce + inten, {"readout_bce": float(bce.detach()),
                             "readout_intensity_l1": float(inten.detach())}

    def dyn_parameters(self):
        return self.dyn.parameters()

    def readout_parameters(self):
        for name, p in self.named_parameters():
            if not name.startswith("dyn."):
                yield p
