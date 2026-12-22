"""World model v5 (ADR-0048): richer risk readout on frozen v4 dynamics.

V4 proved transition dynamics but its small frozen risk head,
selected on validation ROC peaking at epoch 0-1, regressed
forecasting to F1 0.566. V5 keeps every v4 dynamics parameter
bit-identical and trains a wider readout MLP on rollout
features: [h, z, last observed 49-dim state, anchor compact,
predicted compact, predicted delta] per horizon step.
Quiet-step delta shrinkage alphas are validation-chosen in the
training script. Labels are never inputs.
"""
from __future__ import annotations

import torch
from torch import nn

from src.pipeline.world_model_v4 import COMPACT_DIM, HORIZON_STEPS, WorldModelV4

READOUT_DIM = 192 + 64 + 49 + 3 * COMPACT_DIM  # h, z, last49, anchor, pred, delta


class ReadoutMLP(nn.Module):
    def __init__(self, input_dim: int = READOUT_DIM, hidden1: int = 128,
                 hidden2: int = 64, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden1), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden1, hidden2), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden2, 2))

    def forward(self, feats: torch.Tensor) -> torch.Tensor:
        return self.net(feats)


class WorldModelV5(nn.Module):
    """Frozen v4 dynamics + trainable readout (ADR-0048)."""

    def __init__(self, dynamics: WorldModelV4 | None = None):
        super().__init__()
        self.dynamics = dynamics if dynamics is not None else WorldModelV4()
        for p in self.dynamics.parameters():
            p.requires_grad = False
        self.readout = ReadoutMLP()

    def rollout_features(self, history: torch.Tensor,
                         steps: int = 10) -> dict:
        """history (B,10,49) standardised -> per-step readout features
        and predicted compact states (unshrunk)."""
        dyn = self.dynamics
        with torch.no_grad():
            obs = dyn.observe(history, sample=False)
            h, z = obs["h"], obs["z"]
            last49 = history[:, -1]
            anchor = dyn.compact(last49)
            prev = anchor
            feats, preds = [], []
            for _ in range(steps):
                h, z = dyn._step_prior(h, z, sample=False)
                x_hat, _, _ = dyn._readout(h, z, prev)
                feats.append(torch.cat(
                    [h, z, last49, anchor, x_hat, x_hat - anchor], -1))
                preds.append(x_hat)
                prev = x_hat
        return {"features": torch.stack(feats, 1),
                "predicted_states": torch.stack(preds, 1)}

    def forecast(self, history: torch.Tensor, steps: int = 10,
                 alphas: torch.Tensor | None = None) -> dict:
        out = self.rollout_features(history, steps)
        self.readout.eval()
        with torch.no_grad():
            raw = self.readout(out["features"])
        risk = torch.sigmoid(raw[:, :, 0])
        intensity = torch.sigmoid(raw[:, :, 1])
        predicted = out["predicted_states"]
        if alphas is not None:
            anchor = self.dynamics.compact(history[:, -1]).unsqueeze(1)
            predicted = anchor + alphas.view(1, -1, 1) * (predicted - anchor)
        idx = [s - 1 for s in HORIZON_STEPS]
        return {"risk_timeline": risk,
                "intensity_timeline": intensity,
                "predicted_states": predicted,
                "horizon_risk": risk[:, idx],
                "horizon_intensity": intensity[:, idx]}


def shrink_alphas(predicted, actual_compact, anchor, taus,
                  grid=(1.0, 0.9, 0.8, 0.7, 0.6, 0.5),
                  transition_tolerance: float = 0.01) -> dict:
    """Validation-chosen per-step shrinkage (ADR-0048).

    predicted/actual_compact: (N,10,23); anchor: (N,23);
    taus: dict step->transition threshold. Minimise overall MAE
    subject to transition MAE worsening <= tolerance vs alpha=1.
    Pure numpy, unit-testable.
    """
    import numpy as np
    out = {}
    for step in range(1, 11):
        i = step - 1
        pred, act = predicted[:, i], actual_compact[:, i]
        trans = np.abs(act - anchor).mean(1) > taus[step]
        base_trans = float(np.abs(pred[trans] - act[trans]).mean()) \
            if trans.any() else 0.0
        best_alpha, best_overall = 1.0, float(np.abs(pred - act).mean())
        for alpha in grid:
            shrunk = anchor + alpha * (pred - anchor)
            overall = float(np.abs(shrunk - act).mean())
            trans_mae = float(np.abs(shrunk[trans] - act[trans]).mean()) \
                if trans.any() else 0.0
            if trans_mae <= base_trans + transition_tolerance \
                    and overall < best_overall:
                best_alpha, best_overall = alpha, overall
        out[step] = float(best_alpha)
    return out
