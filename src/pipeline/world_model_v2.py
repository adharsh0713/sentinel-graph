"""World model v2 (ADR-0041): RSSM latent dynamics, revised design.

Changes vs v1 (ADR-0039/0040, dynamics criterion failed):
per-block encoders over aggregate24+host24+packet24+mask=73,
h=192/z=64, residual delta decoder anchored on persistence,
heavier state loss, multi-step rollout STATE loss, KL balancing
with a live gradient. Forecast = encode 10 observed states
(posterior means), roll prior mean 10 steps, read risk off each
simulated latent state. Labels are never inputs.
"""
from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F

HORIZON_STEPS = (1, 2, 4, 10)  # 30/60/120/300s at 30s states
BLOCKS = ((0, 24), (24, 48), (48, 72))  # aggregate, host, packet
INPUT_DIM = 73  # 24+24+24 blocks + coverage mask (last)


class WorldModelV2(nn.Module):
    def __init__(self, input_dim: int = INPUT_DIM, block_dim: int = 64,
                 enc_dim: int = 128, hidden: int = 192, latent: int = 64,
                 decoder_dim: int = 256, dropout: float = 0.1):
        super().__init__()
        assert input_dim == INPUT_DIM, "v2 contract is agg24+host24+packet24+mask"
        self.input_dim, self.enc_dim = input_dim, enc_dim
        self.hidden, self.latent = hidden, latent
        self.block_encoders = nn.ModuleList(
            nn.Sequential(nn.Linear(24, block_dim), nn.ReLU(),
                          nn.Dropout(dropout))
            for _ in BLOCKS)
        self.enc_proj = nn.Sequential(
            nn.Linear(3 * block_dim + 1, enc_dim), nn.ReLU())
        self.gru = nn.GRUCell(latent + enc_dim, hidden)
        self.prior = nn.Sequential(
            nn.Linear(hidden, enc_dim), nn.ReLU(),
            nn.Linear(enc_dim, 2 * latent))
        self.posterior = nn.Sequential(
            nn.Linear(hidden + enc_dim, enc_dim), nn.ReLU(),
            nn.Linear(enc_dim, 2 * latent))
        # Residual decoder: predicts delta from previous state.
        self.decoder = nn.Sequential(
            nn.Linear(hidden + latent, decoder_dim), nn.ReLU(),
            nn.Dropout(dropout), nn.Linear(decoder_dim, input_dim))
        self.risk = nn.Sequential(
            nn.Linear(hidden + latent, enc_dim), nn.ReLU(),
            nn.Dropout(dropout), nn.Linear(enc_dim, 2))

    # ------------------------------------------------------------ pieces --
    @staticmethod
    def _dist(params: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        mean, log_std = params.chunk(2, dim=-1)
        return mean, log_std.clamp(-5.0, 2.0).exp()

    def encode(self, x_t: torch.Tensor) -> torch.Tensor:
        parts = [enc(x_t[:, a:b]) for enc, (a, b)
                 in zip(self.block_encoders, BLOCKS)]
        parts.append(x_t[:, 72:73])  # coverage mask
        return self.enc_proj(torch.cat(parts, -1))

    def _step_observe(self, h, z_prev, x_t, sample: bool):
        enc = self.encode(x_t)
        h = self.gru(torch.cat([z_prev, enc], -1), h)
        prior = self._dist(self.prior(h))
        post = self._dist(self.posterior(torch.cat([h, enc], -1)))
        z = post[0] + post[1] * torch.randn_like(post[0]) if sample else post[0]
        return h, z, prior, post

    def _step_prior(self, h, z_prev, sample: bool):
        zeros = torch.zeros(h.size(0), self.enc_dim,
                            dtype=h.dtype, device=h.device)
        h = self.gru(torch.cat([z_prev, zeros], -1), h)
        pm, ps = self._dist(self.prior(h))
        z = pm + ps * torch.randn_like(pm) if sample else pm
        return h, z

    def _readout(self, h, z, prev_x):
        hz = torch.cat([h, z], -1)
        x_hat = prev_x + self.decoder(hz)  # persistence + learned delta
        risk = self.risk(hz)
        return x_hat, risk[:, 0], torch.sigmoid(risk[:, 1])

    @staticmethod
    def _kl(qm, qs, pm, ps):
        return (torch.log(ps / qs)
                + (qs ** 2 + (qm - pm) ** 2) / (2 * ps ** 2) - 0.5)

    def _init(self, batch, device):
        return (torch.zeros(batch, self.hidden, device=device),
                torch.zeros(batch, self.latent, device=device))

    # -------------------------------------------------------------- API --
    def observe(self, x: torch.Tensor, sample: bool = False) -> dict:
        """Teacher-forced pass over observed states x: (B, T, 73)."""
        h, z = self._init(x.size(0), x.device)
        x_hats, logits, intens, kls = [], [], [], []
        prev = torch.zeros_like(x[:, 0])
        for t in range(x.size(1)):
            h, z, (pm, ps), (qm, qs) = self._step_observe(h, z, x[:, t], sample)
            x_hat, logit, inten = self._readout(h, z, prev)
            # KL balancing (ADR-0041): prior trained toward posterior.
            kl_prior = self._kl(qm.detach(), qs.detach(), pm, ps).sum(-1)
            kl_post = self._kl(qm, qs, pm.detach(), ps.detach()).sum(-1)
            kl = 0.8 * kl_prior + 0.2 * kl_post
            x_hats.append(x_hat); logits.append(logit)
            intens.append(inten); kls.append(kl)
            prev = x[:, t]
        return {"x_hat": torch.stack(x_hats, 1),
                "logits": torch.stack(logits, 1),
                "intensity": torch.stack(intens, 1),
                "kl": torch.stack(kls, 1), "h": h, "z": z}

    def rollout(self, h, z, prev_x, steps: int = 10,
                sample: bool = False) -> dict:
        """Imagine `steps` future states; prev_x = last observed state."""
        x_hats, logits, intens = [], [], []
        prev = prev_x
        for _ in range(steps):
            h, z = self._step_prior(h, z, sample)
            x_hat, logit, inten = self._readout(h, z, prev)
            x_hats.append(x_hat); logits.append(logit); intens.append(inten)
            prev = x_hat
        return {"x_hat": torch.stack(x_hats, 1),
                "logits": torch.stack(logits, 1),
                "intensity": torch.stack(intens, 1)}

    def forecast(self, history: torch.Tensor, steps: int = 10) -> dict:
        """history (B, 10, 73) standardised -> rollout risk timeline."""
        obs = self.observe(history, sample=False)
        roll = self.rollout(obs["h"], obs["z"], history[:, -1],
                            steps=steps, sample=False)
        risk = torch.sigmoid(roll["logits"])
        idx = [s - 1 for s in HORIZON_STEPS]
        return {"risk_timeline": risk,
                "intensity_timeline": roll["intensity"],
                "predicted_states": roll["x_hat"],
                "horizon_risk": risk[:, idx],
                "horizon_intensity": roll["intensity"][:, idx]}

    def loss(self, x, y, r, pos_weight, history: int = 10):
        """Composite loss (ADR-0041 weights).

        x: (B, 20, 73) standardised; y/r: (B, 20) supervision only.
        """
        obs = self.observe(x, sample=True)
        recon = F.huber_loss(obs["x_hat"], x)
        kl = torch.clamp(obs["kl"], min=0.01 * self.latent).mean()
        bce = F.binary_cross_entropy_with_logits(
            obs["logits"], y, pos_weight=pos_weight)
        inten = F.l1_loss(obs["intensity"], r)
        total = 2.0 * recon + 0.1 * kl + bce + inten
        parts = {"recon": float(recon.detach()), "kl": float(kl.detach()),
                 "risk_bce": float(bce.detach()),
                 "intensity_l1": float(inten.detach())}

        hist = self.observe(x[:, :history], sample=True)
        roll = self.rollout(hist["h"], hist["z"], x[:, history - 1],
                            steps=x.size(1) - history, sample=True)
        fut_x, fut_y, fut_r = x[:, history:], y[:, history:], r[:, history:]
        # Multi-step rollout STATE loss: the dynamics criterion quantity.
        state = F.huber_loss(roll["x_hat"], fut_x)
        idx = [s - 1 for s in HORIZON_STEPS]
        rbce = F.binary_cross_entropy_with_logits(
            roll["logits"][:, idx], fut_y[:, idx], pos_weight=pos_weight)
        rinten = F.l1_loss(roll["intensity"][:, idx], fut_r[:, idx])
        total = total + 5.0 * state + rbce + rinten
        parts["rollout_state_huber"] = float(state.detach())
        parts["rollout_bce"] = float(rbce.detach())
        parts["rollout_intensity_l1"] = float(rinten.detach())
        return total, parts


def dynamics_mae(predicted, actual, last_observed) -> dict:
    """Rollout state MAE vs persistence, overall + per block.

    predicted/actual: (N, 10, 73) standardised; last_observed: (N, 73).
    Pure numpy so it is unit-testable without a trained model.
    """
    import numpy as np
    out = {}
    for step in (1, 2, 4, 10):
        i = step - 1
        entry = {
            "world_model_mae": float(np.abs(
                predicted[:, i, :] - actual[:, i, :]).mean()),
            "persistence_mae": float(np.abs(
                last_observed - actual[:, i, :]).mean()),
        }
        entry["beats_persistence"] = (
            entry["world_model_mae"] < entry["persistence_mae"])
        for name, (a, b) in zip(("aggregate", "host", "packet"), BLOCKS):
            entry[f"{name}_mae"] = float(np.abs(
                predicted[:, i, a:b] - actual[:, i, a:b]).mean())
            entry[f"{name}_persistence_mae"] = float(np.abs(
                last_observed[:, a:b] - actual[:, i, a:b]).mean())
        out[f"step_{step}"] = entry
    out["dynamics_pass"] = all(
        out[f"step_{s}"]["beats_persistence"] for s in (1, 2, 4))
    return out
