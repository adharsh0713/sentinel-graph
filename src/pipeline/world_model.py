"""Phase W2 world model (ADR-0039): RSSM-style latent dynamics.

Learns P(z_t | z_{t-1}, h_{t-1}) over 30s network states
(aggregate 24 + host 24 + coverage mask = 49 features).
Forecast = encode 10 observed states (posterior means), roll the
prior mean 10 steps, read attack risk off each simulated latent
state. Labels are never model inputs; they supervise the risk
readout and rollout loss during training only.
"""
from __future__ import annotations

import torch
from torch import nn

HORIZON_STEPS = (1, 2, 4, 10)  # 30/60/120/300s at 30s states


class WorldModel(nn.Module):
    def __init__(self, input_dim: int = 49, enc_dim: int = 128,
                 hidden: int = 128, latent: int = 32, dropout: float = 0.1):
        super().__init__()
        self.input_dim, self.enc_dim = input_dim, enc_dim
        self.hidden, self.latent = hidden, latent
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, enc_dim), nn.ReLU(),
            nn.Dropout(dropout), nn.Linear(enc_dim, enc_dim), nn.ReLU())
        self.gru = nn.GRUCell(latent + enc_dim, hidden)
        self.prior = nn.Sequential(
            nn.Linear(hidden, enc_dim), nn.ReLU(),
            nn.Linear(enc_dim, 2 * latent))
        self.posterior = nn.Sequential(
            nn.Linear(hidden + enc_dim, enc_dim), nn.ReLU(),
            nn.Linear(enc_dim, 2 * latent))
        self.decoder = nn.Sequential(
            nn.Linear(hidden + latent, enc_dim), nn.ReLU(),
            nn.Linear(enc_dim, input_dim))
        self.risk = nn.Sequential(
            nn.Linear(hidden + latent, enc_dim), nn.ReLU(),
            nn.Dropout(dropout), nn.Linear(enc_dim, 2))  # logit, intensity raw

    # ------------------------------------------------------------ pieces --
    @staticmethod
    def _dist(params: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        mean, log_std = params.chunk(2, dim=-1)
        return mean, log_std.clamp(-5.0, 2.0).exp()

    def _step_observe(self, h, z_prev, x_t, sample: bool):
        """One observed step: h_t from (z_{t-1}, enc(x_t)); posterior z_t."""
        enc = self.encoder(x_t)
        h = self.gru(torch.cat([z_prev, enc], -1), h)
        prior_mean, prior_std = self._dist(self.prior(h))
        post_mean, post_std = self._dist(
            self.posterior(torch.cat([h, enc], -1)))
        z = post_mean + post_std * torch.randn_like(post_mean) \
            if sample else post_mean
        return h, z, (prior_mean, prior_std), (post_mean, post_std)

    def _step_prior(self, h, z_prev, sample: bool):
        """One imagined step: no observation, z from prior (dynamics)."""
        zeros = torch.zeros(h.size(0), self.enc_dim,
                              dtype=h.dtype, device=h.device)
        h = self.gru(torch.cat([z_prev, zeros], -1), h)
        prior_mean, prior_std = self._dist(self.prior(h))
        z = prior_mean + prior_std * torch.randn_like(prior_mean) \
            if sample else prior_mean
        return h, z

    def _readout(self, h, z):
        hz = torch.cat([h, z], -1)
        x_hat = self.decoder(hz)
        risk = self.risk(hz)
        return x_hat, risk[:, 0], torch.sigmoid(risk[:, 1])

    def _init(self, batch: int, device) -> tuple[torch.Tensor, torch.Tensor]:
        return (torch.zeros(batch, self.hidden, device=device),
                torch.zeros(batch, self.latent, device=device))

    # -------------------------------------------------------------- API --
    def observe(self, x: torch.Tensor, sample: bool = False) -> dict:
        """Teacher-forced pass over observed states x: (B, T, D)."""
        h, z = self._init(x.size(0), x.device)
        x_hats, logits, intens, kls = [], [], [], []
        for t in range(x.size(1)):
            h, z, (pm, ps), (qm, qs) = self._step_observe(h, z, x[:, t], sample)
            x_hat, logit, inten = self._readout(h, z)
            # KL(q || p) per dim, summed over latent dims
            kl = (torch.log(ps / qs)
                  + (qs ** 2 + (qm - pm) ** 2) / (2 * ps ** 2) - 0.5).sum(-1)
            x_hats.append(x_hat); logits.append(logit)
            intens.append(inten); kls.append(kl)
        return {"x_hat": torch.stack(x_hats, 1),
                "logits": torch.stack(logits, 1),
                "intensity": torch.stack(intens, 1),
                "kl": torch.stack(kls, 1), "h": h, "z": z}

    def rollout(self, h: torch.Tensor, z: torch.Tensor, steps: int = 10,
                sample: bool = False) -> dict:
        """Imagine `steps` future states from latent (h, z)."""
        x_hats, logits, intens = [], [], []
        for _ in range(steps):
            h, z = self._step_prior(h, z, sample)
            x_hat, logit, inten = self._readout(h, z)
            x_hats.append(x_hat); logits.append(logit); intens.append(inten)
        return {"x_hat": torch.stack(x_hats, 1),
                "logits": torch.stack(logits, 1),
                "intensity": torch.stack(intens, 1)}

    def forecast(self, history: torch.Tensor, steps: int = 10) -> dict:
        """history (B, 10, D) standardised -> rollout risk timeline.

        Returns per-step risk probability (B, steps), intensity,
        decoded predicted states, and horizon risks (B, 4) at
        steps 1/2/4/10. Deterministic: posterior/prior means.
        """
        obs = self.observe(history, sample=False)
        roll = self.rollout(obs["h"], obs["z"], steps=steps, sample=False)
        risk = torch.sigmoid(roll["logits"])
        horizon_idx = [s - 1 for s in HORIZON_STEPS]
        return {"risk_timeline": risk,
                "intensity_timeline": roll["intensity"],
                "predicted_states": roll["x_hat"],
                "horizon_risk": risk[:, horizon_idx],
                "horizon_intensity": roll["intensity"][:, horizon_idx]}

    def loss(self, x: torch.Tensor, y: torch.Tensor, r: torch.Tensor,
             pos_weight: torch.Tensor, rollout_weight: float = 1.0,
             history: int = 10) -> tuple[torch.Tensor, dict]:
        """Composite supervised-dynamics loss (ADR-0039).

        x: (B, 20, D) standardised states; y/r: (B, 20) attack /
        intensity per state (supervision only, never inputs).
        """
        obs = self.observe(x, sample=True)
        recon = nn.functional.mse_loss(obs["x_hat"], x)
        kl = torch.clamp(obs["kl"], min=0.1 * self.latent).mean()
        bce = nn.functional.binary_cross_entropy_with_logits(
            obs["logits"], y, pos_weight=pos_weight)
        inten = nn.functional.l1_loss(obs["intensity"], r)
        total = recon + 0.1 * kl + bce + 2.0 * inten
        parts = {"recon": float(recon.detach()), "kl": float(kl.detach()),
                 "risk_bce": float(bce.detach()),
                 "intensity_l1": float(inten.detach())}
        if rollout_weight > 0:
            # Re-observe history only, then imagine the future.
            hist = self.observe(x[:, :history], sample=True)
            roll = self.rollout(hist["h"], hist["z"],
                                steps=x.size(1) - history, sample=True)
            idx = [s - 1 for s in HORIZON_STEPS]
            fut_y, fut_r = y[:, history:], r[:, history:]
            rbce = nn.functional.binary_cross_entropy_with_logits(
                roll["logits"][:, idx], fut_y[:, idx],
                pos_weight=pos_weight)
            rinten = nn.functional.l1_loss(
                roll["intensity"][:, idx], fut_r[:, idx])
            total = total + rollout_weight * (rbce + 2.0 * rinten)
            parts["rollout_bce"] = float(rbce.detach())
            parts["rollout_intensity_l1"] = float(rinten.detach())
        return total, parts
