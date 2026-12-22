"""World model v4 (ADR-0046): fix checkpoint strangling, inert KL,
anchor-blind decoder.

Changes vs v3 (ADR-0044/0045, dynamics FAIL, damped persistence
beat both): two-stage training (dynamics-only stage A, frozen
risk-head stage B), checkpoint selection on validation transition
rollout MAE / validation ROC (never risk-dominated composite),
free-bits KL floor removed so KL gradient is live, and the
residual decoder receives prev_compact as input so mean reversion
(delta = -k*prev) is directly expressible. Kept: agg24+host24+mask
input, compact 23-dim state, transition-weighted rollout loss,
deterministic prior-mean rollout, near-persistence init.
Labels are never inputs.
"""
from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F

HORIZON_STEPS = (1, 2, 4, 10)  # 30/60/120/300s at 30s states
BLOCKS = ((0, 24), (24, 48))  # aggregate, host
INPUT_DIM = 49  # 24+24 blocks + coverage mask (last)
# Compact predicted-state dims (indices into the 49-dim state),
# selected pre-training from train/validation only (ADR-0044):
# step-1 persistence MAE >= 0.10, lag-1 autocorr >= 0.50,
# attack relevance >= 0.15.
COMPACT_IDX = (2, 4, 5, 8, 9, 10, 11, 14, 15, 17, 18, 20, 23,
               29, 33, 34, 35, 37, 39, 40, 41, 44, 46)
COMPACT_DIM = len(COMPACT_IDX)
TRANSITION_WEIGHT = 4.0


class WorldModelV4(nn.Module):
    def __init__(self, input_dim: int = INPUT_DIM, block_dim: int = 64,
                 enc_dim: int = 128, hidden: int = 192, latent: int = 64,
                 decoder_dim: int = 256, dropout: float = 0.1):
        super().__init__()
        assert input_dim == INPUT_DIM, "v4 contract is agg24+host24+mask"
        self.input_dim, self.enc_dim = input_dim, enc_dim
        self.hidden, self.latent = hidden, latent
        self.register_buffer(
            "compact_idx", torch.tensor(COMPACT_IDX, dtype=torch.long))
        self.block_encoders = nn.ModuleList(
            nn.Sequential(nn.Linear(24, block_dim), nn.ReLU(),
                          nn.Dropout(dropout))
            for _ in BLOCKS)
        self.enc_proj = nn.Sequential(
            nn.Linear(2 * block_dim + 1, enc_dim), nn.ReLU())
        self.gru = nn.GRUCell(latent + enc_dim, hidden)
        self.prior = nn.Sequential(
            nn.Linear(hidden, enc_dim), nn.ReLU(),
            nn.Linear(enc_dim, 2 * latent))
        self.posterior = nn.Sequential(
            nn.Linear(hidden + enc_dim, enc_dim), nn.ReLU(),
            nn.Linear(enc_dim, 2 * latent))
        # Residual decoder over compact dims only: persistence + delta.
        self.decoder = nn.Sequential(
            nn.Linear(hidden + latent + COMPACT_DIM, decoder_dim), nn.ReLU(),
            nn.Dropout(dropout), nn.Linear(decoder_dim, COMPACT_DIM))
        # Near-persistence init (ADR-0044/0046): deltas must earn magnitude.
        nn.init.normal_(self.decoder[-1].weight, std=0.01)
        nn.init.zeros_(self.decoder[-1].bias)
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
        parts.append(x_t[:, 48:49])  # coverage mask
        return self.enc_proj(torch.cat(parts, -1))

    def compact(self, x: torch.Tensor) -> torch.Tensor:
        return x.index_select(-1, self.compact_idx)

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

    def _readout(self, h, z, prev_compact):
        hz = torch.cat([h, z], -1)
        x_hat = prev_compact + self.decoder(
            torch.cat([hz, prev_compact], -1))  # anchor-conditioned delta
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
        """Teacher-forced pass over observed states x: (B, T, 49).

        x_hat is the compact 23-dim prediction at each step.
        """
        h, z = self._init(x.size(0), x.device)
        x_hats, logits, intens, kls = [], [], [], []
        prev = torch.zeros(x.size(0), COMPACT_DIM, device=x.device)
        for t in range(x.size(1)):
            h, z, (pm, ps), (qm, qs) = self._step_observe(h, z, x[:, t], sample)
            x_hat, logit, inten = self._readout(h, z, prev)
            kl_prior = self._kl(qm.detach(), qs.detach(), pm, ps).sum(-1)
            kl_post = self._kl(qm, qs, pm.detach(), ps.detach()).sum(-1)
            kl = 0.8 * kl_prior + 0.2 * kl_post
            x_hats.append(x_hat); logits.append(logit)
            intens.append(inten); kls.append(kl)
            prev = self.compact(x[:, t])
        return {"x_hat": torch.stack(x_hats, 1),
                "logits": torch.stack(logits, 1),
                "intensity": torch.stack(intens, 1),
                "kl": torch.stack(kls, 1), "h": h, "z": z}

    def rollout(self, h, z, prev_compact, steps: int = 10,
                sample: bool = False) -> dict:
        """Imagine `steps` future compact states from last observed."""
        x_hats, logits, intens = [], [], []
        prev = prev_compact
        for _ in range(steps):
            h, z = self._step_prior(h, z, sample)
            x_hat, logit, inten = self._readout(h, z, prev)
            x_hats.append(x_hat); logits.append(logit); intens.append(inten)
            prev = x_hat
        return {"x_hat": torch.stack(x_hats, 1),
                "logits": torch.stack(logits, 1),
                "intensity": torch.stack(intens, 1)}

    def forecast(self, history: torch.Tensor, steps: int = 10) -> dict:
        """history (B, 10, 49) standardised -> rollout risk timeline."""
        obs = self.observe(history, sample=False)
        roll = self.rollout(obs["h"], obs["z"],
                            self.compact(history[:, -1]),
                            steps=steps, sample=False)
        risk = torch.sigmoid(roll["logits"])
        idx = [s - 1 for s in HORIZON_STEPS]
        return {"risk_timeline": risk,
                "intensity_timeline": roll["intensity"],
                "predicted_states": roll["x_hat"],  # compact 23-dim
                "horizon_risk": risk[:, idx],
                "horizon_intensity": roll["intensity"][:, idx]}

    def loss(self, x, y, r, pos_weight, history: int = 10, taus=None):
        """Composite loss (ADR-0044 weights).

        x: (B, 20, 49) standardised; y/r: (B, 20) supervision only.
        taus: (10,) validation transition thresholds per rollout
        step; transition window-steps get TRANSITION_WEIGHT in the
        rollout state loss. Deterministic prior-mean rollout.
        """
        obs = self.observe(x, sample=True)
        recon = F.huber_loss(obs["x_hat"], self.compact(x))
        kl = obs["kl"].mean()  # ADR-0046: no free-bits floor, live gradient
        bce = F.binary_cross_entropy_with_logits(
            obs["logits"], y, pos_weight=pos_weight)
        inten = F.l1_loss(obs["intensity"], r)
        total = 2.0 * recon + 0.1 * kl + bce + inten
        parts = {"recon": float(recon.detach()), "kl": float(kl.detach()),
                 "risk_bce": float(bce.detach()),
                 "intensity_l1": float(inten.detach())}

        hist = self.observe(x[:, :history], sample=True)
        roll = self.rollout(hist["h"], hist["z"],
                            self.compact(x[:, history - 1]),
                            steps=x.size(1) - history, sample=False)
        fut_x = self.compact(x[:, history:])
        fut_y, fut_r = y[:, history:], r[:, history:]
        per = F.huber_loss(roll["x_hat"], fut_x, reduction="none").mean(-1)
        if taus is not None:
            last = self.compact(x[:, history - 1]).unsqueeze(1)
            delta = (fut_x - last).abs().mean(-1)  # (B, steps)
            w = torch.where(delta > taus.to(x.device).unsqueeze(0),
                            torch.full_like(delta, TRANSITION_WEIGHT),
                            torch.ones_like(delta))
            state = (w * per).sum() / w.sum()
            parts["transition_frac"] = float((w > 1).float().mean().detach())
        else:
            state = per.mean()
        idx = [s - 1 for s in HORIZON_STEPS]
        rbce = F.binary_cross_entropy_with_logits(
            roll["logits"][:, idx], fut_y[:, idx], pos_weight=pos_weight)
        rinten = F.l1_loss(roll["intensity"][:, idx], fut_r[:, idx])
        total = total + 5.0 * state + rbce + rinten
        parts["rollout_state_huber"] = float(state.detach())
        parts["rollout_bce"] = float(rbce.detach())
        parts["rollout_intensity_l1"] = float(rinten.detach())
        return total, parts

    def dynamics_loss(self, x, history: int = 10, taus=None):
        """Stage A objective (ADR-0046): state content only.

        Reconstruction + live KL + transition-weighted rollout
        state loss. No risk/intensity gradients touch the latent.
        """
        obs = self.observe(x, sample=True)
        recon = F.huber_loss(obs["x_hat"], self.compact(x))
        kl = obs["kl"].mean()
        hist = self.observe(x[:, :history], sample=True)
        roll = self.rollout(hist["h"], hist["z"],
                            self.compact(x[:, history - 1]),
                            steps=x.size(1) - history, sample=False)
        fut_x = self.compact(x[:, history:])
        per = F.huber_loss(roll["x_hat"], fut_x, reduction="none").mean(-1)
        if taus is not None:
            last = self.compact(x[:, history - 1]).unsqueeze(1)
            delta = (fut_x - last).abs().mean(-1)
            w = torch.where(delta > taus.to(x.device).unsqueeze(0),
                            torch.full_like(delta, TRANSITION_WEIGHT),
                            torch.ones_like(delta))
            state = (w * per).sum() / w.sum()
            tfrac = float((w > 1).float().mean().detach())
        else:
            state, tfrac = per.mean(), 0.0
        total = 2.0 * recon + 0.1 * kl + 5.0 * state
        parts = {"recon": float(recon.detach()), "kl": float(kl.detach()),
                 "rollout_state_huber": float(state.detach()),
                 "transition_frac": tfrac}
        return total, parts

    def risk_loss(self, x, y, r, pos_weight, history: int = 10):
        """Stage B objective (ADR-0046): risk head on frozen dynamics."""
        # Caller freezes every non-risk parameter (ADR-0046 stage
        # B) and puts non-risk modules in eval mode; gradients then
        # flow only into the risk head.
        obs = self.observe(x, sample=False)
        hist = self.observe(x[:, :history], sample=False)
        roll = self.rollout(hist["h"], hist["z"],
                            self.compact(x[:, history - 1]),
                            steps=x.size(1) - history, sample=False)
        idx = [s - 1 for s in HORIZON_STEPS]
        bce = F.binary_cross_entropy_with_logits(
            obs["logits"], y, pos_weight=pos_weight)
        inten = F.l1_loss(obs["intensity"], r)
        rbce = F.binary_cross_entropy_with_logits(
            roll["logits"][:, idx], y[:, history:][:, idx],
            pos_weight=pos_weight)
        rinten = F.l1_loss(roll["intensity"][:, idx], r[:, history:][:, idx])
        total = bce + inten + rbce + rinten
        parts = {"risk_bce": float(bce.detach()),
                 "rollout_bce": float(rbce.detach())}
        return total, parts


def dynamics_report(predicted_compact, actual_full, last_full,
                    taus, attack_future, attack_last,
                    train_mean_full, damped_k) -> dict:
    """Dynamics MAE vs persistence/baselines (ADR-0044/0046).

    predicted_compact: (N, 10, 23) standardised ensemble rollout.
    actual_full: (N, 10, 48); last_full: (N, 48) last observed.
    taus: dict step->validation transition threshold (compact).
    attack_future: (N, 10) 0/1; attack_last: (N,).
    train_mean_full: (48,) standardised train mean (~0).
    damped_k: dict step->validation-chosen damping coefficient.
    Pure numpy so it is unit-testable without a trained model.
    """
    import numpy as np
    idx = list(COMPACT_IDX)
    actual_c = actual_full[:, :, idx]
    last_c = last_full[:, idx]
    mean_c = train_mean_full[idx]
    out = {}
    for step in (1, 2, 4, 10):
        i = step - 1
        pred, act, last = predicted_compact[:, i], actual_c[:, i], last_c
        delta = np.abs(act - last).mean(1)
        trans = delta > taus[step]
        label_change = attack_future[:, i] != attack_last

        def mae(p, mask=None):
            err = np.abs(p - act).mean(1)
            return float(err[mask].mean()) if mask is not None else float(err.mean())

        entry = {
            "world_model_mae": mae(pred),
            "persistence_mae": mae(last),
            "transition_n": int(trans.sum()),
            "transition_world_model_mae": mae(pred, trans),
            "transition_persistence_mae": mae(last, trans),
            "transition_train_mean_mae": mae(
                np.tile(mean_c, (len(act), 1)), trans),
            "transition_damped_persistence_mae": mae(
                last + damped_k[step] * (mean_c - last), trans),
            "damped_k": float(damped_k[step]),
            "label_change_n": int(label_change.sum()),
            "label_change_world_model_mae": (
                mae(pred, label_change) if label_change.any() else None),
            "label_change_persistence_mae": (
                mae(last, label_change) if label_change.any() else None),
        }
        entry["beats_persistence"] = (
            entry["world_model_mae"] < entry["persistence_mae"])
        entry["transition_beats_persistence"] = (
            entry["transition_world_model_mae"]
            < entry["transition_persistence_mae"])
        entry["transition_beats_damped_persistence"] = (
            entry["transition_world_model_mae"]
            < entry["transition_damped_persistence_mae"])
        entry["transition_gap_to_damped"] = (
            entry["transition_world_model_mae"]
            - entry["transition_damped_persistence_mae"])
        # Full 48-dim diagnostic: non-compact dims persistence-filled.
        full_pred = np.repeat(last_full[:, None, :], 1, axis=1)[:, 0].copy()
        full_pred[:, idx] = pred
        entry["full48_world_model_mae"] = float(
            np.abs(full_pred - actual_full[:, i]).mean())
        entry["full48_persistence_mae"] = float(
            np.abs(last_full - actual_full[:, i]).mean())
        out[f"step_{step}"] = entry
    # ADR-0046: PASS requires beating persistence AND damped
    # persistence on transitions at steps 1/2/4 (harder than v3).
    out["dynamics_pass_vs_persistence"] = all(
        out[f"step_{s}"]["transition_beats_persistence"] for s in (1, 2, 4))
    out["dynamics_pass"] = all(
        out[f"step_{s}"]["transition_beats_persistence"]
        and out[f"step_{s}"]["transition_beats_damped_persistence"]
        for s in (1, 2, 4))
    out["overall_compact_pass"] = all(
        out[f"step_{s}"]["beats_persistence"] for s in (1, 2, 4))
    return out
