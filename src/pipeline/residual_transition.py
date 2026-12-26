"""Ridge-anchored residual transition model (ADR-0081, Stages 4+5).

One-step transition in train-standardised 48-feature space:
    S' = ridge1(S) + g * r(history)
where ridge1 is the fixed alpha=1.0 ridge-AR anchor (weights supplied,
never learned here), r is a GRU residual head zero-initialised so the
model starts exactly at the anchor, and g in [0,1] is a learned
change-gate (hurdle variants; g=1 fixed otherwise). Probabilistic
variant adds per-feature sigma and a zero-change mixture component
centred at persistence. Free-running rollout feeds generated states
back as history; the interface accepts no true future state.
Champion sentinelnet-ens5-v1 is untouched by this module.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

STATE_DIM = 48
INPUT_DIM = 97  # state 48 + mask 1 + delta 48
FORBIDDEN_DAYS = {"Wednesday-28-02-2018", "Thursday-01-03-2018",
                  "Friday-02-03-2018"}


def assert_no_forbidden(days) -> None:
    bad = FORBIDDEN_DAYS.intersection(days)
    if bad:
        raise RuntimeError(f"refusing exposed test days: {sorted(bad)}")


class ResidualTransition(nn.Module):
    def __init__(self, hidden: int = 96, dropout: float = 0.1,
                 hurdle: bool = True, probabilistic: bool = False,
                 sigma0: torch.Tensor | None = None):
        super().__init__()
        self.hurdle = hurdle
        self.probabilistic = probabilistic
        self.proj = nn.Linear(INPUT_DIM, hidden)
        self.drop = nn.Dropout(dropout)
        self.gru = nn.GRU(hidden, hidden, num_layers=1, batch_first=True)
        self.residual_head = nn.Linear(hidden, STATE_DIM)
        nn.init.zeros_(self.residual_head.weight)
        nn.init.zeros_(self.residual_head.bias)
        self.gate_head = nn.Linear(hidden, 1)
        nn.init.zeros_(self.gate_head.weight)
        nn.init.zeros_(self.gate_head.bias)  # g = 0.5 at init
        if probabilistic:
            self.logsigma_head = nn.Linear(hidden, STATE_DIM)
            nn.init.zeros_(self.logsigma_head.weight)
            nn.init.constant_(self.logsigma_head.bias, -1.2)
            self.pi0_head = nn.Linear(hidden, 1)
            nn.init.zeros_(self.pi0_head.weight)
            nn.init.constant_(self.pi0_head.bias, -1.0)  # pi0 ~ 0.27
        if sigma0 is None:
            sigma0 = torch.full((STATE_DIM,), 0.15)
        self.register_buffer("sigma0", sigma0.float())

    def encode(self, hist: torch.Tensor, masks: torch.Tensor) -> torch.Tensor:
        """hist (B,T,48) standardised, masks (B,T) -> last hidden (B,H)."""
        hist = hist.clamp(-8.0, 8.0)  # input clip; eval space unclipped
        delta = torch.zeros_like(hist)
        delta[:, 1:] = hist[:, 1:] - hist[:, :-1]
        u = torch.cat([hist, masks.unsqueeze(-1), delta], dim=-1)
        h, _ = self.gru(self.drop(F.relu(self.proj(u))))
        return h[:, -1]

    def step(self, hist, masks, anchor_w: torch.Tensor) -> dict:
        """One transition. anchor_w (49,48): row0 intercept."""
        h = self.encode(hist, masks)
        last = hist[:, -1]
        anchor = torch.cat([torch.ones_like(last[:, :1]), last], 1) @ anchor_w
        residual = self.residual_head(h)
        if self.hurdle:
            gate = torch.sigmoid(self.gate_head(h))  # (B,1)
        else:
            gate = torch.ones_like(last[:, :1])
        mu = anchor + gate * residual
        out = {"mu": mu, "anchor": anchor, "residual": residual,
               "gate": gate.squeeze(-1), "prev": last}
        if self.probabilistic:
            sigma = (F.softplus(self.logsigma_head(h)) + 0.05).clamp(max=2.0)
            pi0 = torch.sigmoid(self.pi0_head(h)).squeeze(-1)  # (B,)
            out["sigma"] = sigma
            out["pi0"] = pi0
            out["mean"] = pi0.unsqueeze(-1) * last + (1 - pi0.unsqueeze(-1)) * mu
        else:
            out["mean"] = mu
        return out

    def rollout(self, hist, masks, anchor_w, steps: int = 10,
                sample: bool = False,
                generator: torch.Generator | None = None,
                detach_feedback: bool = False) -> dict:
        """Free-running rollout; generated states fed back, mask carried.

        Returns stacked (B,steps,48) mean/mu and (B,steps) gate/pi0,
        plus sampled trajectories when sample=True (probabilistic only).
        """
        preds, mus, gates, pi0s, sigmas, samples = [], [], [], [], [], []
        cur_hist, cur_masks = hist, masks
        for _ in range(steps):
            out = self.step(cur_hist, cur_masks, anchor_w)
            nxt = out["mean"]
            if sample:
                if not self.probabilistic:
                    raise ValueError("sampling requires probabilistic variant")
                b = hist.shape[0]
                choose0 = (torch.rand(b, 1, generator=generator)
                           < out["pi0"].unsqueeze(-1))
                eps = torch.randn(b, STATE_DIM, generator=generator)
                samp_mu = out["mu"] + eps * out["sigma"]
                samp_0 = out["prev"] + eps * self.sigma0
                nxt_sample = torch.where(choose0, samp_0, samp_mu)
                samples.append(nxt_sample)
                nxt = nxt_sample
            preds.append(out["mean"])
            mus.append(out["mu"])
            gates.append(out["gate"])
            if self.probabilistic:
                pi0s.append(out["pi0"])
                sigmas.append(out["sigma"])
            feed = nxt.detach() if detach_feedback else nxt
            feed = feed.clamp(-8.0, 8.0)
            cur_hist = torch.cat([cur_hist[:, 1:], feed.unsqueeze(1)], 1)
            cur_masks = torch.cat([cur_masks[:, 1:], cur_masks[:, -1:]], 1)
        result = {"mean": torch.stack(preds, 1), "mu": torch.stack(mus, 1),
                  "gate": torch.stack(gates, 1)}
        if self.probabilistic:
            result["pi0"] = torch.stack(pi0s, 1)
            result["sigma"] = torch.stack(sigmas, 1)
        if sample:
            result["samples"] = torch.stack(samples, 1)
        return result


def mixture_nll(out: dict, target: torch.Tensor,
                sigma0: torch.Tensor) -> torch.Tensor:
    """Per-feature zero-change mixture NLL, mean over batch/features."""
    pi0 = out["pi0"].unsqueeze(-1).clamp(1e-6, 1 - 1e-6)
    logp_mu = -0.5 * (((target - out["mu"]) / out["sigma"]) ** 2) \
        - torch.log(out["sigma"]) - 0.9189385332046727
    logp_0 = -0.5 * (((target - out["prev"]) / sigma0) ** 2) \
        - torch.log(sigma0) - 0.9189385332046727
    logp = torch.logsumexp(
        torch.stack([torch.log(pi0) + logp_0,
                     torch.log1p(-pi0) + logp_mu]), 0)
    return -logp.mean()
