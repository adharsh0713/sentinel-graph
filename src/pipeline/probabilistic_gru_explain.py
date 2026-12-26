"""Trajectory attribution for the probabilistic-GRU challenger.

Method: gradient x input (NOT SHAP) through the *deterministic*
(median/mean-state) free-running rollout: history phi -> GRU ->
generated states fed back step by step -> risk readout at the
horizon. The sampled rollout is not differentiable, so attribution
is defined on the deterministic trajectory and labelled as such;
spread features enter the readout as zero on this path.

A perturbation check accompanies every attribution: masking the
top-k attributed features (to train-mean phi) across the history
must move the deterministic risk more than masking bottom-k or
random-k features. If it does not, the check reports failure
plainly instead of dressing up the ranking.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from src.pipeline.probabilistic_gru import (
    FEATURES, GROUP_IDX, GROUP_OF, HORIZON_STEPS, Member,
    ProbabilisticGRU, ProbabilisticGRUEnsemble, readout_features)


def _deterministic_state_diff(model: ProbabilisticGRU,
                              params: torch.Tensor) -> torch.Tensor:
    """Differentiable twin of ProbabilisticGRU.deterministic_state."""
    cols: list[torch.Tensor] = [None] * 48  # type: ignore[list-item]
    for g, idx in GROUP_IDX.items():
        p = params[:, model._group_slices[g]].reshape(
            params.shape[0], len(idx), -1)
        if g in ("A", "C"):
            pi = torch.sigmoid(p[..., 0])
            phi = p[..., 1] * model.phi_std[idx] + model.phi_mean[idx]
            val = (torch.expm1(phi.clamp(max=30.0)).clamp(min=0.0)
                   if g == "A" else phi.clamp(min=0.0))
            out = torch.where(pi >= 0.5, torch.zeros_like(val), val)
        elif g == "B":
            pi = F.softmax(p[..., :3], -1)
            mu = torch.sigmoid(p[..., 3])
            out = pi[..., 2] + pi[..., 1] * mu
        else:
            pi0 = torch.sigmoid(p[..., 0])
            mu = torch.sigmoid(p[..., 1])
            out = (1.0 - pi0) * 2.0 * mu
        for local, j in enumerate(idx):
            cols[j] = out[:, local]
    return torch.stack(cols, -1)


def _project_diff(model: ProbabilisticGRU,
                  x: torch.Tensor) -> torch.Tensor:
    lo = torch.maximum(model.clip_lo, torch.zeros(48))
    hi = model.clip_hi.clone()
    for g, cap in (("B", 1.0), ("D", 2.0)):
        hi[GROUP_IDX[g]] = torch.minimum(
            hi[GROUP_IDX[g]], torch.full_like(hi[GROUP_IDX[g]], cap))
    return torch.minimum(torch.maximum(x, lo), hi)


def _impute_diff(model: ProbabilisticGRU, x: torch.Tensor,
                 mask: torch.Tensor) -> torch.Tensor:
    host = torch.where(
        (mask <= 0).unsqueeze(-1),
        model.host_impute_mean.unsqueeze(0).expand_as(x[:, 24:]),
        x[:, 24:])
    return torch.cat([x[:, :24], host], -1)


def _deterministic_risk(member: Member, phi_std: torch.Tensor,
                        masks: torch.Tensor, horizon_step: int
                        ) -> torch.Tensor:
    """Sustained-risk logit at ``horizon_step`` on the deterministic
    trajectory. ``phi_std`` is (1, 10, 48), masks (10,)."""
    model = member.dynamics
    model.eval()
    if member.readout is not None:
        member.readout.eval()
    h = prev_phi = None
    last_observed = None
    for t in range(phi_std.shape[1]):
        phi_t = phi_std[:, t]
        delta = torch.zeros_like(phi_t) if prev_phi is None \
            else phi_t - prev_phi
        u = torch.cat([phi_t, masks[t].reshape(1, 1), delta], -1)
        e = F.relu(model.proj(u))
        h = model.gru(e, h)
        prev_phi = phi_t
    # Last observed raw state for the readout delta term: invert phi
    # approximately via the model's own transform constants is not
    # needed -- readout_features standardises raw input, so pass a
    # raw state whose phi is the history phi by construction using
    # phi_inverse on unstandardised phi.
    from src.pipeline.probabilistic_gru import phi_inverse
    last_phi = phi_std[:, -1] * model.phi_std + model.phi_mean
    last_observed = phi_inverse(last_phi)
    last_observed = _impute_diff(model, last_observed, masks[-1:])
    fut_mask = masks[-1]
    x_hat = None
    for k in range(1, horizon_step + 1):
        params = model.params_from_h(h)
        x_hat = _deterministic_state_diff(model, params)
        x_hat = _project_diff(model, x_hat)
        x_hat = _impute_diff(model, x_hat, fut_mask.reshape(1))
        if k < horizon_step:
            h, prev_phi = model.step(x_hat, fut_mask.reshape(1), h,
                                     prev_phi)
        else:
            # Readout consumes h after consuming generated states
            # to k (design Section 6), matching rollout_batch.
            h, prev_phi = model.step(x_hat, fut_mask.reshape(1), h,
                                     prev_phi)
    spread = torch.zeros(1, 4)
    feats = readout_features(model, h, x_hat, last_observed, spread)
    hi = HORIZON_STEPS.index(horizon_step)
    logits = member.readout(
        feats, torch.full((1,), hi, dtype=torch.long))
    return logits[0, 0]     # sustained logit


def trajectory_attribution(ensemble: ProbabilisticGRUEnsemble,
                           history: np.ndarray, masks: np.ndarray,
                           horizon_step: int = 10, top_k: int = 5,
                           random_draws: int = 8, seed: int = 0
                           ) -> dict:
    """Gradient x input attribution + perturbation check.

    Returns per-feature signed attribution (summed over history
    steps, averaged over members), the ranking, deterministic risk,
    and the perturbation validation. Method is labelled
    gradient-times-input, not SHAP.
    """
    if horizon_step not in HORIZON_STEPS:
        raise ValueError(f"horizon_step must be in {HORIZON_STEPS}")
    history = np.asarray(history, dtype=np.float32)
    masks = np.asarray(masks, dtype=np.float32)
    if history.shape != (10, 48) or masks.shape != (10,):
        raise ValueError("history must be (10,48), masks (10,)")
    if not np.isfinite(history).all():
        raise ValueError("history contains NaN/inf")

    per_member_attr = []
    risks = []
    phi_by_member = []
    for member in ensemble.members:
        if member.readout is None:
            raise ValueError("member has no risk readout")
        model = member.dynamics
        hist_t = torch.tensor(history[None])
        msk_t = torch.tensor(masks[None])
        for t in range(10):
            hist_t[:, t] = model.apply_mask_imputation(
                hist_t[:, t], msk_t[:, t])
        phi = model.standardise_phi(hist_t).detach()
        phi_by_member.append(phi)
        phi_leaf = phi.clone().requires_grad_(True)
        logit = _deterministic_risk(member, phi_leaf,
                                    torch.tensor(masks),
                                    horizon_step)
        logit.backward()
        attr = (phi_leaf.grad * phi_leaf.detach())[0].numpy()  # (10,48)
        per_member_attr.append(attr)
        risks.append(float(torch.sigmoid(logit.detach())))
    attr_mean = np.mean(per_member_attr, axis=0)        # (10,48)
    per_feature = attr_mean.sum(0)
    ranking = np.argsort(-np.abs(per_feature))

    def perturbed_risk(feature_idx: list[int]) -> float:
        member_risks = []
        for member, phi in zip(ensemble.members, phi_by_member):
            phi_p = phi.clone()
            phi_p[:, :, feature_idx] = 0.0   # train-mean phi
            with torch.no_grad():
                logit = _deterministic_risk(
                    member, phi_p, torch.tensor(masks), horizon_step)
            member_risks.append(float(torch.sigmoid(logit)))
        return float(np.mean(member_risks))

    base_risk = float(np.mean(risks))
    top_idx = ranking[:top_k].tolist()
    bottom_idx = ranking[-top_k:].tolist()
    rng = np.random.default_rng(seed)
    random_deltas = []
    for _ in range(random_draws):
        idx = rng.choice(48, size=top_k, replace=False).tolist()
        random_deltas.append(abs(perturbed_risk(idx) - base_risk))
    top_delta = abs(perturbed_risk(top_idx) - base_risk)
    bottom_delta = abs(perturbed_risk(bottom_idx) - base_risk)
    random_delta = float(np.mean(random_deltas)) if random_deltas else 0.0
    return {
        "method": "gradient-times-input through deterministic "
                  "free-running rollout (not SHAP)",
        "horizon_step": horizon_step,
        "horizon_seconds": horizon_step * 30,
        "deterministic_sustained_risk": base_risk,
        "per_feature": [
            {"feature": FEATURES[j], "group": GROUP_OF[FEATURES[j]],
             "attribution": float(per_feature[j]),
             "abs_attribution": float(abs(per_feature[j]))}
            for j in ranking],
        "top_features": [FEATURES[j] for j in top_idx],
        "perturbation_check": {
            "top_k": top_k,
            "masking": "phi set to train mean (0 in standardised "
                       "phi space) across all history steps",
            "top_k_risk_delta": float(top_delta),
            "bottom_k_risk_delta": float(bottom_delta),
            "random_k_risk_delta_mean": random_delta,
            "passed": bool(top_delta > bottom_delta
                           and top_delta > random_delta),
        },
    }
