"""Probabilistic GRU challenger (ADR-0076/0077; design frozen in
``docs/research/probabilistic_gru_design.md``).

Observation-space transition model ``p(x_{t+1} | S_{t-9:t})`` over the
existing 49 schema (24 aggregate + 24 host generated, coverage mask
conditioned and never generated), free-running sampled rollout with
Monte-Carlo uncertainty propagation, and a risk readout trained on
generated states with stop-gradient into the dynamics. The champion
(``sentinelnet-ens5-v1``) is untouched; this module is research /
candidate only and is never the serving default.

Feature groups (design Section 3 lists govern). Note: the design
text counts Group A as 15 and Group B as 17, but its own lists
contain 16 and 18 names respectively (14 aggregate + 2 host in A;
10 aggregate + 8 host in B) and only 16+18+13+1 sums to the 48
generated features. The lists are implemented as written; the
count discrepancy is recorded here and in the training report.

- A (16): zero-inflated Student-t on ``log1p(x)``.
- B (18): zero-and-one-inflated Beta on [0, 1].
- C (13): zero-inflated Student-t on stored log-counts.
- D (1):  scaled zero-inflated Beta on [0, 2] (coverage_ratio).

NLL is the proper mixed discrete/continuous log-likelihood in raw
schema space (hurdle masses at exact endpoints, densities with the
transform/standardisation Jacobians elsewhere), averaged per feature
within group, groups weighted A/B/C 1.0, D 0.25.

Risk readout objectives are separate heads: sustained risk
(attack present at t+k), onset risk (attack at t+k and no attack in
the last observed state), and intensity. Labels are training targets
only; the readout consumes generated states, the recurrent state
after consuming them, their delta vs the last observed state,
per-group predictive spread, and a horizon embedding.
"""
from __future__ import annotations

import hashlib
import json
import math
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Optional, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

SCHEMA_VERSION = 1
HISTORY_STEPS = 10
HORIZON_STEPS = (1, 2, 4, 10)
ROLLOUT_STEPS = 10
BETA_EPS = 1e-3
NU_MIN, NU_MAX = 2.5, 30.0

AGGREGATE_FEATURES = [
    "total_packets_mean", "total_packets_sum", "total_packets_max",
    "total_bytes_mean", "total_bytes_sum", "total_bytes_max",
    "avg_packet_size_mean", "avg_packet_size_max",
    "fwd_ratio_mean", "fwd_ratio_max", "bwd_ratio_mean", "bwd_ratio_max",
    "byte_rate_mean", "byte_rate_max", "packet_rate_mean", "packet_rate_max",
    "syn_rate_mean", "syn_rate_max", "ack_rate_mean", "ack_rate_max",
    "rst_rate_mean", "rst_rate_max",
    "flow_duration_mean", "flow_duration_max",
]
HOST_FEATURES = [
    "log_active_src_hosts", "log_active_dst_hosts",
    "log_distinct_src_all", "log_distinct_dst_all",
    "log_new_src_hosts", "new_src_rate",
    "log_edge_count", "log_new_edges", "new_edge_rate",
    "log_fan_out_max", "log_fan_in_max",
    "max_host_packet_share", "syn_ratio_host_max", "rst_ratio_host_max",
    "log_external_peers_max", "dst_port_entropy",
    "log_distinct_dst_ports", "rare_port_packet_frac",
    "log_rare_port_hosts", "small_packet_frac", "burstiness_cv",
    "syn_noack_frac", "log_coverage_packets", "coverage_ratio",
]
FEATURES = AGGREGATE_FEATURES + HOST_FEATURES  # 48 generated
MASK_FEATURE = "host_coverage_mask"

GROUP_FEATURES: dict[str, list[str]] = {
    "A": [
        "total_packets_mean", "total_packets_sum", "total_packets_max",
        "total_bytes_mean", "total_bytes_sum", "total_bytes_max",
        "avg_packet_size_mean", "avg_packet_size_max",
        "byte_rate_mean", "byte_rate_max",
        "packet_rate_mean", "packet_rate_max",
        "flow_duration_mean", "flow_duration_max",
        "dst_port_entropy", "burstiness_cv",
    ],
    "B": [
        "fwd_ratio_mean", "fwd_ratio_max", "bwd_ratio_mean", "bwd_ratio_max",
        "syn_rate_mean", "syn_rate_max", "ack_rate_mean", "ack_rate_max",
        "rst_rate_mean", "rst_rate_max",
        "new_src_rate", "new_edge_rate", "max_host_packet_share",
        "syn_ratio_host_max", "rst_ratio_host_max",
        "rare_port_packet_frac", "small_packet_frac", "syn_noack_frac",
    ],
    "C": [
        "log_active_src_hosts", "log_active_dst_hosts",
        "log_distinct_src_all", "log_distinct_dst_all",
        "log_new_src_hosts", "log_edge_count", "log_new_edges",
        "log_fan_out_max", "log_fan_in_max", "log_external_peers_max",
        "log_distinct_dst_ports", "log_rare_port_hosts",
        "log_coverage_packets",
    ],
    "D": ["coverage_ratio"],
}
GROUP_OF = {name: g for g, names in GROUP_FEATURES.items() for name in names}
GROUP_IDX = {g: [FEATURES.index(n) for n in names]
             for g, names in GROUP_FEATURES.items()}
GROUP_WEIGHTS = {"A": 1.0, "B": 1.0, "C": 1.0, "D": 0.25}
TRANSFORMS = {"A": "log1p", "B": "logit_eps1e-3", "C": "identity",
              "D": "logit_x_over_2_eps1e-3"}
# Head parameter width per feature, by group.
PARAM_WIDTH = {"A": 3, "B": 5, "C": 3, "D": 3}
assert sorted(GROUP_OF) == sorted(FEATURES) and len(FEATURES) == 48
assert {g: len(v) for g, v in GROUP_FEATURES.items()} == {
    "A": 16, "B": 18, "C": 13, "D": 1}


def schema_sha256() -> str:
    """Hash over feature names + group assignment + transforms."""
    canonical = {
        "schema_version": SCHEMA_VERSION,
        "features": FEATURES,
        "mask": MASK_FEATURE,
        "groups": {g: GROUP_FEATURES[g] for g in "ABCD"},
        "transforms": TRANSFORMS,
        "families": {
            "A": "zero_inflated_student_t_log1p",
            "B": "zero_one_inflated_beta",
            "C": "zero_inflated_student_t_logcount",
            "D": "scaled_zero_inflated_beta_0_2",
        },
    }
    blob = json.dumps(canonical, sort_keys=True,
                      separators=(",", ":")).encode()
    return hashlib.sha256(blob).hexdigest()


def config_sha256(config: dict) -> str:
    blob = json.dumps(config, sort_keys=True, default=str,
                      separators=(",", ":")).encode()
    return hashlib.sha256(blob).hexdigest()


def scheduled_sampling_p(epoch: int, p_start: float = 0.0,
                         p_end: float = 0.5,
                         anneal_epochs: int = 30) -> float:
    """Linear anneal p_start -> p_end over epochs [0, anneal_epochs]."""
    if anneal_epochs <= 0:
        return float(p_end)
    frac = min(max(epoch, 0), anneal_epochs) / anneal_epochs
    return float(p_start + frac * (p_end - p_start))


# ------------------------------------------------------------- transforms --
_GROUP_MASK = {g: torch.tensor(
    [GROUP_OF[n] == g for n in FEATURES]) for g in "ABCD"}


def phi_transform(x: torch.Tensor) -> torch.Tensor:
    """Raw (..., 48) -> transformed space (unstandardised)."""
    v = x.float()
    logit_b = torch.log(v.clamp(BETA_EPS, 1.0 - BETA_EPS)) - torch.log1p(
        -v.clamp(BETA_EPS, 1.0 - BETA_EPS))
    half = (v / 2.0).clamp(BETA_EPS, 1.0 - BETA_EPS)
    logit_d = torch.log(half) - torch.log1p(-half)
    out = torch.where(_GROUP_MASK["A"], torch.log1p(v.clamp(min=0.0)),
                      v.clamp(min=0.0))          # A log1p, C identity
    out = torch.where(_GROUP_MASK["B"], logit_b, out)
    out = torch.where(_GROUP_MASK["D"], logit_d, out)
    return out


def phi_inverse(z: torch.Tensor) -> torch.Tensor:
    """Transformed (unstandardised) -> raw, projected to support."""
    v = z.float()
    out = torch.where(
        _GROUP_MASK["A"],
        torch.expm1(v.clamp(max=30.0)).clamp(min=0.0),
        v.clamp(min=0.0))                        # A expm1, C identity
    out = torch.where(_GROUP_MASK["B"], torch.sigmoid(v), out)
    out = torch.where(_GROUP_MASK["D"], 2.0 * torch.sigmoid(v), out)
    return out


@dataclass
class FeatureStats:
    """Training-split-only transform/standardisation statistics."""
    phi_mean: np.ndarray          # (48,) transformed-space mean
    phi_std: np.ndarray           # (48,) transformed-space std
    raw_min: np.ndarray           # (48,) training range (clipping)
    raw_max: np.ndarray           # (48,)
    host_impute_mean: np.ndarray  # (24,) covered-train host mean

    @classmethod
    def fit(cls, states: np.ndarray, host_impute_mean: np.ndarray
            ) -> "FeatureStats":
        """Fit on training states only (n, 48) raw schema values."""
        x = torch.tensor(np.nan_to_num(states), dtype=torch.float32)
        phi = phi_transform(x).numpy()
        std = phi.std(0)
        std[std < 1e-6] = 1.0
        return cls(phi_mean=phi.mean(0).astype(np.float32),
                   phi_std=std.astype(np.float32),
                   raw_min=np.nanmin(states, 0).astype(np.float32),
                   raw_max=np.nanmax(states, 0).astype(np.float32),
                   host_impute_mean=np.asarray(
                       host_impute_mean, dtype=np.float32))

    @classmethod
    def identity(cls) -> "FeatureStats":
        """Synthetic-data stats for tests (no dataset access)."""
        return cls(phi_mean=np.zeros(48, np.float32),
                   phi_std=np.ones(48, np.float32),
                   raw_min=np.zeros(48, np.float32),
                   raw_max=np.full(48, 1e6, np.float32),
                   host_impute_mean=np.zeros(24, np.float32))

    def to_dict(self) -> dict:
        return {k: getattr(self, k).tolist() for k in
                ("phi_mean", "phi_std", "raw_min", "raw_max",
                 "host_impute_mean")}

    @classmethod
    def from_dict(cls, d: dict) -> "FeatureStats":
        return cls(**{k: np.asarray(d[k], dtype=np.float32) for k in
                      ("phi_mean", "phi_std", "raw_min", "raw_max",
                       "host_impute_mean")})


# --------------------------------------------------------------- sampling --
def _gamma_sample(shape: torch.Tensor,
                  generator: torch.Generator) -> torch.Tensor:
    """Gamma(shape, 1) samples driven by ``generator`` (deterministic).

    Marsaglia-Tsang with the shape<1 boost. Vectorised rejection;
    shapes here are Beta concentrations / Student-t dof halves.
    """
    shape = shape.clamp(min=1e-3)
    boost = shape < 1.0
    a = torch.where(boost, shape + 1.0, shape)
    d = a - 1.0 / 3.0
    c = 1.0 / torch.sqrt(9.0 * d)
    out = torch.zeros_like(a)
    pending = torch.ones_like(a, dtype=torch.bool)
    for _ in range(60):
        if not bool(pending.any()):
            break
        x = torch.randn(a.shape, generator=generator)
        v = (1.0 + c * x).clamp(min=1e-6) ** 3
        u = torch.rand(a.shape, generator=generator).clamp(min=1e-12)
        accept = (x > -1.0 / c) & (
            torch.log(u) < 0.5 * x * x + d * (1.0 - v + torch.log(v)))
        take = pending & accept
        out = torch.where(take, d * v, out)
        pending = pending & ~take
    out = torch.where(pending, d, out)  # unreachable in practice
    if bool(boost.any()):
        u = torch.rand(shape.shape, generator=generator).clamp(min=1e-12)
        out = torch.where(boost, out * u ** (1.0 / shape), out)
    return out.clamp(min=1e-12)


def _beta_sample(alpha: torch.Tensor, beta: torch.Tensor,
                 generator: torch.Generator) -> torch.Tensor:
    g1 = _gamma_sample(alpha, generator)
    g2 = _gamma_sample(beta, generator)
    return g1 / (g1 + g2)


# ------------------------------------------------------------------ model --
class ProbabilisticGRU(nn.Module):
    """One ensemble member's dynamics: encoder + distributional head.

    Input per state ``u = [phi_std(x); m; delta phi_std(x)]`` (97)
    -> linear 128 ReLU dropout -> 1-layer GRU hidden 192 -> MLP
    256/256 -> per-feature distribution parameters. The mask is an
    input only; it is never generated.
    """

    def __init__(self, stats: FeatureStats, proj_dim: int = 128,
                 hidden: int = 192, head_hidden: Sequence[int] = (256, 256),
                 dropout: float = 0.1):
        super().__init__()
        self.hidden = hidden
        self.register_buffer("phi_mean",
                             torch.tensor(stats.phi_mean, dtype=torch.float32))
        self.register_buffer("phi_std",
                             torch.tensor(stats.phi_std, dtype=torch.float32))
        self.register_buffer("raw_min",
                             torch.tensor(stats.raw_min, dtype=torch.float32))
        self.register_buffer("raw_max",
                             torch.tensor(stats.raw_max, dtype=torch.float32))
        self.register_buffer(
            "host_impute_mean",
            torch.tensor(stats.host_impute_mean, dtype=torch.float32))
        # Clipping range: training [min, max] expanded by 10% of range.
        span = (self.raw_max - self.raw_min).clamp(min=1e-6)
        self.register_buffer("clip_lo", self.raw_min - 0.1 * span)
        self.register_buffer("clip_hi", self.raw_max + 0.1 * span)
        self.proj = nn.Linear(97, proj_dim)
        self.proj_dropout = nn.Dropout(dropout)
        self.gru = nn.GRUCell(proj_dim, hidden)
        layers: list[nn.Module] = []
        d = hidden
        for h in head_hidden:
            layers += [nn.Linear(d, h), nn.ReLU(), nn.Dropout(dropout)]
            d = h
        self.head_mlp = nn.Sequential(*layers)
        # Parameter layout is group-major (A block, B block, C block,
        # D block; each row-major (n_group, width)) for vectorised
        # NLL/sampling. _slices[j] still locates feature j's params.
        self._group_slices: dict[str, slice] = {}
        self._slices: dict[int, slice] = {}
        pos = 0
        for g in "ABCD":
            idx = GROUP_IDX[g]
            w = PARAM_WIDTH[g]
            self._group_slices[g] = slice(pos, pos + len(idx) * w)
            for local, j in enumerate(idx):
                self._slices[j] = slice(pos + local * w,
                                        pos + (local + 1) * w)
            pos += len(idx) * w
        self.param_dim = pos
        self.head_out = nn.Linear(d, self.param_dim)
        # Learned per-feature Student-t dof (Groups A/C), clamped.
        self.nu_raw = nn.Parameter(torch.zeros(48))
        self._init_head()

    def _init_head(self) -> None:
        # Start near a diffuse, mostly-continuous distribution so
        # early NLL is finite and gradients are informative.
        nn.init.normal_(self.head_out.weight, std=0.01)
        with torch.no_grad():
            self.head_out.bias.zero_()
            for j, name in enumerate(FEATURES):
                s = self._slices[j]
                g = GROUP_OF[name]
                if g in ("A", "C"):
                    self.head_out.bias[s.start] = -2.0      # pi0 ~ 0.12
                    self.head_out.bias[s.start + 2] = 0.0   # log sigma 0
                elif g == "B":
                    self.head_out.bias[s.start] = -2.0      # pi0
                    self.head_out.bias[s.start + 1] = 2.0   # interior
                    self.head_out.bias[s.start + 2] = -3.0  # pi1
                else:
                    self.head_out.bias[s.start] = -2.0

    # -- encoding ------------------------------------------------------
    def standardise_phi(self, x_raw: torch.Tensor) -> torch.Tensor:
        return (phi_transform(x_raw) - self.phi_mean) / self.phi_std

    def step(self, x_raw: torch.Tensor, mask: torch.Tensor,
             h: Optional[torch.Tensor],
             prev_phi_std: Optional[torch.Tensor]):
        """Consume one state (B, 48) + mask (B,). Returns (h, phi_std)."""
        phi_std = self.standardise_phi(x_raw)
        delta = (torch.zeros_like(phi_std) if prev_phi_std is None
                 else phi_std - prev_phi_std)
        u = torch.cat([phi_std, mask.float().unsqueeze(-1), delta], -1)
        e = self.proj_dropout(F.relu(self.proj(u)))
        h = self.gru(e, h)
        return h, phi_std

    def encode_history(self, history: torch.Tensor, masks: torch.Tensor):
        """history (B, L, 48), masks (B, L) -> (h, last_phi_std)."""
        h = prev = None
        for t in range(history.shape[1]):
            h, prev = self.step(history[:, t], masks[:, t], h, prev)
        return h, prev

    def params_from_h(self, h: torch.Tensor) -> torch.Tensor:
        return self.head_out(self.head_mlp(h))

    def _nu(self, idx: list[int]) -> torch.Tensor:
        return NU_MIN + (NU_MAX - NU_MIN) * torch.sigmoid(self.nu_raw[idx])

    # -- distribution: NLL ---------------------------------------------
    def nll_per_feature(self, params: torch.Tensor,
                        x_raw: torch.Tensor) -> torch.Tensor:
        """params (B, param_dim), x_raw (B, 48) -> NLL (B, 48)."""
        nll = torch.empty_like(x_raw, dtype=torch.float32)
        phi = phi_transform(x_raw)
        for g, idx in GROUP_IDX.items():
            p = params[:, self._group_slices[g]].reshape(
                params.shape[0], len(idx), PARAM_WIDTH[g])
            x = x_raw[:, idx].float()
            if g in ("A", "C"):
                pi_logit, mu, log_sigma = p[..., 0], p[..., 1], \
                    p[..., 2].clamp(-3.0, 2.0)
                sigma = log_sigma.exp()
                nu = self._nu(idx).unsqueeze(0)
                z = (phi[:, idx] - self.phi_mean[idx]) / self.phi_std[idx]
                # Student-t logpdf in standardised space.
                t = (z - mu) / sigma
                logpdf_z = (torch.lgamma((nu + 1) / 2)
                            - torch.lgamma(nu / 2)
                            - 0.5 * torch.log(nu * math.pi)
                            - log_sigma
                            - ((nu + 1) / 2) * torch.log1p(t * t / nu))
                # Jacobian to raw space.
                jac = -torch.log(self.phi_std[idx]).unsqueeze(0)
                if g == "A":
                    jac = jac - torch.log1p(x.clamp(min=0.0))
                log_cont = F.logsigmoid(-pi_logit) + logpdf_z + jac
                log_zero = F.logsigmoid(pi_logit)
                nll[:, idx] = -torch.where(x <= 0, log_zero, log_cont)
            elif g == "B":
                log_pi = F.log_softmax(p[..., :3], -1)
                mu = torch.sigmoid(p[..., 3]).clamp(1e-4, 1 - 1e-4)
                kappa = F.softplus(p[..., 4]) + 2.0
                alpha = (mu * kappa).clamp(min=0.01)
                beta = ((1 - mu) * kappa).clamp(min=0.01)
                xc = x.clamp(1e-6, 1 - 1e-6)
                log_beta = ((alpha - 1) * torch.log(xc)
                            + (beta - 1) * torch.log1p(-xc)
                            - (torch.lgamma(alpha) + torch.lgamma(beta)
                               - torch.lgamma(alpha + beta)))
                logp = torch.where(
                    x <= 0, log_pi[..., 0],
                    torch.where(x >= 1, log_pi[..., 2],
                                log_pi[..., 1] + log_beta))
                nll[:, idx] = -logp
            else:  # D: scaled ZI Beta on [0, 2]
                pi_logit = p[..., 0]
                mu = torch.sigmoid(p[..., 1]).clamp(1e-4, 1 - 1e-4)
                kappa = F.softplus(p[..., 2]) + 2.0
                alpha = (mu * kappa).clamp(min=0.01)
                beta = ((1 - mu) * kappa).clamp(min=0.01)
                y = (x / 2.0).clamp(1e-6, 1 - 1e-6)
                log_beta = ((alpha - 1) * torch.log(y)
                            + (beta - 1) * torch.log1p(-y)
                            - (torch.lgamma(alpha) + torch.lgamma(beta)
                               - torch.lgamma(alpha + beta))
                            - math.log(2.0))  # scale Jacobian
                logp = torch.where(
                    x <= 0, F.logsigmoid(pi_logit),
                    F.logsigmoid(-pi_logit) + log_beta)
                nll[:, idx] = -logp
        return nll

    def group_nll(self, params: torch.Tensor,
                  x_raw: torch.Tensor) -> dict[str, torch.Tensor]:
        per = self.nll_per_feature(params, x_raw)
        return {g: per[:, idx].mean() for g, idx in GROUP_IDX.items()}

    def weighted_nll(self, params: torch.Tensor,
                     x_raw: torch.Tensor) -> torch.Tensor:
        groups = self.group_nll(params, x_raw)
        total_w = sum(GROUP_WEIGHTS.values())
        return sum(GROUP_WEIGHTS[g] * groups[g]
                   for g in groups) / total_w

    # -- distribution: sampling / deterministic state -------------------
    def sample(self, params: torch.Tensor,
               generator: torch.Generator) -> torch.Tensor:
        """Sample raw states (B, 48) from params (B, param_dim)."""
        batch = params.shape[0]
        out = torch.empty(batch, 48)
        # Groups A+C share the ZI Student-t form: sample jointly.
        ac_idx = GROUP_IDX["A"] + GROUP_IDX["C"]
        p_ac = torch.cat([
            params[:, self._group_slices["A"]].reshape(batch, 16, 3),
            params[:, self._group_slices["C"]].reshape(batch, 13, 3)], 1)
        pi = torch.sigmoid(p_ac[..., 0])
        mu, sigma = p_ac[..., 1], p_ac[..., 2].clamp(-3.0, 2.0).exp()
        nu = torch.cat([self._nu(GROUP_IDX["A"]),
                        self._nu(GROUP_IDX["C"])]).detach().unsqueeze(0)
        nu = nu.expand_as(mu)
        normal = torch.randn(mu.shape, generator=generator)
        chi2 = 2.0 * _gamma_sample(nu / 2.0, generator)
        z = mu + sigma * normal / torch.sqrt(chi2 / nu)
        phi = z * self.phi_std[ac_idx] + self.phi_mean[ac_idx]
        val = phi.clamp(min=0.0)
        val[:, :16] = torch.expm1(phi[:, :16].clamp(max=30.0)).clamp(min=0.0)
        is_zero = torch.rand(mu.shape, generator=generator) < pi
        out[:, ac_idx] = torch.where(is_zero, torch.zeros_like(val), val)
        # Groups B+D share Beta sampling (D scaled by 2, zero-inflated).
        p_b = params[:, self._group_slices["B"]].reshape(batch, 18, 5)
        p_d = params[:, self._group_slices["D"]].reshape(batch, 1, 3)
        mu_b = torch.sigmoid(p_b[..., 3]).clamp(1e-4, 1 - 1e-4)
        kappa_b = F.softplus(p_b[..., 4]) + 2.0
        mu_d = torch.sigmoid(p_d[..., 1]).clamp(1e-4, 1 - 1e-4)
        kappa_d = F.softplus(p_d[..., 2]) + 2.0
        mu_all = torch.cat([mu_b, mu_d], 1)
        kappa_all = torch.cat([kappa_b, kappa_d], 1)
        alpha = (mu_all * kappa_all).clamp(min=0.01)
        beta = ((1 - mu_all) * kappa_all).clamp(min=0.01)
        interior = _beta_sample(alpha, beta, generator)
        pi_b = F.softmax(p_b[..., :3], -1)
        u = torch.rand(mu_b.shape, generator=generator)
        out[:, GROUP_IDX["B"]] = torch.where(
            u < pi_b[..., 0], torch.zeros_like(mu_b),
            torch.where(u > 1.0 - pi_b[..., 2], torch.ones_like(mu_b),
                        interior[:, :18]))
        pi0_d = torch.sigmoid(p_d[..., 0])
        is_zero_d = torch.rand(mu_d.shape, generator=generator) < pi0_d
        out[:, GROUP_IDX["D"]] = torch.where(
            is_zero_d, torch.zeros_like(mu_d), 2.0 * interior[:, 18:])
        return out

    def deterministic_state(self, params: torch.Tensor) -> torch.Tensor:
        """Componentwise median/mean state (B, 48) for deterministic mode.

        A/C: 0 if zero-mass >= 0.5 else inverse-transformed location
        (the Student-t mean of expm1 does not exist; location is the
        conditional median). B/D: exact mixture mean.
        """
        out = torch.empty(params.shape[0], 48)
        for g, idx in GROUP_IDX.items():
            p = params[:, self._group_slices[g]].reshape(
                params.shape[0], len(idx), PARAM_WIDTH[g])
            if g in ("A", "C"):
                pi = torch.sigmoid(p[..., 0])
                phi = p[..., 1] * self.phi_std[idx] + self.phi_mean[idx]
                val = (torch.expm1(phi.clamp(max=30.0)).clamp(min=0.0)
                       if g == "A" else phi.clamp(min=0.0))
                out[:, idx] = torch.where(pi >= 0.5,
                                          torch.zeros_like(val), val)
            elif g == "B":
                pi = F.softmax(p[..., :3], -1)
                mu = torch.sigmoid(p[..., 3])
                out[:, idx] = pi[..., 2] + pi[..., 1] * mu
            else:
                pi0 = torch.sigmoid(p[..., 0])
                mu = torch.sigmoid(p[..., 1])
                out[:, idx] = (1.0 - pi0) * 2.0 * mu
        return out

    def project(self, x_raw: torch.Tensor) -> tuple[torch.Tensor, float]:
        """Project generated states to support + expanded train range.

        Returns (projected, clipping_rate) where the rate is the
        fraction of entries changed by projection.
        """
        lo = torch.maximum(self.clip_lo, torch.zeros(48))
        hi = self.clip_hi.clone()
        for g, cap in (("B", 1.0), ("D", 2.0)):
            hi[GROUP_IDX[g]] = torch.minimum(
                hi[GROUP_IDX[g]], torch.full_like(hi[GROUP_IDX[g]], cap))
        projected = torch.minimum(torch.maximum(x_raw, lo), hi)
        rate = float((projected != x_raw).float().mean()) \
            if x_raw.numel() else 0.0
        return projected, rate

    def apply_mask_imputation(self, x_raw: torch.Tensor,
                              mask: torch.Tensor) -> torch.Tensor:
        """Mask-0 states: host block replaced by train-mean imputation."""
        out = x_raw.clone()
        missing = mask <= 0
        if bool(missing.any()):
            out[missing, 24:] = self.host_impute_mean
        return out


# ------------------------------------------------------------- risk head --
class RiskReadout(nn.Module):
    """Readout on generated states only (design Section 6).

    Inputs per horizon sample: [h_{t+k}, phi_std(x_hat), delta vs last
    observed, per-group spread (4), horizon embedding (8)] (300) ->
    MLP 128/64 -> sustained logit, onset logit, intensity logit.
    Trained with dynamics frozen and generated inputs detached.
    """

    def __init__(self, hidden: int = 192,
                 readout_hidden: Sequence[int] = (128, 64),
                 embedding_dim: int = 8, dropout: float = 0.1):
        super().__init__()
        self.horizon_embedding = nn.Embedding(len(HORIZON_STEPS),
                                              embedding_dim)
        in_dim = hidden + 48 + 48 + 4 + embedding_dim
        layers: list[nn.Module] = []
        d = in_dim
        for h in readout_hidden:
            layers += [nn.Linear(d, h), nn.ReLU(), nn.Dropout(dropout)]
            d = h
        self.mlp = nn.Sequential(*layers)
        self.out = nn.Linear(d, 3)  # sustained, onset, intensity

    def forward(self, features: torch.Tensor,
                horizon_idx: torch.Tensor) -> torch.Tensor:
        """features (B, 292) without embedding; returns (B, 3) logits."""
        emb = self.horizon_embedding(horizon_idx)
        return self.out(self.mlp(torch.cat([features, emb], -1)))


def readout_features(model: ProbabilisticGRU, h: torch.Tensor,
                     x_hat_raw: torch.Tensor,
                     last_observed_raw: torch.Tensor,
                     spread: torch.Tensor) -> torch.Tensor:
    """Assemble readout inputs (detached by caller for Stage B)."""
    phi_hat = model.standardise_phi(x_hat_raw)
    phi_last = model.standardise_phi(last_observed_raw)
    return torch.cat([h, phi_hat, phi_hat - phi_last, spread], -1)


def group_spread(model: ProbabilisticGRU, samples_raw: torch.Tensor
                 ) -> torch.Tensor:
    """Per-group predictive std in standardised phi space.

    samples_raw (..., M, 48) -> (..., 4) for groups A/B/C/D.
    """
    phi = model.standardise_phi(samples_raw)
    return torch.stack(
        [phi[..., GROUP_IDX[g]].std(dim=-2, unbiased=False).mean(-1) for g in "ABCD"],
        -1)


# ---------------------------------------------------------------- rollout --
@dataclass
class RolloutResult:
    """Free-running rollout output (single history or batched).

    ``states``: (members, trajectories, steps, 48) for one history,
    or (batch, members, trajectories, steps, 48) batched, raw space.
    Risk arrays are over HORIZON_STEPS.
    """
    states: np.ndarray
    steps: tuple = tuple(range(1, ROLLOUT_STEPS + 1))
    horizons: tuple = HORIZON_STEPS
    sustained_risk: Optional[np.ndarray] = None   # (..., members, traj, 4)
    onset_risk: Optional[np.ndarray] = None
    intensity: Optional[np.ndarray] = None
    risk_mean: Optional[np.ndarray] = None        # (..., 4)
    risk_q10: Optional[np.ndarray] = None
    risk_q90: Optional[np.ndarray] = None
    onset_risk_mean: Optional[np.ndarray] = None
    intensity_mean: Optional[np.ndarray] = None
    abstain: Optional[np.ndarray] = None          # (..., 4) bool
    abstain_reason: str = ""
    spread_by_step: Optional[np.ndarray] = None   # (..., steps, 4)
    clipping_rate: float = 0.0
    degraded: bool = False
    degraded_reason: str = ""
    mode: str = "stochastic"
    seed: int = 0
    model_version: str = ""
    schema_sha256: str = ""
    extra: dict = field(default_factory=dict)


def _validate_history(history: np.ndarray, masks: np.ndarray) -> None:
    if history.ndim != 3 or history.shape[1:] != (HISTORY_STEPS, 48):
        raise ValueError(
            f"history must be (batch, {HISTORY_STEPS}, 48), "
            f"got {history.shape}")
    if masks.shape != history.shape[:2]:
        raise ValueError(f"masks must be {history.shape[:2]}, "
                         f"got {masks.shape}")
    if not np.isfinite(history).all():
        raise ValueError("history contains NaN/inf")
    if not np.isin(masks, (0, 1)).all():
        raise ValueError("masks must be in {0, 1}")


class Member:
    """One trained (or synthetic) dynamics + readout pair."""

    def __init__(self, dynamics: ProbabilisticGRU,
                 readout: Optional[RiskReadout] = None,
                 seed: int = 0, abstention_width: float = 0.5):
        self.dynamics = dynamics
        self.readout = readout
        self.seed = seed
        self.abstention_width = abstention_width

    @torch.no_grad()
    def rollout_batch(self, history: np.ndarray, masks: np.ndarray,
                      horizon: int = ROLLOUT_STEPS,
                      mode: str = "stochastic", trajectories: int = 32,
                      seed: int = 0,
                      future_masks: Optional[np.ndarray] = None,
                      return_h: bool = False) -> dict:
        """Batched free-running rollout for this member.

        Predicted state feeds the next step; no true future state is
        accepted anywhere in this interface. ``future_masks`` is an
        explicit sensor-availability scenario (batch, horizon); by
        default the last observed mask is carried forward.
        Returns numpy arrays: states (B, M, horizon, 48), and when a
        readout is present sustained/onset/intensity (B, M, 4) over
        HORIZON_STEPS <= horizon, spread (B, horizon, 4) (across
        trajectories), clipping_rate, degraded flags per window.
        """
        history = np.asarray(history, dtype=np.float32)
        masks = np.asarray(masks, dtype=np.float32)
        _validate_history(history, masks)
        if mode not in ("stochastic", "deterministic"):
            raise ValueError(f"unknown mode {mode!r}")
        if not 1 <= horizon <= ROLLOUT_STEPS:
            raise ValueError(f"horizon must be in 1..{ROLLOUT_STEPS}")
        if mode == "deterministic":
            trajectories = 1
        batch = len(history)
        model = self.dynamics
        was_training = model.training
        model.eval()
        if self.readout is not None:
            self.readout.eval()
        try:
            hist = torch.tensor(history)
            msk = torch.tensor(masks)
            # Mixed masks consumed per-state; mask-0 host imputed.
            for t in range(HISTORY_STEPS):
                hist[:, t] = model.apply_mask_imputation(hist[:, t],
                                                         msk[:, t])
            if future_masks is None:
                fut_mask = msk[:, -1:].expand(batch, horizon).clone()
            else:
                fut_mask = torch.tensor(
                    np.asarray(future_masks, dtype=np.float32))
                if fut_mask.shape != (batch, horizon):
                    raise ValueError(
                        f"future_masks must be {(batch, horizon)}, "
                        f"got {tuple(fut_mask.shape)}")
                if not np.isin(fut_mask.numpy(), (0, 1)).all():
                    raise ValueError("future_masks must be in {0, 1}")
            # Replicate windows across trajectories.
            rep = trajectories
            hist_r = hist.repeat_interleave(rep, 0)
            msk_r = msk.repeat_interleave(rep, 0)
            fut_r = fut_mask.repeat_interleave(rep, 0)
            h, prev_phi = model.encode_history(hist_r, msk_r)
            last_observed = hist_r[:, -1].clone()
            generator = torch.Generator().manual_seed(
                int(seed) * 1_000_003 + int(self.seed))
            states = []
            h_by_step: dict[int, torch.Tensor] = {}
            clip_rates = []
            for k in range(1, horizon + 1):
                params = model.params_from_h(h)
                if mode == "stochastic":
                    x_next = model.sample(params, generator)
                else:
                    x_next = model.deterministic_state(params)
                x_next, rate = model.project(x_next)
                clip_rates.append(rate)
                x_next = model.apply_mask_imputation(x_next,
                                                     fut_r[:, k - 1])
                states.append(x_next)
                h, prev_phi = model.step(x_next, fut_r[:, k - 1], h,
                                         prev_phi)
                if k in HORIZON_STEPS:
                    h_by_step[k] = h.clone()
            states_t = torch.stack(states, 1)  # (B*M, horizon, 48)
            states_np = states_t.numpy().reshape(
                batch, rep, horizon, 48)
            spread = np.zeros((batch, horizon, 4), np.float32)
            for k in range(horizon):
                spread[:, k] = group_spread(
                    model, states_t[:, k].reshape(batch, rep, 48)
                ).numpy()
            out: dict = {
                "states": states_np,
                "spread_by_step": spread,
                "clipping_rate": float(np.mean(clip_rates)),
                "degraded": (masks[:, -1] <= 0)
                            | (fut_mask.numpy() <= 0).any(1),
            }
            if return_h:
                out["h_by_horizon"] = {
                    k: v.numpy().reshape(batch, rep, -1)
                    for k, v in h_by_step.items()}
                out["last_observed"] = last_observed.numpy().reshape(
                    batch, rep, 48)
            if self.readout is not None:
                risk = {name: np.zeros((batch, rep, len(HORIZON_STEPS)),
                                       np.float32)
                        for name in ("sustained", "onset", "intensity")}
                for hi, k in enumerate(HORIZON_STEPS):
                    if k > horizon:
                        risk["sustained"][..., hi] = np.nan
                        risk["onset"][..., hi] = np.nan
                        risk["intensity"][..., hi] = np.nan
                        continue
                    spread_k = torch.tensor(
                        spread[:, k - 1]).repeat_interleave(rep, 0)
                    feats = readout_features(
                        model, h_by_step[k], states_t[:, k - 1],
                        last_observed, spread_k)
                    logits = self.readout(
                        feats, torch.full((len(feats),), hi,
                                          dtype=torch.long))
                    probs = torch.sigmoid(logits).numpy().reshape(
                        batch, rep, 3)
                    risk["sustained"][..., hi] = probs[..., 0]
                    risk["onset"][..., hi] = probs[..., 1]
                    risk["intensity"][..., hi] = probs[..., 2]
                out.update(risk)
            return out
        finally:
            if was_training:
                model.train()


# ----------------------------------------------------------------- losses --
def stage_a_loss(model: ProbabilisticGRU, seq: torch.Tensor,
                 masks: torch.Tensor, p_ss: float,
                 generator: torch.Generator,
                 lambda_roll: float = 1.0) -> tuple[torch.Tensor, dict]:
    """L_1step + lambda_roll * L_roll for 20-state sequences.

    seq (B, 20, 48) raw, masks (B, 20). One-step term scores the 10
    future states teacher-forced (future input states replaced by
    detached samples with prob ``p_ss``: scheduled sampling).
    Rollout term samples free-running from the 10-state history and
    scores the true future states under each step's predictive
    distribution (sampled states stop-gradient). Future masks are
    the observed sensor-availability conditioning, never labels.
    """
    hist_len = HISTORY_STEPS
    total_steps = seq.shape[1]
    # --- teacher-forced / scheduled-sampling pass over states 0..18
    h = prev_phi = None
    one_step_h = []
    for t in range(total_steps - 1):
        x_in = seq[:, t]
        if t >= hist_len and p_ss > 0:
            with torch.no_grad():
                sampled = model.sample(model.params_from_h(h),
                                       generator)
                sampled, _ = model.project(sampled)
                sampled = model.apply_mask_imputation(sampled,
                                                      masks[:, t])
            replace = (torch.rand(len(seq), generator=generator)
                       < p_ss).unsqueeze(-1)
            x_in = torch.where(replace, sampled, x_in)
        x_in = model.apply_mask_imputation(x_in, masks[:, t])
        h, prev_phi = model.step(x_in, masks[:, t], h, prev_phi)
        if t >= hist_len - 1:
            one_step_h.append(h)
    # Head + NLL batched over the 10 scored steps (same objective).
    h_all = torch.stack(one_step_h, 1).reshape(-1, model.hidden)
    params_all = model.params_from_h(h_all)
    targets_all = seq[:, hist_len:].reshape(-1, 48)
    l_1step = model.weighted_nll(params_all, targets_all)
    # --- sampled free-running rollout from observed history
    hist = seq[:, :hist_len].clone()
    for t in range(hist_len):
        hist[:, t] = model.apply_mask_imputation(hist[:, t], masks[:, t])
    h, prev_phi = model.encode_history(hist, masks[:, :hist_len])
    roll_params = []
    for k in range(1, total_steps - hist_len + 1):
        params = model.params_from_h(h)
        roll_params.append(params)
        with torch.no_grad():
            x_next = model.sample(params.detach(), generator)
            x_next, _ = model.project(x_next)
            x_next = model.apply_mask_imputation(
                x_next, masks[:, hist_len - 1 + k])
        h, prev_phi = model.step(x_next, masks[:, hist_len - 1 + k], h,
                                 prev_phi)
    l_roll = model.weighted_nll(
        torch.stack(roll_params, 1).reshape(-1, model.param_dim),
        seq[:, hist_len:].reshape(-1, 48))
    loss = l_1step + lambda_roll * l_roll
    return loss, {"l_1step": float(l_1step.detach()),
                  "l_roll": float(l_roll.detach())}


@torch.no_grad()
def free_running_nll(model: ProbabilisticGRU, seq: np.ndarray,
                     masks: np.ndarray, trajectories: int = 4,
                     seed: int = 12345, batch_size: int = 512) -> dict:
    """Validation free-running NLL (checkpoint selection surface).

    Sampled trajectories from each 10-state history; true future
    states scored under each step's predictive distribution.
    Returns weighted + per-group + per-step NLL.
    """
    was_training = model.training
    model.eval()
    try:
        group_tot = {g: [] for g in "ABCD"}
        step_tot: dict[int, list] = {k: [] for k in range(1, 11)}
        weighted = []
        for i in range(0, len(seq), batch_size):
            chunk = torch.tensor(np.asarray(seq[i:i + batch_size],
                                            dtype=np.float32))
            mchunk = torch.tensor(np.asarray(masks[i:i + batch_size],
                                             dtype=np.float32))
            rep = trajectories
            hist = chunk[:, :HISTORY_STEPS].repeat_interleave(rep, 0)
            mhist = mchunk[:, :HISTORY_STEPS].repeat_interleave(rep, 0)
            fut = chunk[:, HISTORY_STEPS:].repeat_interleave(rep, 0)
            mfut = mchunk[:, HISTORY_STEPS:].repeat_interleave(rep, 0)
            for t in range(HISTORY_STEPS):
                hist[:, t] = model.apply_mask_imputation(hist[:, t],
                                                         mhist[:, t])
            h, prev_phi = model.encode_history(hist, mhist)
            generator = torch.Generator().manual_seed(seed + i)
            for k in range(1, 11):
                params = model.params_from_h(h)
                target = fut[:, k - 1]
                weighted.append(float(model.weighted_nll(params, target)))
                for g, v in model.group_nll(params, target).items():
                    group_tot[g].append(float(v))
                step_tot[k].append(weighted[-1])
                x_next = model.sample(params, generator)
                x_next, _ = model.project(x_next)
                x_next = model.apply_mask_imputation(x_next,
                                                     mfut[:, k - 1])
                h, prev_phi = model.step(x_next, mfut[:, k - 1], h,
                                         prev_phi)
        return {
            "weighted_nll": float(np.mean(weighted)),
            "per_group_nll": {g: float(np.mean(v))
                              for g, v in group_tot.items()},
            "per_step_nll": {str(k): float(np.mean(v))
                             for k, v in step_tot.items()},
        }
    finally:
        if was_training:
            model.train()


@torch.no_grad()
def one_step_nll(model: ProbabilisticGRU, seq: np.ndarray,
                 masks: np.ndarray, batch_size: int = 512) -> dict:
    """Teacher-forced one-step NLL over the 10 future states."""
    was_training = model.training
    model.eval()
    try:
        group_tot = {g: [] for g in "ABCD"}
        weighted = []
        for i in range(0, len(seq), batch_size):
            chunk = torch.tensor(np.asarray(seq[i:i + batch_size],
                                            dtype=np.float32))
            mchunk = torch.tensor(np.asarray(masks[i:i + batch_size],
                                             dtype=np.float32))
            h = prev_phi = None
            for t in range(chunk.shape[1] - 1):
                x_in = model.apply_mask_imputation(chunk[:, t],
                                                   mchunk[:, t])
                h, prev_phi = model.step(x_in, mchunk[:, t], h, prev_phi)
                if t >= HISTORY_STEPS - 1:
                    params = model.params_from_h(h)
                    target = chunk[:, t + 1]
                    weighted.append(
                        float(model.weighted_nll(params, target)))
                    for g, v in model.group_nll(params, target).items():
                        group_tot[g].append(float(v))
        return {"weighted_nll": float(np.mean(weighted)),
                "per_group_nll": {g: float(np.mean(v))
                                  for g, v in group_tot.items()}}
    finally:
        if was_training:
            model.train()


# --------------------------------------------------------------- ensemble --
class ProbabilisticGRUEnsemble:
    """5-member ensemble; mean risk over members and trajectories."""

    def __init__(self, members: list[Member], version: str = "",
                 abstention_width: float = 0.5):
        if not members:
            raise ValueError("ensemble needs at least one member")
        self.members = members
        self.version = version
        self.abstention_width = abstention_width

    def rollout(self, history, masks=None, horizon: int = ROLLOUT_STEPS,
                mode: str = "stochastic", trajectories: int = 32,
                seed: int = 0, future_masks=None) -> RolloutResult:
        """Roll out one history (10, 48) or a batch (B, 10, 48).

        ``rollout(history, horizon, mode)`` per the Stage 2 interface;
        masks default to all-observed. Deterministic given
        (history, masks, seed, checkpoint) on CPU.
        """
        history = np.asarray(history, dtype=np.float32)
        single = history.ndim == 2
        if single:
            history = history[None]
        if masks is None:
            masks = np.ones(history.shape[:2], np.float32)
        masks = np.asarray(masks, dtype=np.float32)
        if single and masks.ndim == 1:
            masks = masks[None]
        if future_masks is not None:
            future_masks = np.asarray(future_masks, dtype=np.float32)
            if single and future_masks.ndim == 1:
                future_masks = future_masks[None]
        per_member = [
            m.rollout_batch(history, masks, horizon=horizon, mode=mode,
                            trajectories=trajectories, seed=seed,
                            future_masks=future_masks)
            for m in self.members]
        # states: (B, members, traj, steps, 48)
        states = np.stack([r["states"] for r in per_member], 1)
        spread = np.mean([r["spread_by_step"] for r in per_member], 0)
        degraded = np.logical_or.reduce([r["degraded"]
                                         for r in per_member])
        result = RolloutResult(
            states=states[0] if single else states,
            spread_by_step=spread[0] if single else spread,
            clipping_rate=float(np.mean([r["clipping_rate"]
                                         for r in per_member])),
            degraded=bool(degraded[0]) if single else bool(degraded.any()),
            degraded_reason=("host stream missing (mask 0); host block "
                             "train-mean imputed, labelled degraded"
                             if degraded.any() else ""),
            mode=mode, seed=seed, model_version=self.version,
            schema_sha256=schema_sha256(),
            extra={"degraded_per_window": degraded.tolist()})
        if "sustained" in per_member[0]:
            def stack(name):
                return np.stack([r[name] for r in per_member], 1)
            sustained, onset, intensity = (stack("sustained"),
                                           stack("onset"),
                                           stack("intensity"))
            flat = sustained.reshape(len(history), -1, len(HORIZON_STEPS))
            # Horizons beyond `horizon` are NaN by construction.
            warnings.filterwarnings("ignore", category=RuntimeWarning,
                                    message="Mean of empty slice")
            warnings.filterwarnings("ignore", category=RuntimeWarning,
                                    message="All-NaN slice encountered")
            risk_mean = np.nanmean(flat, 1)
            q10 = np.nanquantile(flat, 0.1, axis=1)
            q90 = np.nanquantile(flat, 0.9, axis=1)
            width = q90 - q10
            abstain = width > self.abstention_width
            result.sustained_risk = sustained[0] if single else sustained
            result.onset_risk = onset[0] if single else onset
            result.intensity = intensity[0] if single else intensity
            result.risk_mean = risk_mean[0] if single else risk_mean
            result.risk_q10 = q10[0] if single else q10
            result.risk_q90 = q90[0] if single else q90
            result.onset_risk_mean = np.nanmean(
                onset.reshape(len(history), -1, len(HORIZON_STEPS)),
                1)[0] if single else np.nanmean(
                onset.reshape(len(history), -1, len(HORIZON_STEPS)), 1)
            result.intensity_mean = np.nanmean(
                intensity.reshape(len(history), -1, len(HORIZON_STEPS)),
                1)[0] if single else np.nanmean(
                intensity.reshape(len(history), -1, len(HORIZON_STEPS)), 1)
            result.abstain = abstain[0] if single else abstain
            result.abstain_reason = (
                f"risk q90-q10 width > {self.abstention_width} "
                "(validation-selected uncertainty threshold)"
                if abstain.any() else "")
        return result

    # -- checkpointing ---------------------------------------------------
    @classmethod
    def load(cls, checkpoint_dir) -> "ProbabilisticGRUEnsemble":
        """Load + hash-verify a checkpoint directory (manifest.json).

        Refuses on schema-hash mismatch or member hash mismatch.
        """
        root = Path(checkpoint_dir)
        manifest = json.loads((root / "manifest.json").read_text())
        if manifest.get("schema_sha256") != schema_sha256():
            raise ValueError(
                "schema hash mismatch: checkpoint "
                f"{manifest.get('schema_sha256')} != code "
                f"{schema_sha256()}; refusing to load")
        if manifest.get("schema_version") != SCHEMA_VERSION:
            raise ValueError("schema version mismatch; refusing to load")
        members = []
        for entry in manifest["members"]:
            path = root / entry["file"]
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            if digest != entry["sha256"]:
                raise ValueError(f"member hash mismatch: {entry['file']}")
            payload = torch.load(path, map_location="cpu",
                                 weights_only=True)
            if payload["schema_sha256"] != schema_sha256():
                raise ValueError("member schema hash mismatch")
            stats = FeatureStats.from_dict(payload["stats"])
            arch = payload["architecture"]
            dynamics = ProbabilisticGRU(
                stats, proj_dim=arch["input_projection"],
                hidden=arch["gru_hidden"],
                head_hidden=tuple(arch["head_hidden"]),
                dropout=arch["dropout"])
            dynamics.load_state_dict(payload["dynamics_state"])
            dynamics.eval()
            readout = None
            if payload.get("readout_state") is not None:
                readout = RiskReadout(
                    hidden=arch["gru_hidden"],
                    readout_hidden=tuple(arch["readout_hidden"]),
                    embedding_dim=arch["horizon_embedding"],
                    dropout=arch["dropout"])
                readout.load_state_dict(payload["readout_state"])
                readout.eval()
            members.append(Member(dynamics, readout,
                                  seed=int(entry["seed"])))
        return cls(members, version=manifest.get("version", ""),
                   abstention_width=float(
                       manifest.get("abstention_risk_width", 0.5)))


def save_member(path, member: Member, stats: FeatureStats,
                architecture: dict, seed: int,
                extra: Optional[dict] = None) -> str:
    """Save one member checkpoint; returns its SHA-256."""
    payload = {
        "schema_version": SCHEMA_VERSION,
        "schema_sha256": schema_sha256(),
        "seed": int(seed),
        "architecture": architecture,
        "stats": stats.to_dict(),
        "dynamics_state": member.dynamics.state_dict(),
        "readout_state": (member.readout.state_dict()
                          if member.readout is not None else None),
        "extra": extra or {},
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)
    return hashlib.sha256(path.read_bytes()).hexdigest()
