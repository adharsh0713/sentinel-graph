"""Synthetic tests for residual transition model (ADR-0081). No eval data."""
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.pipeline.residual_transition import (  # noqa: E402
    ResidualTransition, assert_no_forbidden, mixture_nll)


def _anchor():
    torch.manual_seed(0)
    w = torch.randn(49, 48) * 0.1
    w[0] = 0.01
    return w


def _hist(b=4):
    torch.manual_seed(1)
    return torch.randn(b, 10, 48), torch.ones(b, 10)


def test_zero_init_equals_anchor():
    model = ResidualTransition(hurdle=True)
    hist, masks = _hist()
    out = model.step(hist, masks, _anchor())
    assert torch.allclose(out["mean"], out["anchor"], atol=1e-6)


def test_gate_bounds():
    model = ResidualTransition(hurdle=True)
    with torch.no_grad():
        model.residual_head.weight.normal_(std=0.5)
        model.gate_head.weight.normal_(std=2.0)
    hist, masks = _hist(64)
    out = model.step(hist, masks, _anchor())
    assert out["gate"].min() >= 0.0 and out["gate"].max() <= 1.0


def test_rollout_feedback_uses_generated_state():
    model = ResidualTransition(hurdle=False)
    with torch.no_grad():
        model.residual_head.bias.fill_(0.5)
    hist, masks = _hist()
    anchor = torch.zeros(49, 48)
    anchor[1:] = torch.eye(48)  # anchor = persistence
    r = model.rollout(hist, masks, anchor, steps=3)
    # step1 = last + 0.5*g(1); step2 feeds generated -> +0.5 again
    assert torch.allclose(r["mean"][:, 0], hist[:, -1] + 0.5, atol=1e-5)
    assert torch.allclose(r["mean"][:, 1], hist[:, -1] + 1.0, atol=1e-5)
    assert r["mean"].shape == (4, 3, 48)


def test_no_future_interface_and_mask_carry():
    model = ResidualTransition(hurdle=True)
    hist, masks = _hist()
    masks[:] = 0.0
    r = model.rollout(hist, masks, _anchor(), steps=10)
    assert torch.isfinite(r["mean"]).all()


def test_probabilistic_mixture_nll_finite_and_sampling():
    model = ResidualTransition(hurdle=True, probabilistic=True)
    hist, masks = _hist()
    out = model.step(hist, masks, _anchor())
    nll = mixture_nll(out, torch.randn(4, 48), model.sigma0)
    assert torch.isfinite(nll)
    assert out["pi0"].min() >= 0.0 and out["pi0"].max() <= 1.0
    assert out["sigma"].min() >= 0.05
    gen = torch.Generator().manual_seed(3)
    r1 = model.rollout(hist, masks, _anchor(), steps=4, sample=True,
                       generator=gen)
    gen = torch.Generator().manual_seed(3)
    r2 = model.rollout(hist, masks, _anchor(), steps=4, sample=True,
                       generator=gen)
    assert torch.allclose(r1["samples"], r2["samples"])  # seeded determinism


def test_forbidden_days_refused():
    with pytest.raises(RuntimeError):
        assert_no_forbidden(["Thursday-22-02-2018", "Friday-02-03-2018"])
    assert_no_forbidden(["Thursday-22-02-2018"])  # no raise
