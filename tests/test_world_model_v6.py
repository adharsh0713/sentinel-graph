"""World model v6 tests (ADR-0056): detached latent injection.

Readout loss must give exactly zero gradient to E_dyn;
dynamics loss must give exactly zero gradient to E_read/head.
"""
import torch

from src.pipeline.world_model_v4 import COMPACT_DIM
from src.pipeline.world_model_v6 import WorldModelV6


def _batch():
    torch.manual_seed(0)
    x = torch.randn(4, 20, 49)
    y = (torch.rand(4, 20) > 0.7).float()
    r = torch.rand(4, 20) * y
    return x, y, r


def test_forecast_shapes():
    model = WorldModelV6().eval()
    out = model.forecast(torch.randn(3, 10, 49))
    assert out["horizon_risk"].shape == (3, 4)
    assert out["risk_timeline"].shape == (3, 10)
    assert out["predicted_states"].shape == (3, 10, COMPACT_DIM)
    assert torch.all((out["horizon_risk"] >= 0)
                     & (out["horizon_risk"] <= 1))


def test_readout_loss_zero_gradient_into_dynamics():
    model = WorldModelV6()
    x, y, r = _batch()
    loss, _ = model.readout_loss(x, y, r, torch.tensor(2.0))
    loss.backward()
    for name, p in model.dyn.named_parameters():
        assert p.grad is None or torch.all(p.grad == 0), name
    head_grads = [p.grad for p in model.head.parameters()]
    assert any(g is not None and torch.any(g != 0) for g in head_grads)


def test_dynamics_loss_zero_gradient_into_readout():
    model = WorldModelV6()
    x, _, _ = _batch()
    taus = torch.full((10,), 0.3)
    loss, parts = model.dynamics_loss(x, taus=taus)
    loss.backward()
    for name, p in model.named_parameters():
        if name.startswith("dyn."):
            continue
        assert p.grad is None or torch.all(p.grad == 0), name
    dyn_grads = [p.grad for p in model.dyn.parameters()]
    assert any(g is not None and torch.any(g != 0) for g in dyn_grads)
    assert "rollout_state_huber" in parts and "kl" in parts


def test_ablation_flags_change_logits():
    model = WorldModelV6().eval()
    hist = torch.randn(2, 10, 49)
    with torch.no_grad():
        base = model.head_logits(hist)["logits"]
        no_er = model.head_logits(hist, zero_eread=True)["logits"]
        no_dyn = model.head_logits(hist, zero_dyn=True)["logits"]
    assert not torch.allclose(base, no_er)
    assert not torch.allclose(base, no_dyn)
