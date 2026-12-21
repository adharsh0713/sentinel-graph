"""World model v2 tests (ADR-0041)."""
import numpy as np
import torch

from src.pipeline.world_model_v2 import (
    HORIZON_STEPS, INPUT_DIM, WorldModelV2, dynamics_mae)


def _model(seed=0):
    torch.manual_seed(seed)
    m = WorldModelV2()
    m.eval()
    return m


def test_contract_and_rollout_shapes():
    assert INPUT_DIM == 73  # agg24 + host24 + packet24 + mask
    m = _model()
    out = m.forecast(torch.randn(3, 10, 73), steps=10)
    assert out["risk_timeline"].shape == (3, 10)
    assert out["predicted_states"].shape == (3, 10, 73)
    assert out["horizon_risk"].shape == (3, 4)
    for j, step in enumerate(HORIZON_STEPS):
        assert torch.allclose(out["horizon_risk"][:, j],
                              out["risk_timeline"][:, step - 1])
    assert ((out["risk_timeline"] >= 0) & (out["risk_timeline"] <= 1)).all()


def test_determinism_given_seed():
    hist = torch.randn(2, 10, 73)
    a = _model(7).forecast(hist)["risk_timeline"]
    b = _model(7).forecast(hist)["risk_timeline"]
    assert torch.equal(a, b)
    m = _model(7)
    assert torch.equal(m.forecast(hist)["predicted_states"],
                       m.forecast(hist)["predicted_states"])


def test_residual_decoder_anchored_on_persistence():
    # Zero the decoder output layer: predicted states must equal the
    # last observed state at every rollout step (pure persistence).
    m = _model()
    with torch.no_grad():
        m.decoder[-1].weight.zero_()
        m.decoder[-1].bias.zero_()
    hist = torch.randn(2, 10, 73)
    out = m.forecast(hist)
    for step in range(10):
        assert torch.allclose(out["predicted_states"][:, step],
                              hist[:, -1], atol=1e-6)


def test_no_label_leakage_inputs_only_states():
    import inspect
    params = list(inspect.signature(WorldModelV2.forecast).parameters)
    assert params == ["self", "history", "steps"]
    out = _model().forecast(torch.zeros(1, 10, 73))
    assert torch.isfinite(out["risk_timeline"]).all()


def test_loss_finite_and_gradients_flow_to_decoder_and_prior():
    torch.manual_seed(0)
    m = WorldModelV2()
    x = torch.randn(4, 20, 73)
    y = (torch.rand(4, 20) > 0.7).float()
    r = y * torch.rand(4, 20)
    loss, parts = m.loss(x, y, r, torch.tensor(3.0))
    assert torch.isfinite(loss)
    assert {"recon", "kl", "risk_bce", "rollout_state_huber",
            "rollout_bce"} <= set(parts)
    loss.backward()
    for name, param in (("decoder", m.decoder[-1].weight),
                        ("prior", m.prior[-1].weight),
                        ("posterior", m.posterior[-1].weight),
                        ("packet_encoder", m.block_encoders[2][0].weight)):
        assert param.grad is not None and param.grad.abs().sum() > 0, name


def test_kl_has_live_gradient_below_v1_floor():
    # V1 free-bits floor (3.2 nats) killed KL gradient; v2 floor is
    # 0.01/dim. Identical prior/posterior -> KL ~0, but perturbing
    # the prior mean must change the loss term.
    m = _model()
    x = torch.randn(2, 20, 73)
    y = torch.zeros(2, 20)
    r = torch.zeros(2, 20)
    torch.manual_seed(1)
    _, parts_a = m.loss(x, y, r, torch.tensor(1.0))
    with torch.no_grad():
        m.prior[-1].bias[:64] += 0.5
    torch.manual_seed(1)
    _, parts_b = m.loss(x, y, r, torch.tensor(1.0))
    assert parts_b["kl"] > parts_a["kl"]


def test_dynamics_mae_vs_persistence():
    rng = np.random.default_rng(0)
    last = rng.normal(size=(50, 73)).astype(np.float32)
    actual = np.repeat(last[:, None, :], 10, axis=1)  # perfect persistence
    dyn = dynamics_mae(actual.copy(), actual, last)
    assert dyn["dynamics_pass"] is False  # tie does not beat persistence
    assert dyn["step_1"]["persistence_mae"] == 0.0
    shifted = actual + 0.1
    dyn2 = dynamics_mae(shifted.copy(), shifted, last)  # perfect forecast
    assert dyn2["dynamics_pass"] is True
    assert dyn2["step_4"]["world_model_mae"] == 0.0
    assert dyn2["step_4"]["packet_mae"] == 0.0
    assert abs(dyn2["step_4"]["aggregate_persistence_mae"] - 0.1) < 1e-6
