"""Phase W2 world model tests (ADR-0039)."""
import torch

from src.pipeline.world_model import HORIZON_STEPS, WorldModel


def _model(seed=0):
    torch.manual_seed(seed)
    m = WorldModel(input_dim=49)
    m.eval()
    return m


def test_rollout_shapes():
    m = _model()
    hist = torch.randn(3, 10, 49)
    out = m.forecast(hist, steps=10)
    assert out["risk_timeline"].shape == (3, 10)
    assert out["predicted_states"].shape == (3, 10, 49)
    assert out["horizon_risk"].shape == (3, 4)
    assert HORIZON_STEPS == (1, 2, 4, 10)
    # horizon risks are rollout steps 1/2/4/10, not separate heads
    for j, step in enumerate(HORIZON_STEPS):
        assert torch.allclose(out["horizon_risk"][:, j],
                              out["risk_timeline"][:, step - 1])
    assert ((out["risk_timeline"] >= 0) & (out["risk_timeline"] <= 1)).all()


def test_determinism_given_seed():
    hist = torch.randn(2, 10, 49)
    a = _model(7).forecast(hist)["risk_timeline"]
    b = _model(7).forecast(hist)["risk_timeline"]
    assert torch.equal(a, b)
    # repeated forecast on same model is deterministic (means, no sampling)
    m = _model(7)
    assert torch.equal(m.forecast(hist)["risk_timeline"],
                       m.forecast(hist)["risk_timeline"])


def test_latent_transition_changes_state():
    m = _model()
    obs = m.observe(torch.randn(2, 10, 49))
    assert obs["h"].shape == (2, 128) and obs["z"].shape == (2, 32)
    assert obs["kl"].shape == (2, 10) and (obs["kl"] >= -1e-5).all()
    roll = m.rollout(obs["h"], obs["z"], steps=10)
    # imagined states evolve; rollout is not a copy of one readout
    assert not torch.allclose(roll["x_hat"][:, 0], roll["x_hat"][:, 9])
    assert torch.isfinite(roll["x_hat"]).all()


def test_no_label_leakage_inputs_only_states():
    # forecast signature takes states only; changing nothing but a
    # hypothetical label cannot change output because labels have
    # no input path. Guard the contract structurally.
    import inspect
    params = list(inspect.signature(WorldModel.forecast).parameters)
    assert params == ["self", "history", "steps"]
    m = _model()
    hist = torch.zeros(1, 10, 49)
    out = m.forecast(hist)
    assert torch.isfinite(out["risk_timeline"]).all()


def test_loss_finite_and_gradients_flow():
    torch.manual_seed(0)
    m = WorldModel(input_dim=49)
    x = torch.randn(4, 20, 49)
    y = (torch.rand(4, 20) > 0.7).float()
    r = y * torch.rand(4, 20)
    loss, parts = m.loss(x, y, r, torch.tensor(3.0), rollout_weight=1.0)
    assert torch.isfinite(loss)
    assert {"recon", "kl", "risk_bce", "rollout_bce"} <= set(parts)
    loss.backward()
    grads = [p.grad for p in m.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)
    # prior (dynamics) parameters receive gradient from rollout loss
    prior_grad = m.prior[-1].weight.grad
    assert prior_grad is not None and prior_grad.abs().sum() > 0


def test_risk_readout_sanity_monotonic_in_latent_direction():
    # Synthetic sanity: scaling the risk head's final bias up must
    # raise every rollout risk (readout is a real function of the
    # simulated latent, applied per step).
    m = _model()
    hist = torch.randn(2, 10, 49)
    before = m.forecast(hist)["risk_timeline"]
    with torch.no_grad():
        m.risk[-1].bias[0] += 2.0
    after = m.forecast(hist)["risk_timeline"]
    assert (after > before).all()
