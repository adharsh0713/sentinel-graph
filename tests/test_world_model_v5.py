"""World model v5 tests (ADR-0048): frozen dynamics, readout shapes,
shrinkage selection."""
import numpy as np
import torch

from src.pipeline.world_model_v4 import COMPACT_DIM
from src.pipeline.world_model_v5 import (
    READOUT_DIM, WorldModelV5, shrink_alphas)


def test_readout_feature_dim():
    assert READOUT_DIM == 192 + 64 + 49 + 3 * COMPACT_DIM


def test_dynamics_frozen_and_forecast_shapes():
    model = WorldModelV5()
    assert all(not p.requires_grad for p in model.dynamics.parameters())
    assert all(p.requires_grad for p in model.readout.parameters())
    history = torch.randn(3, 10, 49)
    out = model.forecast(history)
    assert out["horizon_risk"].shape == (3, 4)
    assert out["risk_timeline"].shape == (3, 10)
    assert out["predicted_states"].shape == (3, 10, COMPACT_DIM)
    assert torch.all((out["horizon_risk"] >= 0)
                     & (out["horizon_risk"] <= 1))


def test_shrinkage_alpha_one_when_prediction_perfect():
    rng = np.random.default_rng(0)
    anchor = rng.normal(size=(50, COMPACT_DIM))
    actual = anchor[:, None, :] + rng.normal(
        scale=0.5, size=(50, 10, COMPACT_DIM))
    taus = {s: 0.3 for s in range(1, 11)}
    alphas = shrink_alphas(actual.copy(), actual, anchor, taus)
    assert all(a == 1.0 for a in alphas.values())


def test_shrinkage_shrinks_noisy_prediction():
    rng = np.random.default_rng(1)
    anchor = rng.normal(size=(200, COMPACT_DIM))
    actual = np.repeat(anchor[:, None, :], 10, axis=1)  # no change
    predicted = actual + rng.normal(scale=1.0, size=actual.shape)
    taus = {s: 10.0 for s in range(1, 11)}  # no transition steps
    alphas = shrink_alphas(predicted, actual, anchor, taus)
    assert all(a == 0.5 for a in alphas.values())
