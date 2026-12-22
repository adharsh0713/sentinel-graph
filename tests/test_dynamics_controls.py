"""Dynamics controls tests (ADR-0054 section 1). Pure-numpy helpers."""
import numpy as np

from scripts.dynamics_controls import (
    CONTROL_NAMES, MODEL_NAMES, ridge_fit, ridge_predict, subset_maes,
    tod_bin, tod_means, verdict)


def test_ridge_recovers_linear_map_and_intercept_unpenalised():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(500, 3))
    y = 2.0 + x @ np.array([[1.0, 0.0], [0.0, -1.0], [0.5, 0.5]])
    w = ridge_fit(x, y, alpha=1e-8)
    assert np.allclose(ridge_predict(w, x), y, atol=1e-4)
    # Large alpha shrinks slopes toward 0 but intercept stays at mean.
    w_big = ridge_fit(x, y, alpha=1e9)
    assert np.allclose(w_big[1:], 0.0, atol=1e-3)
    assert np.allclose(w_big[0], y.mean(0), atol=1e-2)


def test_tod_bins_and_empty_bin_fallback():
    minutes = np.array([0, 29, 30, 90, 1439])
    assert tod_bin(minutes, 30).tolist() == [0, 0, 1, 3, 47]
    targets = np.array([[1.0, 2.0], [3.0, 4.0], [10.0, 10.0]])
    means, counts = tod_means(targets, np.array([0, 0, 1]), n_bins=4)
    assert counts.tolist() == [2, 1, 0, 0]
    assert np.allclose(means[0], [2.0, 3.0])
    assert np.allclose(means[2], [0.0, 0.0])  # train-mean fallback


def test_subset_maes_transition_quiet_partition():
    last = np.zeros((4, 2))
    actual = np.array([[1.0, 1.0], [0.1, 0.1], [2.0, 0.0], [0.0, 0.0]])
    preds = {"persistence": last.copy(), "perfect": actual.copy()}
    out = subset_maes(preds, actual, last, tau=0.5)
    # deltas: 1.0, 0.1, 1.0, 0.0 -> 2 transition, 2 quiet
    assert out["transition_n"] == 2 and out["quiet_n"] == 2
    assert out["predictors"]["perfect"]["transition_mae"] == 0.0
    assert out["predictors"]["persistence"]["transition_mae"] == 1.0
    assert out["predictors"]["persistence"]["quiet_mae"] == 0.05


def _per_step(model_mae, control_mae):
    per_step = {}
    for step in (1, 2, 4, 10):
        preds = {m: {"transition_mae": model_mae} for m in MODEL_NAMES}
        preds.update({c: {"transition_mae": control_mae}
                      for c in CONTROL_NAMES})
        per_step[f"step_{step}"] = {"predictors": preds}
    return per_step


def test_verdict_requires_beating_all_controls_steps_1_2_4():
    assert verdict(_per_step(0.4, 0.5))["combined_full_claim"] is True
    # Losing at step 10 alone does not break the ADR-0054 rule.
    per_step = _per_step(0.4, 0.5)
    per_step["step_10"]["predictors"]["persistence"]["transition_mae"] = 0.3
    assert verdict(per_step)["combined_full_claim"] is True
    # Losing to one control at step 2 downgrades.
    per_step = _per_step(0.4, 0.5)
    per_step["step_2"]["predictors"][
        "linear_autoregression_ridge"]["transition_mae"] = 0.39
    v = verdict(per_step)
    assert v["combined_full_claim"] is False
    assert v["world_model_v4"]["losses"][0]["control"] == \
        "linear_autoregression_ridge"
