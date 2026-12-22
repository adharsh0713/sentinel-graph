import numpy as np

from scripts.logistic_regression_benchmark import flatten_history
from scripts.onset_chance_test import (day_specs, episode_lengths,
                                       simulate, summarise_null)


def test_episode_lengths():
    alert = np.array([0, 1, 1, 0, 1, 0, 0, 1, 1, 1], dtype=bool)
    assert episode_lengths(alert) == [2, 1, 3]
    assert episode_lengths(np.zeros(5, dtype=bool)) == []


def test_random_null_budget_and_extremes():
    # Alert everywhere except gaps: every onset window covered.
    alert = np.array([1, 1, 0, 1, 1, 0, 1, 1], dtype=bool)
    specs = day_specs([alert], [np.array([0, 3, 7])])
    counts = simulate(specs, sims=200, seed=1)
    # 3 episodes, 6 alert windows in 8: an onset can be missed, but
    # never more than the 3 onsets caught.
    assert counts["random_episodes"].max() <= 3
    assert counts["periodic_episodes"].max() <= 3
    # No episodes -> nothing caught under either null.
    empty = day_specs([np.zeros(10, dtype=bool)], [np.array([5])])
    counts = simulate(empty, sims=50, seed=1)
    assert counts["random_episodes"].sum() == 0
    assert counts["periodic_episodes"].sum() == 0


def test_null_expected_tracks_alert_fraction():
    # Ten single-window episodes in 100 windows (alert fraction 0.1);
    # a central onset is covered about 10% of the time under both
    # nulls. (A single long episode would not: boundary effects make
    # central coverage far above the alert fraction.)
    alert = np.zeros(100, dtype=bool)
    alert[::10] = True
    specs = day_specs([alert], [np.array([50])])
    counts = simulate(specs, sims=4000, seed=2)
    for name in ("random_episodes", "periodic_episodes"):
        assert abs(counts[name].mean() - 0.1) < 0.03, name


def test_summarise_null_p_value():
    counts = np.array([0, 1, 1, 2])
    summary = summarise_null(counts, observed=2)
    assert summary["expected_onsets_by_chance"] == 1.0
    assert summary["p_null_ge_observed"] == 0.25
    assert summarise_null(counts, observed=0)["p_null_ge_observed"] == 1.0


def test_flatten_history_shape_and_order():
    x = np.arange(2 * 10 * 49, dtype=np.float32).reshape(2, 10, 49)
    flat = flatten_history(x)
    assert flat.shape == (2, 490)
    assert flat[0, 49] == x[0, 1, 0]  # state-major: state 1 follows state 0
    assert np.isnan(flatten_history(np.array([[[np.nan]]]))).sum() == 0
