import numpy as np
import pytest

from src.pipeline.stage_monotonicity import monotonicity_report, stage_of


def test_stage_thresholds():
    assert list(stage_of([0.0, 0.19, 0.2, 0.45, 0.65, 0.85])) == [0, 0, 1, 2, 3, 4]


def test_monotone_progression_has_no_violations():
    r = monotonicity_report(np.array([[0.1, 0.3, 0.5, 0.9]]), np.array([1]))
    assert r["all"]["window_violation_rate"] == 0.0
    assert r["attack_next_30s"]["windows"] == 1


def test_backward_stage_move_counts():
    r = monotonicity_report(np.array([[0.9, 0.5, 0.5, 0.1],
                                      [0.1, 0.1, 0.1, 0.1]]),
                            np.array([1, 0]))
    assert r["all"]["windows_with_stage_violation"] == 1
    assert r["all"]["violation_pairs"] == 2
    assert r["benign_next_30s"]["window_violation_rate"] == 0.0


def test_shape_guard():
    with pytest.raises(ValueError):
        monotonicity_report(np.zeros((3, 3)))
