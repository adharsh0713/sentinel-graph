import numpy as np

from scripts.operating_point_fix import merged_episodes


def test_merged_episodes_gap():
    alert = np.array([1, 1, 0, 0, 1, 0, 0, 0, 0, 1], dtype=bool)
    y = np.zeros(10, dtype=int)
    # gap 2 merges first two runs; gap 4 does not merge third
    assert merged_episodes(alert, y, gap=3) == (2, 2)


def test_merged_episodes_false_window():
    alert = np.array([1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1], dtype=bool)
    y = np.zeros(13, dtype=int)
    y[12] = 1  # second run hits attack; first run has none within 10 steps
    ep, false_ep = merged_episodes(alert, y, gap=3)
    assert ep == 2 and false_ep == 1


def test_merged_episodes_empty():
    assert merged_episodes(np.zeros(5, dtype=bool),
                           np.zeros(5, dtype=int)) == (0, 0)
