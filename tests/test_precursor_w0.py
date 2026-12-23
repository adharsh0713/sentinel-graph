"""Unit tests for W0 precursor existence test (ADR-0064)."""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.precursor_w0 import (  # noqa: E402
    DAY_FAMILY, auc_score, control_candidates, day_bootstrap_ci,
    find_episodes, verdict, window_summary)

TEST_DAYS = {"Wednesday-28-02-2018", "Thursday-01-03-2018",
             "Friday-02-03-2018"}


def test_test_days_sealed():
    assert not (set(DAY_FAMILY) & TEST_DAYS)
    assert len(DAY_FAMILY) == 7


def test_auc_perfect_and_chance_and_ties():
    y = np.array([0, 0, 1, 1])
    assert auc_score(y, np.array([0.1, 0.2, 0.8, 0.9])) == 1.0
    assert auc_score(y, np.array([0.9, 0.8, 0.2, 0.1])) == 0.0
    assert auc_score(y, np.ones(4)) == 0.5


def test_episode_gap_rule():
    attack = np.zeros(200, dtype=int)
    attack[30:40] = 1      # onset after 30 benign
    attack[45:50] = 1      # only 5 benign gap -> not an onset
    attack[100:110] = 1    # 50 benign gap -> onset
    assert find_episodes(attack) == [30, 100]


def test_episode_min_history():
    attack = np.zeros(100, dtype=int)
    attack[10:20] = 1      # gap ok but history < 20
    assert find_episodes(attack) == []


def test_control_candidates_benign_and_nonoverlapping():
    n = 200
    attack = np.zeros(n, dtype=int)
    attack[100:120] = 1
    day = {"attack": attack}
    cand = control_candidates(day, w=4, p_starts=[96])
    for s in cand:
        assert attack[s:s + 14].sum() == 0
        assert not (s < 100 and 96 < s + 4)


def test_window_summary_mean_slope():
    X = np.arange(8, dtype=float).reshape(4, 2)
    out = window_summary(X, 0, 4)
    assert np.allclose(out[:2], [3.0, 4.0])
    assert np.allclose(out[2:], [4.0, 4.0])
    assert np.allclose(window_summary(X, 0, 1)[2:], [0.0, 0.0])


def test_day_bootstrap_ci_bounds():
    rng = np.random.default_rng(0)
    y = np.array([1, 0, 0, 0, 0, 0] * 8)
    X = rng.normal(size=(48, 1)) + y[:, None] * 2
    dl = np.array(["d1"] * 24 + ["d2"] * 24)
    fl = np.array(["f1"] * 24 + ["f2"] * 24)
    point, lo, hi = day_bootstrap_ci(y, X, dl, fl, n_boot=200)
    assert lo[0] <= point[0] <= hi[0]
    assert point[0] > 0.8


def test_verdict_requires_h60_and_replication():
    block = {"features": [{"feature": "x", "auc": 0.9, "ci_lo": 0.6,
                           "ci_hi": 0.99, "ci_excludes_chance": True,
                           "family_auc": {"a": 0.9, "b": 0.8},
                           "families_same_side": 2}]}
    v, hits = verdict({"flow/H30": block}, {}, None, {})
    assert v == "NEGATIVE" and not hits  # H=30 only
    v, hits = verdict({"flow/H60": block}, {}, None, {})
    assert v == "POSITIVE" and len(hits) == 1
    block1 = {"features": [dict(block["features"][0],
                                families_same_side=1)]}
    v, hits = verdict({"flow/H60": block1}, {}, None, {})
    assert v == "NEGATIVE"  # single family
