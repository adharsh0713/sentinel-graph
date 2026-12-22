"""ADR-0060 cross-fit threshold calibration unit tests."""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.threshold_crossfit import (  # noqa: E402
    alarm_threshold, conformal_threshold, ece_brier, inner_splits,
    ks_row, quantile_row)


def test_inner_splits_are_day_grouped():
    days = ["d1", "d2", "d3"]
    splits = inner_splits(days)
    assert [s[0] for s in splits] == days
    for inner, train in splits:
        assert inner not in train
        assert sorted(train + [inner]) == days


def test_oof_threshold_below_in_sample_and_ks_significant():
    rng = np.random.default_rng(42)
    # Saturated in-sample scores vs unsaturated OOF scores.
    in_sample = np.clip(rng.normal(0.995, 0.004, (2000, 4)), 0, 1)
    oof = np.clip(rng.normal(0.35, 0.25, (2000, 4)), 0, 1)
    for rate in (1, 5, 10):
        assert alarm_threshold(oof, rate) < alarm_threshold(
            in_sample, rate)
    ks = ks_row(oof, in_sample)
    assert ks["ks_statistic"] > 0.5
    assert ks["ks_pvalue"] < 0.05


def test_quantiles_and_conformal():
    scores = np.linspace(0, 1, 1001).reshape(-1, 1)
    q = quantile_row(scores)
    assert abs(q["q50"] - 0.5) < 0.01
    y = (scores.ravel() > 0.8).astype(int)
    thr = conformal_threshold(scores, y, alpha=0.05)
    neg = scores.ravel()[y == 0]
    assert (neg >= thr).mean() <= 0.06


def test_ece_brier_perfect():
    y = np.array([0, 1, 0, 1])
    out = ece_brier(y, y.astype(float))
    assert out["ece"] == 0.0 and out["brier"] == 0.0
