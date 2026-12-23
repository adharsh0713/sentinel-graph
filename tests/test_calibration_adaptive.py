"""ADR-0072 W5 adaptive calibration unit tests."""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.calibration_adaptive import (  # noqa: E402
    adaptive_alarms, adaptive_alarms_day,
    conformal_order_threshold, day_cluster_bootstrap,
    metric_row, shift_row, verdict)


def test_warmup_abstains_and_rule_is_causal():
    rng = np.random.default_rng(42)
    scores = rng.random(400)
    alarms = adaptive_alarms_day(scores, 120, 0.05, warmup=60)
    assert not alarms[:60].any()
    # Changing future scores cannot change past alarms.
    mutated = scores.copy()
    mutated[300:] = 1.0
    alarms2 = adaptive_alarms_day(mutated, 120, 0.05, warmup=60)
    assert np.array_equal(alarms[:300], alarms2[:300])
    # Current score is not in its own calibration set: a lone
    # spike after a flat low window must alarm.
    flat = np.concatenate([np.full(200, 0.1), [0.9]])
    assert adaptive_alarms_day(flat, 120, 0.05, warmup=60)[-1]


def test_day_boundary_resets_state():
    day1 = np.full(200, 0.99)          # saturated first day
    day2 = np.concatenate([np.full(100, 0.1), [0.9],
                           np.full(99, 0.1)])
    scores = np.concatenate([day1, day2])
    days = np.array(["d1"] * 200 + ["d2"] * 200)
    alarms = adaptive_alarms(scores, days, 120, 0.05, warmup=60)
    # Warm-up restarts on day 2, and day-1 saturation does not
    # raise day-2 thresholds: the day-2 spike alarms.
    assert not alarms[200:260].any()
    assert alarms[300]


def test_conformal_threshold_order_statistic():
    calib = np.arange(1, 101, dtype=float)  # m=100
    # k = ceil(101 * 0.95) = 96 -> 96th smallest = 96.
    assert conformal_order_threshold(calib, 0.05) == 96.0
    # Finite-sample correction is at/above the plain quantile.
    assert conformal_order_threshold(calib, 0.05) >= np.quantile(
        calib, 0.95)


def test_shift_diagnostic_detects_shift():
    rng = np.random.default_rng(1)
    ref = rng.normal(0.5, 0.1, 2000)
    same = shift_row(ref, rng.normal(0.5, 0.1, 2000))
    shifted = shift_row(ref, rng.normal(0.2, 0.1, 2000))
    assert shifted["ks_statistic"] > same["ks_statistic"]
    assert shifted["median_shift_held_minus_reference"] < -0.2


def test_day_bootstrap_degenerate_single_day():
    out = day_cluster_bootstrap({"only": (10, 5, 5)}, n_boot=100)
    assert out["degenerate_single_day"]
    assert out["day_bootstrap_95ci"] == [out["f1_h1"]] * 2
    two = day_cluster_bootstrap(
        {"a": (10, 5, 5), "b": (0, 5, 10)}, n_boot=1000)
    assert not two["degenerate_single_day"]
    lo, hi = two["day_bootstrap_95ci"]
    assert lo <= two["f1_h1"] <= hi


def test_verdict_requires_single_n_all_folds():
    oracle = {"brute_force": 0.25, "dos": 0.56, "ddos": 0.13}
    # N=120 passes two folds, N=240 passes the third only:
    # no single N passes all -> FAIL.
    adaptive = {120: {"brute_force": 0.24, "dos": 0.55,
                      "ddos": 0.05},
                240: {"brute_force": 0.10, "dos": 0.40,
                      "ddos": 0.12}}
    out = verdict(adaptive, oracle)
    assert out["verdict"].startswith("FAIL")
    assert out["named_window_length"] is None
    adaptive[480] = {"brute_force": 0.23, "dos": 0.54,
                     "ddos": 0.11}
    out = verdict(adaptive, oracle)
    assert out["verdict"].startswith("PASS")
    assert out["named_window_length"] == 480


def test_metric_row_counts():
    y = np.array([1, 1, 0, 0])
    alarms = np.array([True, False, True, False])
    onset = np.array([1, 0, 0, 0])
    row = metric_row(y, alarms, onset)
    assert (row["tp"], row["fp"], row["fn"]) == (1, 1, 1)
    assert row["f1_h1"] == 0.5
    assert row["realised_alarm_rate"] == 0.5
    assert row["onset_recall"] == 1.0
