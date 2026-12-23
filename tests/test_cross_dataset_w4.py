"""W4 cross-dataset (ADR-0070): thresholds, surface, decision tests."""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.cross_dataset_w4 import (  # noqa: E402
    apply_thresholds, crossfit_thresholds, decide_few_day,
    decide_zero_shot, intensity_surface, score_shift)


def _per_day(seed=0, n=400):
    rng = np.random.default_rng(seed)
    out = {}
    for d in ("a", "b"):
        y = (rng.random(n) > 0.7).astype(float)
        p = np.clip(0.15 + 0.6 * y + rng.normal(0, 0.15, n), 0, 1)
        out[d] = {"y": y, "p": p, "inten": y * rng.random(n)}
    return out


def test_crossfit_thresholds_are_oof_quantiles():
    oof = _per_day()
    thr = crossfit_thresholds(oof)
    p = np.concatenate([oof[d]["p"] for d in oof])
    for a in (0.01, 0.05, 0.10):
        assert thr[str(a)] == float(np.quantile(p, 1 - a))
    assert thr["0.01"] > thr["0.05"] > thr["0.1"]


def test_apply_thresholds_realised_and_oracle():
    target = _per_day(seed=1)
    out = apply_thresholds(target, {"0.05": 0.5})
    row = out["0.05"]
    p = np.concatenate([target[d]["p"] for d in target])
    assert row["realised_alarm_rate"] == float((p >= 0.5).mean())
    oracle = row["matched_alarm_oracle_non_deployable"]
    assert abs(oracle["realised_alarm_rate"] - 0.05) < 0.02
    assert row["f1_day_bootstrap"]["ci95"][0] <= row["f1"] + 1e-9


def test_intensity_surface_undefined_cell_is_null():
    per_day = _per_day()
    for d in per_day:  # max intensity < 0.5, like CSE val days
        per_day[d]["inten"] = per_day[d]["inten"] * 0.1
    surf = intensity_surface(per_day)
    assert surf["0.5"]["positives"] == 0
    assert surf["0.5"]["roc"] is None
    assert surf["0.0"]["roc"] is not None
    assert surf["0.0"]["prevalence"] > surf["0.25"]["prevalence"]


def test_score_shift_detects_collapse():
    oof = _per_day()
    target = {d: {"y": v["y"], "p": v["p"] * 0.1, "inten": v["inten"]}
              for d, v in _per_day(seed=2).items()}
    shift = score_shift(oof, target)
    assert shift["pooled"]["ks"] > 0.5
    assert shift["pooled"]["q90_shift"] < 0


def test_decision_table():
    assert decide_zero_shot([0.6, 0.8], [0.1, 0.4], 0.05) == \
        "zero-shot supported"
    assert decide_zero_shot([0.6, 0.8], [0.0, 0.0], 0.0) == \
        "ranking transfers, operating point does not"
    assert decide_zero_shot([0.4, 0.8], [0.1, 0.4], 0.05) == \
        "zero-shot not supported (bound)"
    # saturated alarm fails operating even with F1 CI > 0
    assert decide_zero_shot([0.6, 0.8], [0.9, 0.99], 1.0) == \
        "ranking transfers, operating point does not"


def test_few_day_skips_infeasible_and_needs_delta():
    rows = {1: {"roc_ci": [0.6, 0.8], "f1_ci": [0.1, 0.4],
                "delta_f1_ci": [-0.1, 0.3]},
            2: {"infeasible": True},
            5: {"roc_ci": [0.6, 0.8], "f1_ci": [0.1, 0.4],
                "delta_f1_ci": [0.05, 0.3]}}
    assert decide_few_day(rows) == 5
    assert decide_few_day({1: {"infeasible": True}}) is None
