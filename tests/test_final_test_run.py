"""ADR-0074 final test run: pure functions + guard only.

No test-split data is loaded here; synthetic arrays only.
"""
import numpy as np
import pytest

import scripts.final_test_run as ftr


def test_metric_row_perfect_and_alarm_all():
    y = np.array([0, 0, 1, 1])
    p = np.array([0.1, 0.2, 0.8, 0.9])
    row = ftr.metric_row(y, p, 0.5)
    assert row["f1"] == 1.0 and row["fpr"] == 0.0
    assert row["alarm_rate"] == 0.5 and row["roc_auc"] == 1.0
    row_all = ftr.metric_row(y, p, 0.0)
    assert row_all["alarm_rate"] == 1.0 and row_all["fpr"] == 1.0


def test_operating_thresholds_are_validation_quantiles():
    rng = np.random.default_rng(0)
    val = rng.random((1000, 4))
    thr = ftr.operating_thresholds(val)
    assert set(thr) == {"30s", "60s", "120s", "300s"}
    for i, sec in enumerate((30, 60, 120, 300)):
        assert thr[f"{sec}s"]["alarm_5pct"] == pytest.approx(
            np.quantile(val[:, i], 0.95))
        assert (thr[f"{sec}s"]["alarm_1pct"]
                >= thr[f"{sec}s"]["alarm_5pct"]
                >= thr[f"{sec}s"]["alarm_10pct"])


def test_day_bootstrap_ci_deterministic_and_bounded():
    days = np.array(["a"] * 50 + ["b"] * 50 + ["c"] * 50)
    y = np.tile([0, 1], 75)
    p = np.tile([0.2, 0.8], 75)
    fn = lambda idx: ftr.f1_at(y[idx], p[idx], 0.5)  # noqa: E731
    first = ftr.day_bootstrap_ci(days, fn, draws=200)
    second = ftr.day_bootstrap_ci(days, fn, draws=200)
    assert first == second
    assert first["day_cluster_bootstrap_95ci"] == [1.0, 1.0]
    assert first["days"] == ["a", "b", "c"]


def test_run_once_guard_refuses_overwrite(tmp_path, monkeypatch):
    report = tmp_path / "final_test_run.json"
    report.write_text("{}")
    monkeypatch.setattr(ftr, "REPORT", report)
    with pytest.raises(SystemExit, match="run-once guard"):
        ftr.main()


def test_integrity_gate_matches_registry():
    integrity = ftr.verify_integrity()
    assert integrity["manifest"]["version"] == "sentinelnet-ens5-v1"
    assert len(integrity["manifest"]["members"]) == 5
    assert len(integrity["artifact_sha256"]) == 6


def test_batch_scoring_matches_serving_engine():
    """Batched final-run math equals ChampionEngine.predict."""
    from src.pipeline.champion import ChampionEngine

    integrity = ftr.verify_integrity()
    members, mean, std = ftr.load_members(integrity["manifest"])
    rng = np.random.default_rng(1)
    agg = rng.normal(size=(10, 24)).astype(np.float32)
    host = rng.normal(size=(10, 24)).astype(np.float32)
    x = np.concatenate([agg, host, np.ones((10, 1), np.float32)],
                       axis=1)[None]
    batched = ftr.score_windows(members, mean, std, x)[0]
    served = ChampionEngine().predict(agg, host)["forecast_horizons"]
    expected = np.array([served[f"{s}s_ahead"]
                         for s in (30, 60, 120, 300)])
    assert batched == pytest.approx(expected, abs=1e-6)
