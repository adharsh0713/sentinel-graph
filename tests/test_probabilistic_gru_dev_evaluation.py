"""Stage 4 dev-evaluation helpers: synthetic only, no evaluation data.

Pins the honest-labelling contract: exposed days forbidden, sealed
gate inconclusive/blocked, onset definition, day-clustered CI, and
rollout_chunk equivalence with Member.rollout_batch.
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from probabilistic_gru_dev_evaluation import (  # noqa: E402
    day_clustered_ci, gate_assessment, onset_events, risk_row,
    rollout_chunk)
from scripts.probabilistic_gru_train import FORBIDDEN_DAYS  # noqa: E402
from src.pipeline.probabilistic_gru import (  # noqa: E402
    FeatureStats, Member, ProbabilisticGRU, ProbabilisticGRUEnsemble,
    RiskReadout)


def test_exposed_days_forbidden_and_sealed_gate_blocked():
    assert FORBIDDEN_DAYS == {"Wednesday-28-02-2018",
                              "Thursday-01-03-2018",
                              "Friday-02-03-2018"}
    gates = gate_assessment(0.10, [0.01, 0.20], 0.05,
                            {"check": True})
    # Even with passing dev numbers the overall verdict stays blocked:
    # no sealed data exists and dev cannot substitute for it.
    assert gates["overall"] == "INCONCLUSIVE_blocked_no_sealed_data"
    assert gates["gates"]["3_sealed_once"]["status"].startswith(
        "INCONCLUSIVE_blocked")
    assert "no promotion" in gates["promotion"]


def test_gate_dev_failures_reported_plainly():
    gates = gate_assessment(-0.02, [-0.05, 0.01], -0.03,
                            {"check": False})
    assert gates["gates"][
        "1_dynamics_ge_5pct_vs_strongest_baseline"]["status"] == \
        "preliminary_fail_on_dev"
    assert gates["gates"]["2_risk_pr_auc_ge_lr_plus_0p02"]["status"] == \
        "preliminary_fail_on_dev"
    assert gates["gates"]["5_no_critical_regressions"]["status"] == \
        "preliminary_fail_on_dev"


def test_onset_events_definition():
    attack = np.array([0, 0, 1, 1, 0, 1, 0, 0, 1])
    assert onset_events(attack) == [2, 5, 8]
    # Attack in the first state has no in-day predecessor: not onset.
    assert onset_events(np.array([1, 1, 0])) == []


def test_risk_row_single_class_undefined_not_fabricated():
    row = risk_row(np.zeros(5), np.full(5, 0.1))
    assert row["pr_auc"] is None and row["roc_auc"] is None
    assert row["fpr_at_0p5"] == 0.0
    row = risk_row(np.array([0, 0, 1, 1]), np.array([0.1, 0.6, 0.7, 0.4]))
    assert row["precision_at_0p5"] == 0.5
    assert row["recall_at_0p5"] == 0.5
    assert row["fpr_at_0p5"] == 0.5


def test_day_clustered_ci_deterministic():
    a = day_clustered_ci({"d1": 0.1, "d2": 0.2, "d3": -0.1},
                         draws=500, seed=42)
    b = day_clustered_ci({"d1": 0.1, "d2": 0.2, "d3": -0.1},
                         draws=500, seed=42)
    assert a == b
    assert a["ci95"][0] <= a["point_day_mean"] <= a["ci95"][1]


def test_rollout_chunk_matches_member_rollout_batch():
    stats = FeatureStats.identity()
    member = Member(ProbabilisticGRU(stats, dropout=0.0),
                    RiskReadout(dropout=0.0), seed=42)
    member.dynamics.eval()
    member.readout.eval()
    ens = ProbabilisticGRUEnsemble([member], version="synthetic")
    rng = np.random.default_rng(0)
    hist = np.abs(rng.normal(5, 2, (4, 10, 48))).astype(np.float32)
    hist[:, :, 24:36] = np.abs(rng.normal(2, 1, (4, 10, 12)))
    hist[:, :, [8, 9, 10, 11, 16, 17, 18, 19, 20, 21]] = 0.3
    hist[:, :, 47] = 1.0
    masks = np.ones((4, 10), np.float32)
    future = hist[:, -1:].repeat(10, axis=1).copy()
    chunk = rollout_chunk(ens, hist, masks, future, trajectories=8,
                          seed=7)
    ref = member.rollout_batch(hist, masks, trajectories=8, seed=7)
    np.testing.assert_allclose(
        chunk["mean_states"], ref["states"].mean(1), rtol=1e-5,
        atol=1e-5)
    np.testing.assert_allclose(
        chunk["sustained_mean"], ref["sustained"].mean(1),
        rtol=1e-5, atol=1e-6)
    assert chunk["nll_per_feature"].shape == (4, 4, 48)
    assert np.isfinite(chunk["nll_per_feature"]).all()
    for lvl in (50, 80, 95):
        cov = chunk[f"cover{lvl}"]
        assert cov.shape == (4, 4, 48)
        assert ((cov >= 0) & (cov <= 1)).all()
