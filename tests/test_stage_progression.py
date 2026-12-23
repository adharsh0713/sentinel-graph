"""ADR-0066 stage progression: weak labels, CORAL, bootstrap guards."""
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.stage_progression import (  # noqa: E402
    FAMILIES, TEST_DAYS, CoralHead, auc_score, cluster_bootstrap_diff,
    cum_to_stage_probs, equivalent_features, weak_stage_labels)


def test_weak_labels_bounds_and_benign():
    attack = np.zeros(130, dtype=np.int8)
    attack[10:130] = 1
    stage, ep = weak_stage_labels(attack)
    assert stage[9] == -1 and ep[9] == -1
    assert stage[10] == 0 and stage[11] == 0      # elapsed 0,1 Recon
    assert stage[12] == 1                          # elapsed 2 Initial
    assert stage[20] == 2                          # elapsed 10 Lateral
    assert stage[40] == 3                          # elapsed 30 C2
    assert stage[110] == 4                         # elapsed 100 Exfil
    assert len(set(ep[10:])) == 1


def test_episode_gap_merging():
    attack = np.zeros(30, dtype=np.int8)
    attack[0:3] = 1
    attack[6:9] = 1      # 3 benign gap -> same episode
    attack[20:23] = 1    # 11 benign gap -> new episode
    stage, ep = weak_stage_labels(attack)
    assert ep[0] == ep[6] == 0
    assert ep[20] == 1
    assert stage[3] == -1 and ep[3] == 0   # gap benign: no stage
    # elapsed counts from first onset across the merged gap
    assert stage[6] == 1                   # elapsed 6 -> Initial Access


def test_test_days_sealed_from_families():
    days = {d for ds in FAMILIES.values() for d in ds}
    assert days.isdisjoint(TEST_DAYS)
    assert set(FAMILIES) == {"brute_force", "dos", "ddos", "web"}


def test_coral_cumulative_monotone_and_probs_sum():
    torch.manual_seed(0)
    head = CoralHead(in_dim=8)
    x = torch.randn(50, 8)
    cum = torch.sigmoid(head.cum_logits(x)).detach().numpy()
    assert np.all(np.diff(cum, axis=1) <= 1e-6)
    probs = cum_to_stage_probs(cum)
    assert probs.shape == (50, 5)
    assert np.allclose(probs.sum(1), 1.0)
    assert (probs >= 0).all()


def test_equivalent_features_shape():
    hist = np.random.default_rng(0).normal(size=(7, 10, 49)).astype(np.float32)
    feat = equivalent_features(hist)
    assert feat.shape == (7, 10, 73)


def test_auc_and_cluster_bootstrap():
    assert auc_score(np.array([0.1, 0.9]), np.array([0, 1])) == 1.0
    assert auc_score(np.array([0.1, 0.9]), np.array([1, 1])) is None
    # model always right, base always wrong, 4 clusters
    boot = cluster_bootstrap_diff([1] * 40, [0] * 40,
                                  [f"c{i // 10}" for i in range(40)])
    assert boot["diff"] == 1.0 and boot["ci95"][0] > 0
    single = cluster_bootstrap_diff([1, 0], [0, 0], ["only", "only"])
    assert single["degenerate"] is True and single["ci95"] == [None, None]
