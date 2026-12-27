"""Frozen primary onset definition (Programme 3, ADR-0086).

Primary event onset: the first attack bin of an episode, where an episode
can only start after >=20 consecutive observed benign 30 s bins (10 min)
within the same capture day, and ends after 20 consecutive observed benign
bins. Gaps shorter than 20 benign bins merge into the same episode.
Missing/unobserved bins are neither benign nor attack: they break
eligibility and never count toward the inactive run.

This is an event definition for evaluation. Sustained presence
(a_{t+k}=1) is a different target and is never onset evidence.
Other historical definitions (next-bin, onset-vs-current, ProbGRU head)
are sensitivity analyses only.
"""
from __future__ import annotations

INACTIVE_BINS = 20  # 20 x 30 s = 10 min


def detect_onsets(presence, observed=None, inactive_bins: int = INACTIVE_BINS):
    """Return onset bin indices for one capture day.

    presence: sequence of 0/1 attack-presence per 30 s bin.
    observed: optional sequence of bool; False = missing/unobserved bin.
    An onset at bin t requires a_t=1 and the previous `inactive_bins`
    bins all observed and benign. After an onset, no new onset is
    eligible until `inactive_bins` consecutive observed benign bins
    have elapsed (episode separation / merge rule).
    """
    n = len(presence)
    obs = [True] * n if observed is None else [bool(v) for v in observed]
    onsets = []
    benign_run = 0
    in_episode = False
    for t in range(n):
        if not obs[t]:
            benign_run = 0
            continue
        if presence[t]:
            if not in_episode and benign_run >= inactive_bins:
                onsets.append(t)
            in_episode = True
            benign_run = 0
        else:
            benign_run += 1
            if benign_run >= inactive_bins:
                in_episode = False
    return onsets


def onset_in_horizon(onsets, anchor: int, horizon_bins: int) -> bool:
    """True if a frozen-definition onset starts in (anchor, anchor+horizon]."""
    return any(anchor < o <= anchor + horizon_bins for o in onsets)
