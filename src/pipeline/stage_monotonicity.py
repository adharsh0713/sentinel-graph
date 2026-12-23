"""Stage progression monotonicity diagnostic (ADR-0062).

Maps forecast risk at 30/60/120/300 s to a fixed ordinal stage proxy and
counts backward stage moves across horizons. This is a consistency
diagnostic of the predicted progression, not a MITRE assignment and not
stage accuracy: no stage ground truth exists in the dataset. API MITRE
output remains candidate + abstention.
"""
from __future__ import annotations

import numpy as np

STAGE_THRESHOLDS = (0.20, 0.40, 0.60, 0.80)
STAGE_NAMES = ("no stage evidence", "Reconnaissance", "Initial Access",
               "Lateral Movement / C2", "Impact / Exfiltration")


def stage_of(risk):
    """Ordinal stage proxy 0..4 for risk value(s)."""
    return np.digitize(np.asarray(risk, dtype=float), STAGE_THRESHOLDS)


def monotonicity_report(risks, labels=None):
    """risks: (n, 4) risk at 30/60/120/300 s. labels: optional (n,) 0/1."""
    risks = np.asarray(risks, dtype=float)
    if risks.ndim != 2 or risks.shape[1] != 4:
        raise ValueError(f"expected (n,4) risks, got {risks.shape}")
    stages = stage_of(risks)
    stage_drop = stages[:, :-1] - stages[:, 1:]
    risk_drop = risks[:, :-1] - risks[:, 1:]

    def summarise(mask):
        n = int(mask.sum())
        if n == 0:
            return {"windows": 0}
        sd, rd = stage_drop[mask], risk_drop[mask]
        return {
            "windows": n,
            "windows_with_stage_violation": int((sd > 0).any(axis=1).sum()),
            "window_violation_rate": float((sd > 0).any(axis=1).mean()),
            "violation_pairs": int((sd > 0).sum()),
            "total_pairs": int(sd.size),
            "pair_violation_rate": float((sd > 0).mean()),
            "mean_stage_drop_when_violating": (
                float(sd[sd > 0].mean()) if (sd > 0).any() else 0.0),
            "risk_decrease_pair_rate": float((rd > 0).mean()),
            "risk_decrease_gt_0.05_pair_rate": float((rd > 0.05).mean()),
            "mean_stage_by_horizon": [float(v) for v in
                                      stages[mask].mean(axis=0)],
        }

    out = {"all": summarise(np.ones(len(risks), bool))}
    if labels is not None:
        labels = np.asarray(labels)
        out["attack_next_30s"] = summarise(labels == 1)
        out["benign_next_30s"] = summarise(labels == 0)
    return out
