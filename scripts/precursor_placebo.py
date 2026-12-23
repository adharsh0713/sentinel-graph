"""Placebo validity diagnostic for W0 (not part of ADR-0064 decision
rule; checks the procedure's false-positive behaviour).

Pseudo-onsets are benign windows (same count per day as real
episodes, benign +-10 states, away from real onsets), run through
identical matched-control + per-feature AUC + day-bootstrap
machinery. If placebo produces qualifying hits at a similar rate,
the day-bootstrap CI at this day/episode count cannot support a
positive verdict on its own. Also reports episode-cluster bootstrap
CIs (resample episodes within family) for headline detectors as a
sensitivity check; the governing CI remains ADR-0064's.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.precursor_w0 import (  # noqa: E402
    HORIZONS, auc_matrix, build_samples, control_candidates,
    find_episodes, load_all, match_controls, per_feature, verdict)


def placebo_episodes(days, seed):
    rng = np.random.default_rng(seed)
    episodes = []
    for day_name, day in days.items():
        real = find_episodes(day["attack"])
        attack, n = day["attack"], len(day["attack"])
        csum = np.concatenate([[0], np.cumsum(attack)])
        cand = [o for o in range(20, n - 10)
                if csum[o + 10] - csum[o - 10] == 0
                and all(abs(o - r) >= 40 for r in real)]
        rng.shuffle(cand)
        chosen = []
        for o in cand:
            if all(abs(o - c) >= 40 for c in chosen):
                chosen.append(o)
            if len(chosen) == len(real):
                break
        for ei, onset in enumerate(sorted(chosen)):
            ep = {"day": day_name, "family": day["family"],
                  "episode_index": ei, "onset": int(onset),
                  "use_onset": int(onset), "controls": {}}
            for H in HORIZONS:
                w = H // 30
                cands = control_candidates(
                    day, w, [o - w for o in chosen])
                ep["controls"][str(H)] = match_controls(
                    day, onset, w, cands, rng)
            episodes.append(ep)
    return episodes


def episode_bootstrap_ci(y, X, episode_labels, family_labels,
                         n_boot=2000, seed=7):
    """Resample episodes (with their controls) within family."""
    y = np.asarray(y); X = np.asarray(X, dtype=float)
    if X.ndim == 1:
        X = X[:, None]
    point = auc_matrix(y, X)
    eps_by_family = {}
    for e, f in zip(episode_labels, family_labels):
        eps_by_family.setdefault(f, [])
        if e not in eps_by_family[f]:
            eps_by_family[f].append(e)
    idx_by_ep = {e: np.where(np.asarray(episode_labels) == e)[0]
                 for es in eps_by_family.values() for e in es}
    rng = np.random.default_rng(seed)
    boots = np.empty((n_boot, X.shape[1]))
    for b in range(n_boot):
        idx = []
        for es in eps_by_family.values():
            for e in rng.choice(es, size=len(es), replace=True):
                idx.append(idx_by_ep[e])
        idx = np.concatenate(idx)
        boots[b] = auc_matrix(y[idx], X[idx])
    return point, np.nanpercentile(boots, 2.5, axis=0), \
        np.nanpercentile(boots, 97.5, axis=0)


def main():
    days = load_all()
    w0 = json.loads((ROOT / "reports/precursor_w0.json").read_text())
    real_eps = w0["episodes"]
    placebo = []
    for seed in (101, 202, 303, 404, 505):
        eps = placebo_episodes(days, seed)
        pf = per_feature(days, eps, "primary")
        verd, hits = verdict(pf, {}, None, {})
        excl = sum(f["ci_excludes_chance"]
                   for b in pf.values() for f in b["features"])
        placebo.append({"seed": seed, "n_episodes": len(eps),
                        "ci_excludes_count_of_288": int(excl),
                        "qualifying_hits": len(hits), "verdict": verd})
        print(f"[placebo seed={seed}] CI-excludes {excl}/288 "
              f"qualifying {len(hits)} verdict {verd}", flush=True)

    # Episode-cluster sensitivity for headline stream/H best features
    # and ceiling LOFO is not recomputed; per-feature only.
    sensitivity = {}
    for stream in ("flow", "host", "packet"):
        for H in (60, 120, 300):
            X, y, dl, fl, el = build_samples(days, real_eps, stream, H)
            point, lo, hi = episode_bootstrap_ci(y, X[:, :24], el, fl)
            block = w0["per_feature_primary"][f"{stream}/H{H}"]["features"]
            rows = []
            for j, r in enumerate(block):
                rows.append({"feature": r["feature"],
                             "auc": float(point[j]),
                             "episode_ci": [float(lo[j]), float(hi[j])],
                             "day_ci": [r["ci_lo"], r["ci_hi"]]})
            excl_ep = sum(1 for r in rows
                          if r["episode_ci"][0] > 0.5
                          or r["episode_ci"][1] < 0.5)
            sensitivity[f"{stream}/H{H}"] = {
                "episode_ci_excludes_count_of_24": int(excl_ep),
                "features": rows}
            print(f"[episode-boot] {stream} H{H}: CI-excludes "
                  f"{excl_ep}/24", flush=True)
    out = {"placebo": placebo, "episode_bootstrap_sensitivity": sensitivity}
    (ROOT / "reports/precursor_placebo.json").write_text(
        json.dumps(out, indent=1))
    print("wrote reports/precursor_placebo.json", flush=True)


if __name__ == "__main__":
    main()
