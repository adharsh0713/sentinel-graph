"""W0 precursor existence test (ADR-0064 predeclared, ADR-0065 results).

Train/validation days only; test days sealed and never loaded.
Episode = independent unit; day-clustered bootstrap CIs govern.
Foreground, deterministic (fixed seeds), resumable by stage output.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.pipeline.host_packet_features import FEATURES as HOST_FEATURES  # noqa: E402
from src.pipeline.packet_features import FEATURES as PACKET_FEATURES  # noqa: E402

FLOW_FEATURES = [
    "total_packets_mean", "total_packets_sum", "total_packets_max",
    "total_bytes_mean", "total_bytes_sum", "total_bytes_max",
    "avg_packet_size_mean", "avg_packet_size_max",
    "fwd_ratio_mean", "fwd_ratio_max", "bwd_ratio_mean", "bwd_ratio_max",
    "byte_rate_mean", "byte_rate_max", "packet_rate_mean", "packet_rate_max",
    "syn_rate_mean", "syn_rate_max", "ack_rate_mean", "ack_rate_max",
    "rst_rate_mean", "rst_rate_max", "flow_duration_mean", "flow_duration_max",
]
FAMILIES = {
    "brute_force": ["Wednesday-14-02-2018"],
    "dos": ["Thursday-15-02-2018", "Friday-16-02-2018"],
    "ddos": ["Tuesday-20-02-2018", "Wednesday-21-02-2018"],
    "web": ["Thursday-22-02-2018", "Friday-23-02-2018"],
}
DAY_FAMILY = {d: f for f, ds in FAMILIES.items() for d in ds}
COVERED = ["Wednesday-14-02-2018", "Thursday-15-02-2018",
           "Friday-16-02-2018", "Thursday-22-02-2018",
           "Friday-23-02-2018"]  # host/packet full coverage; no DDoS days
TRAIN_DAYS = ["Wednesday-14-02-2018", "Thursday-15-02-2018",
              "Friday-16-02-2018", "Tuesday-20-02-2018",
              "Wednesday-21-02-2018"]
HORIZONS = [30, 60, 120, 300]
K_CONTROLS = 5
N_BOOT = 2000
SEED = 20261223


# ------------------------------------------------------------------ data --
def load_day(day: str) -> dict:
    assert day in DAY_FAMILY, f"sealed or unknown day: {day}"
    states = pd.read_parquet(
        ROOT / "data/states_unified" / f"{day}_TrafficForML_CICFlowMeter.parquet")
    out = {
        "day": day, "family": DAY_FAMILY[day], "states": states,
        "timestamps": pd.to_datetime(states["timestamp"]).to_numpy(),
        "attack": (states["is_attack_mean"].to_numpy() > 0).astype(int),
        "intensity": states["is_attack_mean"].to_numpy(dtype=float),
        "attack_flow_count": states["attack_flow_count"].to_numpy(dtype=float),
        "flow_count": states["flow_count"].to_numpy(dtype=float),
        "flow": states[FLOW_FEATURES].to_numpy(dtype=float),
    }
    if day in COVERED:
        host = np.load(ROOT / f"data/host_graph_full/{day}_host_features.npy")
        packet = np.load(
            ROOT / f"data/packet_features_full/{day}_packet_features.npy")
        assert host.shape == (len(states), 24), (day, host.shape)
        assert packet.shape == (len(states), 24), (day, packet.shape)
        out["host"] = host.astype(float)
        out["packet"] = packet.astype(float)
    return out


def load_all() -> dict[str, dict]:
    return {d: load_day(d) for d in DAY_FAMILY}


def find_episodes(attack: np.ndarray, min_gap: int = 20,
                  min_history: int = 20) -> list[int]:
    """Onset = first attack state after >=min_gap benign states."""
    onsets, benign_run = [], 0
    for i, a in enumerate(attack):
        if a:
            if benign_run >= min_gap and i >= min_history:
                onsets.append(i)
            benign_run = 0
        else:
            benign_run += 1
    return onsets


# -------------------------------------------------------------- controls --
def control_candidates(day: dict, w: int, p_starts: list[int]) -> list[int]:
    """Benign window starts: window + next 10 states benign, no overlap
    with any pre-onset window, >=10 states history (V6 parity)."""
    attack, n = day["attack"], len(day["attack"])
    csum = np.concatenate([[0], np.cumsum(attack)])
    out = []
    for s in range(10, n - w - 10 + 1):
        if csum[s + w + 10] - csum[s] > 0:
            continue
        if any(s < p + w and p < s + w for p in p_starts):
            continue
        out.append(s)
    return out


def match_controls(day: dict, onset: int, w: int, candidates: list[int],
                   rng: np.random.Generator) -> dict:
    """Primary: nearest activity within hour band. Secondary: random."""
    p_start = onset - w
    hours = pd.to_datetime(day["timestamps"]).hour.to_numpy()
    act = np.log1p(day["flow_count"])
    p_act = act[p_start:onset].mean()
    cand = np.array(candidates, dtype=int)
    cand_act = np.array([act[s:s + w].mean() for s in cand])
    for band in (1, 2, 24):
        sel = np.abs(hours[cand] - hours[p_start]) <= band
        if sel.sum() >= K_CONTROLS or band == 24:
            pool, pool_act = cand[sel], cand_act[sel]
            break
    order = np.argsort(np.abs(pool_act - p_act), kind="stable")
    primary = sorted(pool[order[:K_CONTROLS]].tolist())
    secondary = sorted(rng.choice(pool, size=min(K_CONTROLS, len(pool)),
                                   replace=False).tolist())
    return {"primary": primary, "secondary": secondary,
            "hour_band": int(band), "pool_size": int(len(pool)),
            "p_activity": float(p_act),
            "primary_activity": [float(act[s:s + w].mean()) for s in primary]}


def build_episodes(days: dict, onset_override: dict | None = None) -> list[dict]:
    """Episodes with matched controls per horizon. onset_override maps
    (day, episode_index) -> corrected onset state (label-audit rerun)."""
    rng = np.random.default_rng(SEED)
    episodes = []
    for day_name, day in days.items():
        onsets = find_episodes(day["attack"])
        for ei, onset in enumerate(onsets):
            use_onset = onset
            if onset_override and (day_name, ei) in onset_override:
                use_onset = int(onset_override[(day_name, ei)])
            ep = {"day": day_name, "family": day["family"],
                  "episode_index": ei, "onset": int(onset),
                  "use_onset": int(use_onset),
                  "onset_time": str(pd.Timestamp(day["timestamps"][onset])),
                  "controls": {}}
            for H in HORIZONS:
                w = H // 30
                p_starts = [o - w for o in onsets]
                if onset_override:
                    p_starts = [int(onset_override.get((day_name, j), o)) - w
                                for j, o in enumerate(onsets)]
                cand = control_candidates(day, w, p_starts)
                ep["controls"][str(H)] = match_controls(
                    day, use_onset, w, cand, rng)
            episodes.append(ep)
    return episodes


# ------------------------------------------------------------------- AUC --
def auc_score(y: np.ndarray, s: np.ndarray) -> float:
    y = np.asarray(y); s = np.asarray(s, dtype=float)
    ok = np.isfinite(s)
    y, s = y[ok], s[ok]
    n1, n0 = int(y.sum()), int((1 - y).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    ranks = rankdata(s)
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def auc_matrix(y: np.ndarray, X: np.ndarray) -> np.ndarray:
    """Per-column AUC, NaN-tolerant (vectorised ranks, exact ties)."""
    y = np.asarray(y)
    finite = np.isfinite(X)
    ranks = rankdata(np.where(finite, X, np.nan), axis=0,
                     nan_policy="omit")
    n1 = (finite & (y[:, None] == 1)).sum(0).astype(float)
    n0 = (finite & (y[:, None] == 0)).sum(0).astype(float)
    rank_sum1 = np.nansum(np.where(y[:, None] == 1, ranks, 0.0), axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        return (rank_sum1 - n1 * (n1 + 1) / 2) / (n1 * n0)


def day_bootstrap_ci(y, X, day_labels, family_labels,
                     n_boot=N_BOOT, seed=SEED):
    """Stratified-by-family day-clustered bootstrap percentile CI.
    X: (n, d) scores/features. Returns point, lo, hi arrays (d,)."""
    y = np.asarray(y); X = np.asarray(X, dtype=float)
    if X.ndim == 1:
        X = X[:, None]
    point = auc_matrix(y, X)
    days_by_family: dict[str, list[str]] = {}
    for d, f in zip(day_labels, family_labels):
        days_by_family.setdefault(f, [])
        if d not in days_by_family[f]:
            days_by_family[f].append(d)
    idx_by_day = {d: np.where(np.asarray(day_labels) == d)[0]
                  for ds in days_by_family.values() for d in ds}
    rng = np.random.default_rng(seed)
    boots = np.empty((n_boot, X.shape[1]))
    for b in range(n_boot):
        idx = []
        for ds in days_by_family.values():
            for d in rng.choice(ds, size=len(ds), replace=True):
                idx.append(idx_by_day[d])
        idx = np.concatenate(idx)
        boots[b] = auc_matrix(y[idx], X[idx])
    lo = np.nanpercentile(boots, 2.5, axis=0)
    hi = np.nanpercentile(boots, 97.5, axis=0)
    return point, lo, hi


def family_aucs(y, X, family_labels):
    out = {}
    for f in sorted(set(family_labels)):
        m = np.asarray(family_labels) == f
        if y[m].sum() and (1 - y[m]).sum():
            out[f] = auc_matrix(y[m], X[m])
    return out


# --------------------------------------------------------------- samples --
def window_summary(X: np.ndarray, start: int, w: int) -> np.ndarray:
    """Mean + slope (2nd half - 1st half); slope 0 when w == 1."""
    seg = X[start:start + w]
    mean = np.nanmean(seg, axis=0)
    if w >= 2:
        half = w // 2
        slope = np.nanmean(seg[half:], axis=0) - np.nanmean(seg[:half], axis=0)
    else:
        slope = np.zeros(X.shape[1])
    return np.concatenate([mean, slope])


def build_samples(days, episodes, stream: str, H: int,
                  control_kind: str = "primary"):
    """Returns X (mean+slope), y, day/family/episode labels."""
    w = H // 30
    rows, y, dl, fl, el = [], [], [], [], []
    for ep in episodes:
        day = days[ep["day"]]
        if stream not in day:
            continue
        X = day[stream]
        rows.append(window_summary(X, ep["use_onset"] - w, w))
        y.append(1); dl.append(ep["day"]); fl.append(ep["family"])
        el.append(f"{ep['day']}#{ep['episode_index']}")
        for s in ep["controls"][str(H)][control_kind]:
            rows.append(window_summary(X, s, w))
            y.append(0); dl.append(ep["day"]); fl.append(ep["family"])
            el.append(f"{ep['day']}#{ep['episode_index']}")
    return (np.array(rows), np.array(y), np.array(dl), np.array(fl),
            np.array(el))


STREAM_FEATURES = {"flow": FLOW_FEATURES, "host": list(HOST_FEATURES),
                   "packet": list(PACKET_FEATURES)}


def per_feature(days, episodes, control_kind="primary"):
    results = {}
    for stream in ("flow", "host", "packet"):
        names = STREAM_FEATURES[stream]
        for H in HORIZONS:
            X, y, dl, fl, _ = build_samples(days, episodes, stream, H,
                                            control_kind)
            means = X[:, :24]
            point, lo, hi = day_bootstrap_ci(y, means, dl, fl)
            fam = family_aucs(y, means, fl)
            rows = []
            for j, name in enumerate(names):
                fam_auc = {f: float(v[j]) for f, v in fam.items()}
                same_side = sum(
                    1 for v in fam_auc.values()
                    if (v - 0.5) * (point[j] - 0.5) > 0)
                rows.append({
                    "feature": name, "auc": float(point[j]),
                    "ci_lo": float(lo[j]), "ci_hi": float(hi[j]),
                    "ci_excludes_chance": bool(lo[j] > 0.5 or hi[j] < 0.5),
                    "family_auc": fam_auc,
                    "families_same_side": int(same_side)})
            results[f"{stream}/H{H}"] = {
                "n_episodes": int(y.sum()), "n_controls": int((1 - y).sum()),
                "days": sorted(set(dl.tolist())), "features": rows}
            best = max(rows, key=lambda r: abs(r["auc"] - 0.5))
            print(f"[per-feature {control_kind}] {stream} H{H}: "
                  f"n_ep={int(y.sum())} best {best['feature']} "
                  f"AUC={best['auc']:.3f} CI[{best['ci_lo']:.3f},"
                  f"{best['ci_hi']:.3f}]", flush=True)
    return results


# --------------------------------------------------------- ceiling probe --
def ceiling_probe(days, episodes):
    results = {}
    combos = {"flow": ["flow"], "host": ["host"], "packet": ["packet"],
              "all": ["flow", "host", "packet"]}
    for combo, streams in combos.items():
        for H in HORIZONS:
            parts = [build_samples(days, episodes, s, H) for s in streams]
            # align on covered days for 'all': host/packet sample order is
            # the episode subset; rebuild flow restricted to those episodes
            if combo == "all":
                cov_eps = [e for e in episodes if e["day"] in COVERED]
                parts = [build_samples(days, cov_eps, s, H) for s in streams]
            X = np.concatenate([p[0] for p in parts], axis=1)
            if H == 30:  # slope block is all-zero at w=1; drop it
                keep = [j for j in range(X.shape[1])
                        if j % 48 < 24] if combo != "all" else \
                       [j for j in range(X.shape[1]) if (j % 48) < 24]
                X = X[:, keep]
            _, y, dl, fl, el = parts[0]
            for model_name, make in (
                    ("gbm", lambda: make_pipeline(
                        SimpleImputer(strategy="median"),
                        HistGradientBoostingClassifier(
                            max_iter=200, learning_rate=0.05, max_depth=3,
                            random_state=SEED))),
                    ("logistic", lambda: make_pipeline(
                        SimpleImputer(strategy="median"), StandardScaler(),
                        LogisticRegression(C=1.0, max_iter=1000)))):
                # LOFO
                oof = np.full(len(y), np.nan)
                for f in sorted(set(fl.tolist())):
                    tr, te = fl != f, fl == f
                    if y[tr].sum() == 0 or y[te].sum() == 0:
                        continue
                    m = make(); m.fit(X[tr], y[tr])
                    oof[te] = m.predict_proba(X[te])[:, 1]
                ok = np.isfinite(oof)
                point, lo, hi = day_bootstrap_ci(
                    y[ok], oof[ok], dl[ok], fl[ok])
                fam = {f: float(auc_score(y[fl == f], oof[fl == f]))
                       for f in sorted(set(fl.tolist()))}
                # grouped-by-episode 5-fold (secondary)
                oof2 = np.full(len(y), np.nan)
                gkf = GroupKFold(n_splits=5)
                for tr, te in gkf.split(X, y, groups=el):
                    m = make(); m.fit(X[tr], y[tr])
                    oof2[te] = m.predict_proba(X[te])[:, 1]
                p2, lo2, hi2 = day_bootstrap_ci(y, oof2, dl, fl)
                results[f"{combo}/H{H}/{model_name}"] = {
                    "n_episodes": int(y.sum()),
                    "n_controls": int((1 - y).sum()),
                    "lofo_auc": float(point[0]), "lofo_ci": [float(lo[0]),
                                                             float(hi[0])],
                    "lofo_family_auc": fam,
                    "grouped5fold_auc": float(p2[0]),
                    "grouped5fold_ci": [float(lo2[0]), float(hi2[0])]}
                print(f"[ceiling] {combo} H{H} {model_name}: LOFO "
                      f"AUC={point[0]:.3f} CI[{lo[0]:.3f},{hi[0]:.3f}] "
                      f"fam={ {k: round(v,3) for k,v in fam.items()} } "
                      f"grp5={p2[0]:.3f}", flush=True)
    return results


# ------------------------------------------------------------------- V6 --
def v6_divergence(days, episodes):
    """Step-1 E_dyn rollout divergence, 5 seeds, covered days only.
    Normalisation replicates lofo_detached_v6 final stage: mean/std of
    length-20 train windows, 49-dim flow+host+mask, host mean-imputed
    on uncovered train (DDoS) days."""
    import torch
    from src.pipeline.world_model_v6 import WorldModelV6
    torch.set_num_threads(4)
    covered_train = [d for d in TRAIN_DAYS if d in COVERED]
    host_mean = np.concatenate([days[d]["host"] for d in covered_train]).mean(0)

    def x49(day):
        if "host" in day:
            host, mask = day["host"], np.ones((len(day["attack"]), 1))
        else:
            host = np.tile(host_mean, (len(day["attack"]), 1))
            mask = np.zeros((len(day["attack"]), 1))
        return np.concatenate([day["flow"], host, mask], axis=1)

    windows = []
    for d in TRAIN_DAYS:
        X = x49(days[d])
        win = np.lib.stride_tricks.sliding_window_view(X, (20, 49))[:, 0]
        windows.append(win)
    train_seq = np.concatenate(windows)
    mean = train_seq.reshape(-1, 49).mean(0)
    std = train_seq.reshape(-1, 49).std(0)
    std[std < 1e-6] = 1.0

    models = []
    for seed in (42, 1, 7, 123, 2024):
        m = WorldModelV6()
        m.load_state_dict(torch.load(
            ROOT / f"models/world_model_v6/seed_{seed}.pt",
            map_location="cpu", weights_only=True))
        m.eval(); models.append(m)

    div_by_day = {}
    for d in COVERED:
        X = np.nan_to_num((x49(days[d]) - mean) / std).astype(np.float32)
        n = len(X)
        hist = np.stack([X[t - 9:t + 1] for t in range(9, n)])
        scores = np.zeros(n - 9)
        with torch.no_grad():
            for i in range(0, len(hist), 256):
                batch = torch.tensor(hist[i:i + 256])
                acc = np.zeros(len(batch))
                for m in models:
                    feats = m.detached_features(batch, steps=1)
                    acc += feats["divergence"][:, 0, 0].numpy()
                scores[i:i + 256] = acc / len(models)
        full = np.full(n, np.nan); full[9:] = scores
        div_by_day[d] = full
        print(f"[v6] {d}: divergence scored {np.isfinite(full).sum()} states",
              flush=True)

    results = {}
    for H in HORIZONS:
        w = H // 30
        rows, y, dl, fl = [], [], [], []
        for ep in episodes:
            if ep["day"] not in COVERED:
                continue
            div = div_by_day[ep["day"]]
            rows.append(np.nanmean(div[ep["use_onset"] - w:ep["use_onset"]]))
            y.append(1); dl.append(ep["day"]); fl.append(ep["family"])
            for s in ep["controls"][str(H)]["primary"]:
                rows.append(np.nanmean(div[s:s + w]))
                y.append(0); dl.append(ep["day"]); fl.append(ep["family"])
        y, dl, fl = np.array(y), np.array(dl), np.array(fl)
        point, lo, hi = day_bootstrap_ci(y, np.array(rows), dl, fl)
        fam = {f: float(auc_score(y[fl == f], np.array(rows)[fl == f]))
               for f in sorted(set(fl.tolist()))}
        results[f"H{H}"] = {
            "n_episodes": int(y.sum()), "auc": float(point[0]),
            "ci": [float(lo[0]), float(hi[0])], "family_auc": fam,
            "in_sample_families": ["brute_force", "dos"],
            "out_of_sample_families": ["web"]}
        print(f"[v6] H{H}: AUC={point[0]:.3f} CI[{lo[0]:.3f},{hi[0]:.3f}] "
              f"fam={ {k: round(v,3) for k,v in fam.items()} }", flush=True)
    return results


# ------------------------------------------------------------ 5s sweep --
def sweep_5s(days, episodes):
    """Flow shape features at 5 s: slope + last-30s minus window mean."""
    res5 = {}
    for d in DAY_FAMILY:
        df = pd.read_parquet(ROOT / f"data/states_res5/{d}.parquet")
        res5[d] = (pd.to_datetime(df["timestamp"]).to_numpy(),
                   df[FLOW_FEATURES].to_numpy(dtype=float))
    results = {}
    for H in (60, 120, 300):
        w30 = H // 30
        rows, y, dl, fl = [], [], [], []

        def shape(day_name, start_state):
            ts, X = res5[day_name]
            t0 = days[day_name]["timestamps"][start_state]
            t1 = t0 + np.timedelta64(H, "s")
            sel = (ts >= t0) & (ts < t1)
            seg = X[sel]
            if len(seg) < 4:
                return np.full(48, np.nan)
            half = len(seg) // 2
            slope = np.nanmean(seg[half:], 0) - np.nanmean(seg[:half], 0)
            last = np.nanmean(seg[-6:], 0) - np.nanmean(seg, 0)
            return np.concatenate([slope, last])

        for ep in episodes:
            rows.append(shape(ep["day"], ep["use_onset"] - w30))
            y.append(1); dl.append(ep["day"]); fl.append(ep["family"])
            for s in ep["controls"][str(H)]["primary"]:
                rows.append(shape(ep["day"], s))
                y.append(0); dl.append(ep["day"]); fl.append(ep["family"])
        X, y, dl, fl = np.array(rows), np.array(y), np.array(dl), np.array(fl)
        point, lo, hi = day_bootstrap_ci(y, X, dl, fl)
        fam = family_aucs(y, X, fl)
        names = [f"slope:{n}" for n in FLOW_FEATURES] + \
                [f"last30minusmean:{n}" for n in FLOW_FEATURES]
        feat_rows = []
        for j, name in enumerate(names):
            fam_auc = {f: float(v[j]) for f, v in fam.items()}
            feat_rows.append({
                "feature": name, "auc": float(point[j]),
                "ci_lo": float(lo[j]), "ci_hi": float(hi[j]),
                "ci_excludes_chance": bool(lo[j] > 0.5 or hi[j] < 0.5),
                "family_auc": fam_auc,
                "families_same_side": int(sum(
                    1 for v in fam_auc.values()
                    if (v - 0.5) * (point[j] - 0.5) > 0))})
        results[f"flow5s/H{H}"] = {"n_episodes": int(y.sum()),
                                   "features": feat_rows}
        best = max(feat_rows, key=lambda r: abs(r["auc"] - 0.5))
        print(f"[5s] H{H}: best {best['feature']} AUC={best['auc']:.3f} "
              f"CI[{best['ci_lo']:.3f},{best['ci_hi']:.3f}]", flush=True)
    return results


# --------------------------------------------------------------- verdict --
def verdict(per_feat, ceiling, v6, sweep, sweep1s=None):
    """ADR-0064 decision rule. Returns (verdict, qualifying hits)."""
    hits = []
    for key, block in list(per_feat.items()) + list(sweep.items()):
        H = int(key.split("/H")[1])
        if H < 60:
            continue
        for r in block["features"]:
            if r["ci_excludes_chance"] and r["families_same_side"] >= 2:
                hits.append({"detector": f"per-feature {key}",
                             "feature": r["feature"], "auc": r["auc"],
                             "ci": [r["ci_lo"], r["ci_hi"]],
                             "family_auc": r["family_auc"]})
    for key, r in ceiling.items():
        H = int(key.split("/H")[1].split("/")[0])
        if H < 60:
            continue
        lo, hi = r["lofo_ci"]
        if lo > 0.5 or hi < 0.5:
            same = sum(1 for v in r["lofo_family_auc"].values()
                       if (v - 0.5) * (r["lofo_auc"] - 0.5) > 0)
            if same >= 2:
                hits.append({"detector": f"ceiling {key}",
                             "auc": r["lofo_auc"], "ci": r["lofo_ci"],
                             "family_auc": r["lofo_family_auc"]})
    for key, r in (v6 or {}).items():
        H = int(key[1:])
        if H < 60:
            continue
        lo, hi = r["ci"]
        if lo > 0.5 or hi < 0.5:
            same = [f for f, v in r["family_auc"].items()
                    if (v - 0.5) * (r["auc"] - 0.5) > 0]
            if len(same) >= 2 and "web" in same:
                hits.append({"detector": f"v6-divergence {key}",
                             "auc": r["auc"], "ci": r["ci"],
                             "family_auc": r["family_auc"]})
    for key, block in (sweep1s or {}).items():
        H = int(key.split("/H")[1])
        if H < 60:
            continue
        for r in block["features"]:
            if r["ci_excludes_chance"] and r["families_same_side"] >= 2:
                hits.append({"detector": f"1s {key}",
                             "feature": r["feature"], "auc": r["auc"],
                             "ci": [r["ci_lo"], r["ci_hi"]],
                             "family_auc": r["family_auc"]})
    return ("POSITIVE" if hits else "NEGATIVE"), hits


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corrected", action="store_true",
                    help="rerun vs corrected onsets from label audit")
    ap.add_argument("--skip-v6", action="store_true")
    args = ap.parse_args()
    days = load_all()
    override = None
    if args.corrected:
        audit = json.loads(
            (ROOT / "reports/precursor_label_audit.json").read_text())
        override = {(e["day"], e["episode_index"]): e["corrected_onset"]
                    for e in audit["episodes"]
                    if e.get("corrected_onset") is not None}
        print(f"corrected onsets: {len(override)}", flush=True)
    episodes = build_episodes(days, override)
    ep_summary = {}
    for ep in episodes:
        ep_summary.setdefault(ep["family"], []).append(ep["day"])
    print("episodes per family:",
          {f: len(v) for f, v in ep_summary.items()},
          "total", len(episodes), flush=True)

    per_feat = per_feature(days, episodes, "primary")
    per_feat_sec = per_feature(days, episodes, "secondary")
    ceiling = ceiling_probe(days, episodes)
    v6 = None if (args.skip_v6 or args.corrected) else v6_divergence(
        days, episodes)
    sweep = sweep_5s(days, episodes)
    sweep1s = None
    audit_path = ROOT / "reports/precursor_label_audit.json"
    if audit_path.exists() and not args.corrected:
        sweep1s = json.loads(audit_path.read_text()).get("sweep_1s")
    verd, hits = verdict(per_feat, ceiling, v6, sweep, sweep1s)
    print("VERDICT (1s included)" if sweep1s else "VERDICT (pre-1s)",
          verd, json.dumps(hits, indent=1), flush=True)

    out = {
        "adr": "0064/0065", "corrected_onset_rerun": bool(args.corrected),
        "days": sorted(DAY_FAMILY), "test_sealed": True,
        "episodes": episodes,
        "episodes_per_family": {f: len(v) for f, v in ep_summary.items()},
        "per_feature_primary": per_feat,
        "per_feature_secondary_unmatched": per_feat_sec,
        "ceiling_probe": ceiling, "v6_divergence": v6,
        "sweep_5s": sweep, "sweep_1s_included": sweep1s is not None,
        "verdict": verd, "qualifying_hits": hits,
    }
    name = "precursor_w0_corrected.json" if args.corrected \
        else "precursor_w0.json"
    (ROOT / "reports" / name).write_text(json.dumps(out, indent=1))
    print("wrote", name, flush=True)


if __name__ == "__main__":
    main()
