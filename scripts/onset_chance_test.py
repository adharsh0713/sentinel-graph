"""Onset chance test (ADR-0054 section 2, predeclared).

Question: do reported onset counts beat null alarms with the same
alert budget? Predeclared reading: an onset count is evidence of
early warning only if p = P(null >= observed) < 0.05 against BOTH
nulls; otherwise it is consistent with chance.

Onset definition (existing code, scripts/programme_gru_host_own.py
sequences()/evaluate()): a test window is an onset window when the
last observed 30s state is benign and the next 30s state (the h1 /
30s-horizon target) is attack. It is "caught" iff the h1 alert
fires on exactly that window -- the single window forecasting the
first attack state. There is no multi-window catch window and an
alert one window earlier/later does not count. Test onsets: 5
(28 Feb x2, 1 Mar x2, 2 Mar x1).

Alert budget matching is per test day (given how much a model
alerted on that day, did it hit that day's onset windows more
often than chance?) and uses the raw h1 alert mask. Episode
merging (ADR-0052) changes only the reported count, not the mask
or onsets, so nulls match the raw episodes that determine the
chance of a catch; merged counts are reported alongside.

Nulls, 20,000 simulations each, seed 42:
(a) Random episodes: per day, the model's exact raw episode-length
    multiset is placed uniformly at random over all non-overlapping
    placements within the day (internal gaps >= 1 window, so the
    episode count is preserved; lengths permuted). Same episode
    count and same total alert windows per day, exactly.
(b) Periodic episodes: per day, the same episode count starts at
    equally spaced positions (spacing = day windows / count) with
    a uniform random phase; every episode has the day's mean alert
    length (total alert windows matched exactly, lengths differ by
    at most 1 window to absorb rounding), wrapping circularly at
    the day boundary. Same episode count and total alert windows
    per day; lengths equalised, as a periodic alarm implies.

Scores: cached ensemble scores (data/ensemble_blend_cache.npz,
world-model per-seed caches) exactly as scripts/operating_point_fix.py;
champion scores by inference from the packaged checkpoints
(models/champion/, manifest threshold/mean/std, subset host features
as trained). Every row is asserted against its reported episode and
onset counts before simulation. No test tuning, no promotion.
"""
from __future__ import annotations

import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import scripts.programme_gru_host_own as prog  # noqa: E402
from scripts.benchmark_challengers import choose_threshold  # noqa: E402
import scripts.full_coverage_retrain as fc  # noqa: E402
from scripts.logistic_regression_benchmark import fit_predict as lr_fit_predict  # noqa: E402
from scripts.operating_point_fix import merged_episodes  # noqa: E402

SIMS = 20_000
SEED = 42
CHUNK = 5_000


# ------------------------------------------------------------ episodes ----
def episode_lengths(alert: np.ndarray) -> list[int]:
    """Lengths of contiguous alert runs, in order."""
    lengths, i = [], 0
    while i < len(alert):
        if alert[i]:
            j = i
            while j + 1 < len(alert) and alert[j + 1]:
                j += 1
            lengths.append(j - i + 1)
            i = j + 1
        else:
            i += 1
    return lengths


def day_specs(alert_by_day: list[np.ndarray],
              onsets_by_day: list[np.ndarray]) -> list[dict]:
    return [{"n_windows": int(len(alert)),
             "lengths": episode_lengths(alert),
             "onsets": [int(x) for x in onsets]}
            for alert, onsets in zip(alert_by_day, onsets_by_day)]


# ---------------------------------------------------------------- nulls ----
def _random_day_catches(spec: dict, sims: int,
                        rng: np.random.Generator) -> np.ndarray:
    """Caught-onset count per simulation, one day, random null."""
    n, lengths, onsets = spec["n_windows"], spec["lengths"], spec["onsets"]
    if not onsets:
        return np.zeros(sims, dtype=int)
    k = len(lengths)
    if k == 0:
        return np.zeros(sims, dtype=int)
    lengths = np.asarray(lengths, dtype=int)
    free = n - int(lengths.sum())          # non-alert windows
    extra = free - (k - 1)                 # beyond 1-window internal gaps
    assert extra >= 0, "episodes cannot fit non-overlapping in day"
    caught = np.zeros(sims, dtype=int)
    for lo in range(0, sims, CHUNK):
        s = min(CHUNK, sims - lo)
        # Uniform composition of `extra` into k+1 gaps: choose the k
        # divider positions among extra+k star/bar slots.
        keys = rng.random((s, extra + k), dtype=np.float32)
        dividers = np.sort(np.argpartition(keys, k - 1, axis=1)[:, :k],
                           axis=1) if k > 1 else \
            np.argmin(keys, axis=1, keepdims=True)
        gaps = np.empty((s, k + 1), dtype=int)
        gaps[:, 0] = dividers[:, 0]
        if k > 1:
            gaps[:, 1:k] = np.diff(dividers, axis=1) - 1
        gaps[:, k] = extra + k - 1 - dividers[:, k - 1]
        assert (gaps.sum(axis=1) == extra).all()
        # Permute episode lengths per simulation.
        perm = np.argsort(rng.random((s, k), dtype=np.float32), axis=1)
        lens = lengths[perm]                                   # (s, k)
        starts = np.empty((s, k), dtype=int)
        starts[:, 0] = gaps[:, 0]
        if k > 1:
            steps = lens[:, :-1] + 1 + gaps[:, 1:k]
            starts[:, 1:] = gaps[:, [0]] + np.cumsum(steps, axis=1)
        ends = starts + lens                                   # exclusive
        assert (ends[:, -1] <= n).all()
        for x in onsets:
            caught[lo:lo + s] += ((starts <= x) & (x < ends)).any(axis=1)
    return caught


def _periodic_day_catches(spec: dict, sims: int,
                          rng: np.random.Generator) -> np.ndarray:
    """Caught-onset count per simulation, one day, periodic null."""
    n, lengths, onsets = spec["n_windows"], spec["lengths"], spec["onsets"]
    if not onsets:
        return np.zeros(sims, dtype=int)
    k = len(lengths)
    if k == 0:
        return np.zeros(sims, dtype=int)
    total = int(sum(lengths))
    base, rem = divmod(total, k)
    lens = np.full(k, base, dtype=int)
    lens[:rem] += 1                        # total matched exactly
    spacing = n / k
    caught = np.zeros(sims, dtype=int)
    for lo in range(0, sims, CHUNK):
        s = min(CHUNK, sims - lo)
        phase = rng.random(s) * spacing
        starts = np.floor(phase[:, None]
                          + spacing * np.arange(k)[None, :]).astype(int)
        for x in onsets:
            offset = (x - starts) % n      # circular wrap at day edge
            caught[lo:lo + s] += (offset < lens[None, :]).any(axis=1)
    return caught


def simulate(specs: list[dict], sims: int = SIMS,
             seed: int = SEED) -> dict:
    """Null distributions of total caught onsets across days."""
    out = {}
    for name, fn in (("random_episodes", _random_day_catches),
                     ("periodic_episodes", _periodic_day_catches)):
        rng = np.random.default_rng(seed)
        total = np.zeros(sims, dtype=int)
        for spec in specs:
            total += fn(spec, sims, rng)
        out[name] = total
    return out


def summarise_null(counts: np.ndarray, observed: int) -> dict:
    p = float((counts >= observed).mean())
    return {
        "expected_onsets_by_chance": float(counts.mean()),
        "sd_onsets_by_chance": float(counts.std()),
        "p_null_ge_observed": p,
        "p_mc_standard_error": float(np.sqrt(p * (1 - p) / len(counts))),
        "distribution": {str(v): float((counts == v).mean())
                         for v in range(int(counts.max()) + 1)},
    }


# ---------------------------------------------------------------- scores ----
def champion_test_scores(test: dict) -> np.ndarray:
    """Ensemble h1..h4 scores from packaged champion checkpoints."""
    import torch
    from src.pipeline.sentinelnet import SentinelNet
    manifest = json.loads((ROOT / "models/champion/manifest.json").read_text())
    mean = np.asarray(manifest["feature_mean"], dtype=np.float32)
    std = np.asarray(manifest["feature_std"], dtype=np.float32)
    x = np.nan_to_num((test["X"] - mean) / std).astype(np.float32)
    members = []
    for member in manifest["members"]:
        ckpt = torch.load(ROOT / "models/champion" / member["file"],
                          map_location="cpu", weights_only=True)
        model = SentinelNet(ckpt.get("input_dim", 49))
        model.load_state_dict(ckpt["state_dict"])
        model.eval()
        with torch.no_grad():
            members.append(torch.cat([
                torch.sigmoid(model(torch.tensor(x[i:i + 1024]))[0])
                for i in range(0, len(x), 1024)]).numpy())
    return np.mean(members, axis=0), manifest


def load_arms(train: dict, val: dict, test: dict) -> list[dict]:
    """Model/operating-point rows with reported counts to assert."""
    cache = np.load(ROOT / "data/ensemble_blend_cache.npz")
    scores = {m: (cache[f"{m}_pv"], cache[f"{m}_pt"]) for m in
              ("gru_host_full_coverage", "sentinelnet_full_coverage",
               "world_model_v5")}
    v2 = [pickle.loads((ROOT / f"data/world_model_v2_cache/v2_seed{s}.pkl")
                       .read_bytes()) for s in prog.SEEDS]
    scores["world_model_v2"] = (np.mean([r["pv"] for r in v2], 0),
                                np.mean([r["pt"] for r in v2], 0))
    members = ("gru_host_full_coverage", "sentinelnet_full_coverage",
               "world_model_v5")
    scores["blend_equal_v5"] = (
        np.mean([scores[m][0] for m in members], 0),
        np.mean([scores[m][1] for m in members], 0))
    champ_pt, manifest = champion_test_scores(test)
    _orig = prog.day_host_features
    prog.day_host_features = fc.full_host_features
    try:
        _tr, _va, _te = prog.load_data(10, 30, augmented=True)
    finally:
        prog.day_host_features = _orig
    lr_pv, lr_pt, _ = lr_fit_predict(_tr, _va, _te)
    scores["logistic_regression"] = (lr_pv, lr_pt)

    def old_thr(name):
        return float(choose_threshold(val["y"][:, 0], scores[name][0][:, 0])[0])

    # (label, test scores, h1 threshold, reported raw episodes,
    #  reported merged episodes or None, reported onsets caught)
    return [
        {"model": "champion sentinelnet-ens5-v1 (subset host)",
         "operating_point": "old protocol, manifest val-FPR<=5% threshold",
         "pt": champ_pt,
         "threshold": float(manifest["thresholds_by_horizon_seconds"]["30"]),
         "reported_episodes_raw": 16, "reported_episodes_merged": None,
         "reported_onsets_caught": 0},
        {"model": "GRU+host full-coverage",
         "operating_point": "old protocol, val FPR<=5% threshold",
         "pt": scores["gru_host_full_coverage"][1],
         "threshold": old_thr("gru_host_full_coverage"),
         "reported_episodes_raw": 39, "reported_episodes_merged": None,
         "reported_onsets_caught": 1},
        {"model": "GRU+host full-coverage",
         "operating_point": "fixed threshold 0.5 (ADR-0052)",
         "pt": scores["gru_host_full_coverage"][1], "threshold": 0.5,
         "reported_episodes_raw": 59, "reported_episodes_merged": 47,
         "reported_onsets_caught": 2},
        {"model": "SentinelNet full-coverage",
         "operating_point": "old protocol, val FPR<=5% threshold",
         "pt": scores["sentinelnet_full_coverage"][1],
         "threshold": old_thr("sentinelnet_full_coverage"),
         "reported_episodes_raw": 42, "reported_episodes_merged": None,
         "reported_onsets_caught": 1},
        {"model": "SentinelNet full-coverage",
         "operating_point": "fixed threshold 0.5 (ADR-0052)",
         "pt": scores["sentinelnet_full_coverage"][1], "threshold": 0.5,
         "reported_episodes_raw": 74, "reported_episodes_merged": 51,
         "reported_onsets_caught": 2},
        {"model": "blend equal weights (GRU+SentinelNet+v5)",
         "operating_point": "fixed threshold 0.5 (ADR-0052)",
         "pt": scores["blend_equal_v5"][1], "threshold": 0.5,
         "reported_episodes_raw": 67, "reported_episodes_merged": 39,
         "reported_onsets_caught": 1},
        {"model": "world model v2",
         "operating_point": "fixed threshold 0.5 (ADR-0052)",
         "pt": scores["world_model_v2"][1], "threshold": 0.5,
         "reported_episodes_raw": 92, "reported_episodes_merged": 61,
         "reported_onsets_caught": 1},
        {"model": "world model v5",
         "operating_point": "fixed threshold 0.5 (ADR-0052)",
         "pt": scores["world_model_v5"][1], "threshold": 0.5,
         "reported_episodes_raw": 150, "reported_episodes_merged": 40,
         "reported_onsets_caught": 1},
        {"model": "logistic regression (aggregate+host, flattened)",
         "operating_point": "old protocol, val FPR<=5% threshold",
         "pt": scores["logistic_regression"][1],
         "threshold": old_thr("logistic_regression"),
         "reported_episodes_raw": 177, "reported_episodes_merged": None,
         "reported_onsets_caught": 1},
        {"model": "logistic regression (aggregate+host, flattened)",
         "operating_point": "fixed threshold 0.5 (ADR-0052)",
         "pt": scores["logistic_regression"][1], "threshold": 0.5,
         "reported_episodes_raw": 211, "reported_episodes_merged": 74,
         "reported_onsets_caught": 4},
    ]


def main() -> None:
    t0 = time.time()
    train, val, test = prog.load_data(10, 30, augmented=True)
    onset_positions = {}
    for day in prog.DAYS["test"]:
        mask = test["days"] == day
        onset_positions[day] = np.where(test["onset"][mask] == 1)[0]
    total_onsets = int(sum(len(v) for v in onset_positions.values()))
    assert total_onsets == 5, total_onsets

    rows = []
    for arm in load_arms(train, val, test):
        alert_by_day, specs_in = [], []
        episodes_raw = episodes_merged = alert_windows = caught = 0
        per_day = {}
        for day in prog.DAYS["test"]:
            mask = test["days"] == day
            alert = arm["pt"][mask, 0] >= arm["threshold"]
            alert_by_day.append(alert)
            lengths = episode_lengths(alert)
            merged, _ = merged_episodes(alert, test["y"][mask, 0])
            episodes_raw += len(lengths)
            episodes_merged += merged
            alert_windows += int(alert.sum())
            caught += int(alert[onset_positions[day]].sum())
            per_day[day] = {
                "windows": int(mask.sum()),
                "episodes_raw": len(lengths),
                "episode_lengths": lengths,
                "alert_windows": int(alert.sum()),
                "alert_fraction": float(alert.mean()),
                "onset_window_indices": [int(x)
                                         for x in onset_positions[day]],
                "onsets_caught": int(alert[onset_positions[day]].sum()),
            }
        assert episodes_raw == arm["reported_episodes_raw"], (
            arm["model"], arm["operating_point"], episodes_raw)
        if arm["reported_episodes_merged"] is not None:
            assert episodes_merged == arm["reported_episodes_merged"], (
                arm["model"], episodes_merged)
        assert caught == arm["reported_onsets_caught"], (
            arm["model"], arm["operating_point"], caught)

        specs = day_specs(alert_by_day,
                          [onset_positions[d] for d in prog.DAYS["test"]])
        nulls = simulate(specs)
        summaries = {name: summarise_null(counts, caught)
                     for name, counts in nulls.items()}
        # Reference only: sum of per-day alert fractions over onset
        # windows. Simulated expectations can differ from it because
        # long episodes and day boundaries make marginal coverage
        # position-dependent under the random null.
        analytic = float(sum(len(onset_positions[d])
                             * per_day[d]["alert_fraction"]
                             for d in prog.DAYS["test"]))
        evidence = all(s["p_null_ge_observed"] < 0.05
                       for s in summaries.values())
        row = {
            "model": arm["model"],
            "operating_point": arm["operating_point"],
            "h1_threshold": arm["threshold"],
            "episodes_raw_h1": episodes_raw,
            "episodes_merged_h1_gap_le_3": episodes_merged,
            "alert_windows_h1": alert_windows,
            "alert_fraction_h1": alert_windows / len(test["y"]),
            "onsets_caught": caught,
            "onsets_total": total_onsets,
            "per_day": per_day,
            "expected_onsets_analytic_alert_fraction": analytic,
            "nulls": summaries,
            "evidence_of_early_warning_p_lt_0p05_both_nulls": evidence,
            "verdict": ("evidence of early warning under ADR-0054 rule"
                        if evidence else
                        "consistent with chance under ADR-0054 rule"),
        }
        rows.append(row)
        print(f"{arm['model']} | {arm['operating_point']} | "
              f"episodes raw {episodes_raw} merged {episodes_merged} | "
              f"alert windows {alert_windows} "
              f"({alert_windows / len(test['y']):.3f}) | "
              f"onsets {caught}/{total_onsets} | "
              f"expected random "
              f"{summaries['random_episodes']['expected_onsets_by_chance']:.3f} "
              f"p={summaries['random_episodes']['p_null_ge_observed']:.4f} | "
              f"expected periodic "
              f"{summaries['periodic_episodes']['expected_onsets_by_chance']:.3f} "
              f"p={summaries['periodic_episodes']['p_null_ge_observed']:.4f} | "
              f"{row['verdict']}", flush=True)

    report = {
        "protocol": (
            "ADR-0054 section 2 predeclared onset chance test. "
            f"{SIMS} simulations per null, seed {SEED}. Nulls matched "
            "per test day on the raw h1 alert budget: random = exact "
            "episode-length multiset placed uniformly over "
            "non-overlapping placements (same episode count and total "
            "alert windows per day); periodic = same episode count at "
            "equally spaced starts, uniform random phase, mean episode "
            "length (same total alert windows per day, lengths differ "
            "by <=1, circular wrap). Merged episode counts (gap<=3, "
            "ADR-0052) reported but do not change the alert mask. "
            "Evidence of early warning only if p<0.05 vs both nulls. "
            "Cached scores / champion checkpoints; every row asserted "
            "against reported episodes/onsets. No promotion."),
        "onset_definition": (
            "Onset window: last observed 30s state benign and next "
            "30s state (h1 target) attack "
            "(programme_gru_host_own.sequences). Caught iff the h1 "
            "alert fires on exactly that window; no multi-window "
            "catch window. 5 test onsets: 28 Feb x2, 1 Mar x2, "
            "2 Mar x1."),
        "simulations_per_null": SIMS,
        "seed": SEED,
        "results": rows,
        "runtime_seconds": round(time.time() - t0, 1),
    }
    out = ROOT / "reports/onset_chance_test.json"
    out.write_text(json.dumps(report, indent=2))
    print("wrote", out, flush=True)


if __name__ == "__main__":
    main()
