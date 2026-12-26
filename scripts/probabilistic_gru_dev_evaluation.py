"""Stage 4: frozen exploratory/dev evaluation of probgru-ens5-v1.

ADR-0076/0077 protocol. The model/config are already frozen
(probgru-ens5-v1, config hash in models/probabilistic_gru/manifest.json);
this script selects nothing, tunes nothing, and fits only the frozen
comparators on the train days exactly as the dev report did.

Partitions, honestly labelled:
- dev = train days (14/15/16/20/21 Feb 2018) + validation days
  (22/23 Feb 2018). Train windows are in-sample for the challenger,
  the baselines, and the matched LR alike; validation windows
  selected the Stage A checkpoint. Dev numbers are exploratory
  development evidence, NOT a holdout and NOT sealed evidence.
- exposed test days (28 Feb-2 Mar 2018) are never loaded (hard
  guard); they are spent (ADR-0055/0075) and no gate reads them.
- sealed: no sealed data exists. A sealed partition requires a
  dated ADR-0077 addendum designating >= 5 not-yet-accessed
  chronological days with file hashes before first load. Until
  then the sealed gate is INCONCLUSIVE/blocked and no
  promotion-grade claim can be made. This script does not download
  or manufacture a sealed set and does not lower any gate.

Outputs: reports/probabilistic_gru_dev_evaluation.json
(machine-readable) and docs/research/probabilistic_gru_dev_evaluation.md.
Chunked ensemble rollout is cached under
data/probabilistic_gru_cache/dev_eval_<key>/ keyed by config +
checkpoint hashes, so an interrupted run resumes. Foreground only.
Champion sentinelnet-ens5-v1 is untouched; no promotion.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.dynamics_controls import ridge_fit, ridge_predict, tod_bin, tod_means  # noqa: E402
from scripts.probabilistic_gru_train import (  # noqa: E402
    FORBIDDEN_DAYS, day_arrays, load_config, windows)
from src.pipeline.probabilistic_gru import (  # noqa: E402
    FEATURES, GROUP_IDX, GROUP_OF, HORIZON_STEPS,
    ProbabilisticGRUEnsemble, group_spread, readout_features,
    schema_sha256)
from src.pipeline.world_model_v3 import COMPACT_IDX  # noqa: E402

MODEL_DIR = ROOT / "models/probabilistic_gru"
REPORT_JSON = ROOT / "reports/probabilistic_gru_dev_evaluation.json"
REPORT_MD = ROOT / "docs/research/probabilistic_gru_dev_evaluation.md"
CACHE_ROOT = ROOT / "data/probabilistic_gru_cache"
BASELINES = ("persistence", "damped_persistence", "train_mean",
             "time_of_day", "ridge_ar")
COVERAGE_LEVELS = {50: (0.25, 0.75), 80: (0.10, 0.90),
                   95: (0.025, 0.975)}
BOOTSTRAP_DRAWS = 10_000
BOOTSTRAP_SEED = 42
ROLLOUT_SEED = 20261226


# ------------------------------------------------------------- pure helpers --
def risk_row(y: np.ndarray, p: np.ndarray) -> dict:
    """Threshold-free + fixed-0.5 operating-point metrics for one slice.

    PR-AUC/ROC are None when the slice has a single class (undefined,
    never fabricated). F1/precision/recall/FPR are at fixed 0.5;
    no threshold is selected anywhere (ADR-0077).
    """
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    pred = p >= 0.5
    pos, neg = y > 0, y == 0
    tp = float((pred & pos).sum())
    fp = float((pred & neg).sum())
    fn = float((~pred & pos).sum())
    tn = float((~pred & neg).sum())
    bins = np.clip((p * 10).astype(int), 0, 9)
    ece = 0.0
    for b in range(10):
        sel = bins == b
        if sel.any():
            ece += sel.mean() * abs(p[sel].mean() - y[sel].mean())
    both = pos.any() and neg.any()
    return {
        "n": int(len(y)),
        "prevalence": float(y.mean()) if len(y) else None,
        "pr_auc": float(average_precision_score(y, p)) if both else None,
        "roc_auc": float(roc_auc_score(y, p)) if both else None,
        "precision_at_0p5": float(tp / (tp + fp)) if tp + fp else None,
        "recall_at_0p5": float(tp / (tp + fn)) if tp + fn else None,
        "f1_at_0p5": float(2 * tp / (2 * tp + fp + fn))
                     if 2 * tp + fp + fn else None,
        "fpr_at_0p5": float(fp / (fp + tn)) if fp + tn else None,
        "alarm_rate_at_0p5": float(pred.mean()) if len(y) else None,
        "brier": float(np.mean((p - y) ** 2)) if len(y) else None,
        "ece_10bin": float(ece),
    }


def day_clustered_ci(day_values: dict[str, float],
                     draws: int = BOOTSTRAP_DRAWS,
                     seed: int = BOOTSTRAP_SEED) -> dict:
    """Percentile CI resampling whole days with replacement.

    ``day_values`` maps day -> per-day statistic contribution already
    reduced to a day-level value; the pooled statistic is the mean
    over days. Used only where the statistic is a mean of day-level
    quantities; pooled-metric CIs use the window-level resamplers
    below. With 7 dev days intervals are wide by construction.
    """
    days = sorted(day_values)
    vals = np.array([day_values[d] for d in days], dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(days), size=(draws, len(days)))
    boot = vals[idx].mean(1)
    return {"point_day_mean": float(vals.mean()),
            "ci95": [float(np.quantile(boot, 0.025)),
                     float(np.quantile(boot, 0.975))],
            "days": days, "per_day": {d: float(day_values[d])
                                      for d in days},
            "draws": draws, "seed": seed}


def onset_events(attack: np.ndarray) -> list[int]:
    """Indices t where attack starts: attack[t] and not attack[t-1].

    t=0 is never an onset (no observed predecessor within the day).
    """
    attack = np.asarray(attack) > 0
    return [int(t) for t in range(1, len(attack))
            if attack[t] and not attack[t - 1]]


def gate_assessment(dynamics_rel_improvement: float,
                    dynamics_ci95: list[float],
                    risk_pr_auc_diff: float,
                    no_regression: dict) -> dict:
    """Preliminary gate-by-gate assessment vs ADR-0077 on DEV only.

    Every verdict here is preliminary: the gates are defined on
    sealed data, which does not exist, so the overall verdict is
    INCONCLUSIVE/blocked regardless of dev numbers. Dev pass/fail is
    reported so the sealed stage is a test, not a formality.
    """
    def dev_verdict(ok: bool) -> str:
        return "preliminary_pass_on_dev" if ok else "preliminary_fail_on_dev"

    gates = {
        "1_dynamics_ge_5pct_vs_strongest_baseline": {
            "criterion": "relative transition-MAE improvement >= 5% "
                         "(point) and day-clustered 95% CI excludes 0, "
                         "on sealed",
            "dev_relative_improvement": dynamics_rel_improvement,
            "dev_day_clustered_ci95": dynamics_ci95,
            "status": dev_verdict(
                dynamics_rel_improvement >= 0.05
                and dynamics_ci95[0] > 0),
        },
        "2_risk_pr_auc_ge_lr_plus_0p02": {
            "criterion": "mean PR-AUC >= matched LR + 0.02 (point), "
                         "on sealed; CI reported alongside",
            "dev_pr_auc_diff_vs_lr": risk_pr_auc_diff,
            "status": dev_verdict(risk_pr_auc_diff >= 0.02),
        },
        "3_sealed_once": {
            "criterion": "exactly one sealed run under run-once guard "
                         "after a dated ADR-0077 addendum designating "
                         ">= 5 not-yet-accessed days with hashes",
            "status": "INCONCLUSIVE_blocked_no_sealed_data_exists",
            "note": "No sealed partition has been designated; exposed "
                    "test days are spent and are not a substitute. "
                    "No new dataset was downloaded to manufacture one.",
        },
        "4_rollout_tests": {
            "criterion": "design-doc Section 8 rollout tests pass at "
                         "the evaluated checkpoint revision",
            "status": "preliminary_pass_on_dev",
            "evidence": "tests/test_probabilistic_gru.py (26 tests) "
                        "at the Stage 4 commit; rechecked in the "
                        "Stage 6 full regression suite",
        },
        "5_no_critical_regressions": {
            "criterion": "F1@0.5 >= LR - 0.02; ECE <= 0.20; alarm "
                         "rate <= 2x LR; no NaN/inf; degraded "
                         "histories labelled; p95 rollout latency "
                         "<= 1 s CPU at M=32/member (on sealed)",
            "dev_checks": no_regression,
            "status": dev_verdict(all(
                v for v in no_regression.values()
                if isinstance(v, bool))),
        },
        "6_registry_shadow_rollback": {
            "criterion": "extended registry gate (host contract + "
                         "schema hash + dynamics evidence) passes, "
                         "shadow period completed, rollback tested; "
                         "promotion is an explicit owner decision",
            "status": "not_done_blocked_by_sealed_gate",
            "note": "Candidate registration is Stage 6 integration "
                    "work; shadow/promotion cannot precede sealed "
                    "evidence.",
        },
    }
    return {
        "overall": "INCONCLUSIVE_blocked_no_sealed_data",
        "promotion": "no promotion; champion sentinelnet-ens5-v1 "
                     "unchanged and still serving",
        "gates": gates,
    }


# ------------------------------------------------------------ rollout pass --
@torch.no_grad()
def rollout_chunk(ens: ProbabilisticGRUEnsemble, hist: np.ndarray,
                  masks: np.ndarray, future: np.ndarray,
                  trajectories: int, seed: int) -> dict:
    """One chunk: predictive mean, coverage hits, per-feature NLL, risk.

    Mirrors Member.rollout_batch exactly (same per-member generator
    seeding: seed * 1_000_003 + member seed) while also scoring the
    true future states under each horizon step's predictive
    distribution (free-running NLL per feature). Future masks carry
    the last observed mask forward, as in serving rollout.
    """
    batch = len(hist)
    mean_states = np.zeros((batch, 10, 48), np.float64)
    nll_sum = np.zeros((batch, len(HORIZON_STEPS), 48), np.float64)
    cover_hits = {lvl: np.zeros((batch, len(HORIZON_STEPS), 48),
                                 np.float32)
                  for lvl in COVERAGE_LEVELS}
    risk = {name: np.zeros((batch, len(ens.members), trajectories,
                            len(HORIZON_STEPS)), np.float32)
            for name in ("sustained", "onset", "intensity")}
    clip_rates = []
    degraded = masks[:, -1] <= 0
    for mi, member in enumerate(ens.members):
        model = member.dynamics
        model.eval()
        if member.readout is not None:
            member.readout.eval()
        hist_t = torch.tensor(hist, dtype=torch.float32)
        msk_t = torch.tensor(masks, dtype=torch.float32)
        for t in range(10):
            hist_t[:, t] = model.apply_mask_imputation(hist_t[:, t],
                                                       msk_t[:, t])
        fut_mask = msk_t[:, -1:].expand(batch, 10).clone()
        rep = trajectories
        hist_r = hist_t.repeat_interleave(rep, 0)
        msk_r = msk_t.repeat_interleave(rep, 0)
        fut_r = fut_mask.repeat_interleave(rep, 0)
        h, prev_phi = model.encode_history(hist_r, msk_r)
        last_observed = hist_r[:, -1].clone()
        generator = torch.Generator().manual_seed(
            int(seed) * 1_000_003 + int(member.seed))
        states, h_by_step = [], {}
        for k in range(1, 11):
            params = model.params_from_h(h)
            if k in HORIZON_STEPS:
                hi = HORIZON_STEPS.index(k)
                target = torch.tensor(
                    future[:, k - 1], dtype=torch.float32
                ).repeat_interleave(rep, 0)
                nll = model.nll_per_feature(params, target).numpy()
                nll_sum[:, hi] += nll.reshape(batch, rep, 48).mean(1)
            x_next = model.sample(params, generator)
            x_next, rate = model.project(x_next)
            clip_rates.append(rate)
            x_next = model.apply_mask_imputation(x_next, fut_r[:, k - 1])
            states.append(x_next)
            h, prev_phi = model.step(x_next, fut_r[:, k - 1], h, prev_phi)
            if k in HORIZON_STEPS:
                h_by_step[k] = h.clone()
        states_t = torch.stack(states, 1)               # (B*M, 10, 48)
        states_np = states_t.numpy().reshape(batch, rep, 10, 48)
        mean_states += states_np.mean(1) / len(ens.members)
        # Coverage from this member's trajectories, averaged over
        # members below (each member is an equal-weight mixture part;
        # per-member interval hits averaged = mixture coverage of
        # member-wise intervals, stated in the report).
        for hi, k in enumerate(HORIZON_STEPS):
            samples = states_np[:, :, k - 1]            # B,M,48
            truth = future[:, k - 1]
            for lvl, (lo_q, hi_q) in COVERAGE_LEVELS.items():
                lo = np.quantile(samples, lo_q, axis=1)
                hi_v = np.quantile(samples, hi_q, axis=1)
                cover_hits[lvl][:, hi] += (
                    (truth >= lo) & (truth <= hi_v)).astype(np.float32) \
                    / len(ens.members)
        spread = np.zeros((batch, 10, 4), np.float32)
        for k in range(10):
            spread[:, k] = group_spread(
                model, states_t[:, k].reshape(batch, rep, 48)).numpy()
        if member.readout is not None:
            for hi, k in enumerate(HORIZON_STEPS):
                spread_k = torch.tensor(
                    spread[:, k - 1]).repeat_interleave(rep, 0)
                feats = readout_features(
                    model, h_by_step[k], states_t[:, k - 1],
                    last_observed, spread_k)
                logits = member.readout(
                    feats, torch.full((len(feats),), hi,
                                      dtype=torch.long))
                probs = torch.sigmoid(logits).numpy().reshape(
                    batch, rep, 3)
                risk["sustained"][:, mi, :, hi] = probs[..., 0]
                risk["onset"][:, mi, :, hi] = probs[..., 1]
                risk["intensity"][:, mi, :, hi] = probs[..., 2]
    out = {
        "mean_states": mean_states.astype(np.float32),
        "nll_per_feature": (nll_sum / len(ens.members)).astype(np.float32),
        "clipping_rate": np.float32(np.mean(clip_rates)),
        "degraded": degraded,
    }
    for lvl in COVERAGE_LEVELS:
        out[f"cover{lvl}"] = cover_hits[lvl]
    for name in risk:
        flat = risk[name].reshape(batch, -1, len(HORIZON_STEPS))
        out[f"{name}_mean"] = flat.mean(1).astype(np.float32)
        out[f"{name}_q10"] = np.quantile(flat, 0.1, axis=1).astype(np.float32)
        out[f"{name}_q90"] = np.quantile(flat, 0.9, axis=1).astype(np.float32)
    return out


def cached_rollout(ens, dev: dict, trajectories: int, chunk: int,
                   cache_key: str) -> dict:
    cache_dir = CACHE_ROOT / f"dev_eval_{cache_key}"
    cache_dir.mkdir(parents=True, exist_ok=True)
    hist, masks = dev["seq"][:, :10], dev["masks"][:, :10]
    future = dev["seq"][:, 10:]
    parts = []
    for i in range(0, len(hist), chunk):
        path = cache_dir / f"chunk_{i:06d}.npz"
        if path.exists():
            with np.load(path) as z:
                parts.append({k: z[k] for k in z.files})
            print(f"  chunk {i}: cache hit", flush=True)
            continue
        t0 = time.time()
        part = rollout_chunk(ens, hist[i:i + chunk], masks[i:i + chunk],
                             future[i:i + chunk], trajectories,
                             seed=ROLLOUT_SEED + i)
        np.savez_compressed(path, **part)
        parts.append(part)
        print(f"  chunk {i}: rolled in {time.time() - t0:.1f}s",
              flush=True)
    merged = {}
    for key in parts[0]:
        if key == "clipping_rate":
            merged[key] = float(np.mean([float(p[key]) for p in parts]))
        else:
            merged[key] = np.concatenate([p[key] for p in parts], 0)
    return merged


# --------------------------------------------------------------- baselines --
def fit_baselines(train: dict, raw_mean: np.ndarray,
                  raw_std: np.ndarray) -> dict:
    """Frozen comparator set fit on train days only (dev report recipe).

    Compact-23 surface for continuity with ADR-0077; full-48 ridge /
    time-of-day are the same recipe extended to all generated
    features for feature-wise reporting (labelled as such).
    Damped k and tau are train-chosen exactly as in the dev report.
    """
    compact = list(COMPACT_IDX)

    def std(x):
        return (x - raw_mean) / raw_std

    train_last = std(train["seq"][:, 9])
    fitted = {"tau": {}, "damped_k": {}, "ridge_compact": {},
              "ridge_full": {}, "tod_compact": {}, "tod_full": {}}
    for step in range(1, 11):
        fut = std(train["seq"][:, 9 + step])
        delta = np.abs(fut[:, compact]
                       - train_last[:, compact]).mean(1)
        tau = float(np.quantile(delta, 0.75))
        fitted["tau"][step] = tau
        trans = delta > tau
        best_k, best_mae = 0.0, float("inf")
        for k in np.arange(0.0, 0.51, 0.1):
            pred = train_last[:, compact] \
                + k * (0.0 - train_last[:, compact])
            mae = float(np.abs(pred[trans]
                               - fut[trans][:, compact]).mean())
            if mae < best_mae:
                best_k, best_mae = float(k), mae
        fitted["damped_k"][step] = best_k
        fitted["ridge_compact"][step] = ridge_fit(
            train_last[:, compact], fut[:, compact])
        fitted["ridge_full"][step] = ridge_fit(train_last, fut)
        bins = tod_bin(train["target_minutes"][:, step - 1])
        fitted["tod_compact"][step] = tod_means(
            fut[:, compact], bins, 48)[0]
        fitted["tod_full"][step] = tod_means(fut, bins, 48)[0]
    return fitted


def baseline_predictions(fitted: dict, data: dict, raw_mean, raw_std,
                         step: int) -> dict[str, np.ndarray]:
    """Standardised full-48 predictions per baseline at one step."""
    last = (data["seq"][:, 9] - raw_mean) / raw_std
    compact = list(COMPACT_IDX)
    bins = tod_bin(data["target_minutes"][:, step - 1])
    ridge_full = ridge_predict(fitted["ridge_full"][step], last)
    # Compact ridge overwrites compact columns so the gate surface
    # uses the exact dev-report comparator.
    ridge_full[:, compact] = ridge_predict(
        fitted["ridge_compact"][step], last[:, compact])
    tod_full = fitted["tod_full"][step][bins].copy()
    tod_full[:, compact] = fitted["tod_compact"][step][bins]
    return {
        "persistence": last,
        "damped_persistence": last + fitted["damped_k"][step] * (0 - last),
        "train_mean": np.zeros_like(last),
        "time_of_day": tod_full,
        "ridge_ar": ridge_full,
    }


def error_block(pred_std: np.ndarray, fut_std: np.ndarray,
                trans: np.ndarray) -> dict:
    """MAE/RMSE in train-std units (= normalised) per subset."""
    err = pred_std - fut_std
    out = {}
    for name, sel in (("overall", np.ones(len(err), bool)),
                      ("transition", trans), ("quiet", ~trans)):
        e = err[sel]
        out[name] = {
            "n": int(sel.sum()),
            "mae_normalised": float(np.abs(e).mean()) if len(e) else None,
            "rmse_normalised": float(np.sqrt((e ** 2).mean()))
                               if len(e) else None,
        }
    return out


# ------------------------------------------------------------------- LR ----
def lr_scores(train: dict, data: dict, label_key: str) -> np.ndarray:
    """Matched 490-feature LR: scaler train-only, C=1.0, balanced,
    lbfgs, one model per horizon (ADR-0054/0055/0077 recipe)."""
    def flat(d):
        hist = d["seq"][:, :10]
        mask = d["masks"][:, :10][:, :, None]
        return np.concatenate([hist, mask], 2).reshape(len(hist), -1)

    scaler = StandardScaler().fit(flat(train))
    x_train, x_data = scaler.transform(flat(train)), \
        scaler.transform(flat(data))
    scores = np.zeros((len(x_data), len(HORIZON_STEPS)))
    for hi in range(len(HORIZON_STEPS)):
        clf = LogisticRegression(C=1.0, solver="lbfgs",
                                 class_weight="balanced",
                                 max_iter=1000, random_state=42)
        clf.fit(x_train, train[label_key][:, hi].astype(int))
        scores[:, hi] = clf.predict_proba(x_data)[:, 1]
    return scores


def pooled_day_bootstrap(days: np.ndarray, statistic,
                         draws: int = BOOTSTRAP_DRAWS,
                         seed: int = BOOTSTRAP_SEED) -> dict:
    """Day-clustered CI for a pooled statistic over windows.

    ``statistic(sel_mask_or_indices)`` returns a float or None
    (undefined draws are dropped and counted). Days resampled with
    replacement; all windows of a drawn day enter with multiplicity.
    """
    unique = sorted(set(days.tolist()))
    by_day = {d: np.flatnonzero(days == d) for d in unique}
    rng = np.random.default_rng(seed)
    values, undefined = [], 0
    for _ in range(draws):
        picked = rng.choice(unique, size=len(unique), replace=True)
        idx = np.concatenate([by_day[d] for d in picked])
        v = statistic(idx)
        if v is None or not np.isfinite(v):
            undefined += 1
        else:
            values.append(float(v))
    values = np.array(values)
    return {"ci95": [float(np.quantile(values, 0.025)),
                     float(np.quantile(values, 0.975))],
            "draws": draws, "undefined_draws": undefined, "seed": seed,
            "days": unique}


# ------------------------------------------------------------------- main --
def git_revision() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:
        return "unknown"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--trajectories", type=int, default=32,
                    help="trajectories/member (frozen inference: 32)")
    ap.add_argument("--chunk", type=int, default=256)
    ap.add_argument("--latency-windows", type=int, default=30)
    args = ap.parse_args()
    torch.set_num_threads(2)
    t_start = time.time()

    cfg = load_config()
    manifest = json.loads((MODEL_DIR / "manifest.json").read_text())
    assert manifest["version"] == "probgru-ens5-v1"
    assert manifest["schema_sha256"] == schema_sha256()
    days_used = cfg["data"]["train_days"] + cfg["data"]["val_days"]
    bad = FORBIDDEN_DAYS.intersection(days_used)
    if bad:
        raise RuntimeError(f"exposed test days in dev config: {bad}")

    arrays = day_arrays(cfg)
    train = windows(arrays, cfg, "train")
    val = windows(arrays, cfg, "val")
    dev = {k: np.concatenate([train[k], val[k]], 0)
           for k in ("seq", "masks", "sustained", "onset", "intensity",
                     "target_minutes", "days")}
    dev["split"] = np.array(["train"] * len(train["days"])
                            + ["val"] * len(val["days"]))
    # Window end index within its day (history = states end-9..end).
    end_idx = []
    for split_days in (cfg["data"]["train_days"], cfg["data"]["val_days"]):
        for day in split_days:
            n = len(arrays[day]["X"]) - 20 + 1
            end_idx.extend(range(9, 9 + n))
    dev["end_idx"] = np.array(end_idx)
    raw_mean = np.asarray(manifest["raw_train_mean"], dtype=np.float64)
    raw_std = np.asarray(manifest["raw_train_std"], dtype=np.float64)
    raw_std = np.where(raw_std < 1e-9, 1.0, raw_std)

    ens = ProbabilisticGRUEnsemble.load(MODEL_DIR)
    cache_key = hashlib.sha256(
        (manifest["config_sha256"] + "".join(
            m["sha256"] for m in manifest["members"])
         + f"|M{args.trajectories}|seed{ROLLOUT_SEED}").encode()
    ).hexdigest()[:16]
    print(f"dev windows {len(dev['days'])} "
          f"(train {len(train['days'])}, val {len(val['days'])}), "
          f"M={args.trajectories}/member, cache {cache_key}",
          flush=True)
    roll = cached_rollout(ens, dev, args.trajectories, args.chunk,
                          cache_key)
    mean_states = roll["mean_states"].astype(np.float64)
    assert np.isfinite(mean_states).all()
    assert np.isfinite(roll["sustained_mean"]).all()

    fitted = fit_baselines(train, raw_mean, raw_std)
    compact = list(COMPACT_IDX)

    # ---- dynamics ----------------------------------------------------
    # Per-window transition-subset MAE (compact) per step, challenger
    # and ridge, retained for the day-clustered CI.
    dyn_per_step: dict[str, dict] = {}
    feature_wise: dict[str, dict] = {}
    trans_mae_window = {name: np.zeros((len(dev["days"]), 3))
                        for name in ("probabilistic_gru", "ridge_ar")}
    trans_sel_window = np.zeros((len(dev["days"]), 3), bool)
    for si, step in enumerate((1, 2, 4)):
        fut_c = (dev["seq"][:, 9 + step][:, compact]
                 - raw_mean[compact]) / raw_std[compact]
        last_c = (dev["seq"][:, 9][:, compact]
                  - raw_mean[compact]) / raw_std[compact]
        trans = np.abs(fut_c - last_c).mean(1) > fitted["tau"][step]
        trans_sel_window[:, si] = trans
        preds = baseline_predictions(fitted, dev, raw_mean, raw_std, step)
        chal = (mean_states[:, step - 1] - raw_mean) / raw_std
        trans_mae_window["probabilistic_gru"][:, si] = \
            np.abs(chal[:, compact] - fut_c).mean(1)
        trans_mae_window["ridge_ar"][:, si] = \
            np.abs(preds["ridge_ar"][:, compact] - fut_c).mean(1)

    for step in HORIZON_STEPS:
        fut = (dev["seq"][:, 9 + step] - raw_mean) / raw_std
        last = (dev["seq"][:, 9] - raw_mean) / raw_std
        trans = np.abs(fut[:, compact] - last[:, compact]).mean(1) \
            > fitted["tau"][step]
        preds = baseline_predictions(fitted, dev, raw_mean, raw_std, step)
        chal = (mean_states[:, step - 1] - raw_mean) / raw_std
        rows = {}
        for name, pred in [("probabilistic_gru", chal),
                           *preds.items()]:
            rows[name] = {
                "compact23": error_block(pred[:, compact],
                                         fut[:, compact], trans),
                "full48": error_block(pred, fut, trans),
            }
        hi = HORIZON_STEPS.index(step)
        nll = roll["nll_per_feature"][:, hi].astype(np.float64)
        rows["probabilistic_gru"]["nll"] = {
            "weighted_group_mean": float(np.mean([
                nll[:, GROUP_IDX[g]].mean()
                * {"A": 1.0, "B": 1.0, "C": 1.0, "D": 0.25}[g]
                for g in "ABCD"]) / 3.25),
            "per_group": {g: float(nll[:, GROUP_IDX[g]].mean())
                          for g in "ABCD"},
            "transition_weighted": float(np.mean([
                nll[trans][:, GROUP_IDX[g]].mean()
                * {"A": 1.0, "B": 1.0, "C": 1.0, "D": 0.25}[g]
                for g in "ABCD"]) / 3.25) if trans.any() else None,
            "note": "free-running predictive NLL in raw schema space; "
                    "deterministic baselines have no NLL",
        }
        rows["probabilistic_gru"]["coverage"] = {
            str(lvl): {
                "overall": float(roll[f"cover{lvl}"][:, hi].mean()),
                "per_group": {g: float(
                    roll[f"cover{lvl}"][:, hi][:, GROUP_IDX[g]].mean())
                    for g in "ABCD"},
            } for lvl in COVERAGE_LEVELS}
        dyn_per_step[str(step)] = {
            "tau_train_q75_compact": fitted["tau"][step],
            "damped_k_train_chosen": fitted["damped_k"][step],
            "transition_n": int(trans.sum()),
            "quiet_n": int((~trans).sum()),
            "predictors": rows,
        }
        # Feature-wise: MAE/RMSE normalised per predictor + challenger
        # NLL/coverage per feature.
        fw = {}
        for j, name in enumerate(FEATURES):
            entry = {"group": GROUP_OF[name],
                     "compact23": j in compact, "predictors": {}}
            for pname, pred in [("probabilistic_gru", chal),
                                *preds.items()]:
                err = pred[:, j] - fut[:, j]
                entry["predictors"][pname] = {
                    "mae_normalised": float(np.abs(err).mean()),
                    "rmse_normalised": float(np.sqrt((err ** 2).mean())),
                    "transition_mae_normalised": float(
                        np.abs(err[trans]).mean()) if trans.any() else None,
                }
            entry["probabilistic_gru_nll"] = float(nll[:, j].mean())
            entry["probabilistic_gru_coverage"] = {
                str(lvl): float(roll[f"cover{lvl}"][:, hi, j].mean())
                for lvl in COVERAGE_LEVELS}
            fw[name] = entry
        feature_wise[str(step)] = fw

    def trans_avg(name: str) -> float:
        return float(np.mean([
            dyn_per_step[str(s)]["predictors"][name]["compact23"]
            ["transition"]["mae_normalised"] for s in (1, 2, 4)]))

    baseline_avgs = {name: trans_avg(name) for name in BASELINES}
    strongest = min(baseline_avgs, key=baseline_avgs.get)
    chal_avg = trans_avg("probabilistic_gru")
    rel_improvement = (baseline_avgs[strongest] - chal_avg) \
        / baseline_avgs[strongest]

    # Day-clustered CI: relative improvement vs ridge AR (strongest
    # simple baseline named on dev in the Stages 1-3 report and
    # re-derived here), pooled over transition windows, steps 1/2/4.
    def dyn_stat(idx: np.ndarray):
        sel = trans_sel_window[idx]
        if sel.sum() == 0:
            return None
        chal_m = trans_mae_window["probabilistic_gru"][idx][sel].mean()
        ridge_m = trans_mae_window["ridge_ar"][idx][sel].mean()
        return (ridge_m - chal_m) / ridge_m

    dyn_ci = pooled_day_bootstrap(dev["days"], dyn_stat)
    dyn_per_day = {}
    for day in sorted(set(dev["days"].tolist())):
        idx = np.flatnonzero(dev["days"] == day)
        sel = trans_sel_window[idx]
        dyn_per_day[day] = {
            "split": "train" if day in cfg["data"]["train_days"] else "val",
            "transition_window_steps": int(sel.sum()),
            "challenger_transition_mae_steps124": float(
                trans_mae_window["probabilistic_gru"][idx][sel].mean())
                if sel.any() else None,
            "ridge_ar_transition_mae_steps124": float(
                trans_mae_window["ridge_ar"][idx][sel].mean())
                if sel.any() else None,
        }

    # ---- risk vs matched LR -------------------------------------------
    lr_sustained = lr_scores(train, dev, "sustained")
    lr_onset = lr_scores(train, dev, "onset")
    chal_sustained = roll["sustained_mean"].astype(np.float64)
    chal_onset = roll["onset_mean"].astype(np.float64)

    def risk_block(scores: np.ndarray, labels: np.ndarray) -> dict:
        per_h = {str(k): risk_row(labels[:, hi], scores[:, hi])
                 for hi, k in enumerate(HORIZON_STEPS)}
        per_day = {}
        for day in sorted(set(dev["days"].tolist())):
            sel = dev["days"] == day
            per_day[day] = {
                "split": "train" if day in cfg["data"]["train_days"]
                         else "val",
                "per_horizon_step": {
                    str(k): risk_row(labels[sel, hi], scores[sel, hi])
                    for hi, k in enumerate(HORIZON_STEPS)},
            }
        prs = [v["pr_auc"] for v in per_h.values()
               if v["pr_auc"] is not None]
        return {"per_horizon_step": per_h, "per_day": per_day,
                "mean_pr_auc": float(np.mean(prs)) if prs else None}

    risk = {
        "target": "sustained attack presence at t+k (separate from "
                  "onset; no early-warning claim)",
        "probabilistic_gru": risk_block(chal_sustained, dev["sustained"]),
        "matched_lr_490": risk_block(lr_sustained, dev["sustained"]),
    }
    risk["mean_pr_auc_diff_challenger_minus_lr"] = \
        risk["probabilistic_gru"]["mean_pr_auc"] \
        - risk["matched_lr_490"]["mean_pr_auc"]

    def risk_stat(idx: np.ndarray):
        diffs = []
        for hi in range(len(HORIZON_STEPS)):
            y = dev["sustained"][idx, hi]
            if len(set(y.tolist())) < 2:
                return None
            diffs.append(
                average_precision_score(y, chal_sustained[idx, hi])
                - average_precision_score(y, lr_sustained[idx, hi]))
        return float(np.mean(diffs))

    risk["day_clustered_ci_mean_pr_auc_diff"] = pooled_day_bootstrap(
        dev["days"], risk_stat)

    # ---- onset events (descriptive only) ------------------------------
    # Map (day, end_idx) -> dev window row for event lookups.
    row_of = {(day, int(end)): i for i, (day, end) in
              enumerate(zip(dev["days"], dev["end_idx"]))}
    events = []
    for day in days_used:
        attack = arrays[day]["attack"]
        for t in onset_events(attack):
            caught = {}
            for hi, k in enumerate(HORIZON_STEPS):
                row = row_of.get((day, t - k))
                if row is None:
                    caught[str(k)] = None     # no window ends t-k
                else:
                    caught[str(k)] = bool(
                        chal_onset[row, hi] >= 0.5)
            leads = [k * 30 for k in HORIZON_STEPS
                     if caught[str(k)]]
            events.append({
                "day": day,
                "split": "train" if day in cfg["data"]["train_days"]
                         else "val",
                "onset_state_index": int(t),
                "caught_before_onset_by_horizon_step": caught,
                "caught_before_onset_any_horizon": bool(leads),
                "earliest_lead_seconds": max(leads) if leads else None,
                "evaluable_horizons": [k for k in HORIZON_STEPS
                                       if caught[str(k)] is not None],
            })
    evaluable = [e for e in events if e["evaluable_horizons"]]
    caught_any = [e for e in evaluable
                  if e["caught_before_onset_any_horizon"]]
    leads_all = sorted(e["earliest_lead_seconds"] for e in caught_any)
    onset_block = {
        "definition": "onset state = attack present and absent in the "
                      "previous state of the same day; caught before "
                      "onset = onset-head risk >= 0.5 from the window "
                      "ending k states before the onset state, "
                      "k in {1,2,4,10} (lead k*30 s). Descriptive "
                      "only: sustained-risk forecasting, no "
                      "early-warning claim (ADR-0055/0065).",
        "events_total": len(events),
        "events_evaluable": len(evaluable),
        "caught_before_onset_any_horizon": len(caught_any),
        "event_recall_any_horizon": (
            len(caught_any) / len(evaluable) if evaluable else None),
        "per_horizon": {},
        "lead_time_seconds_distribution": {
            "caught_leads_sorted": leads_all,
            "median": float(np.median(leads_all)) if leads_all else None,
            "min": min(leads_all) if leads_all else None,
            "max": max(leads_all) if leads_all else None,
        },
        "missed_events": [e for e in evaluable
                          if not e["caught_before_onset_any_horizon"]],
        "events": events,
        "window_level_onset_risk": {
            "probabilistic_gru_onset_head": risk_block(
                chal_onset, dev["onset"]),
            "matched_lr_onset_target": risk_block(lr_onset, dev["onset"]),
        },
    }
    for hi, k in enumerate(HORIZON_STEPS):
        ev_k = [e for e in events
                if e["caught_before_onset_by_horizon_step"][str(k)]
                is not None]
        caught_k = [e for e in ev_k
                    if e["caught_before_onset_by_horizon_step"][str(k)]]
        # False alarms: onset risk >= 0.5 where no onset at target;
        # denominator benign-target window-hours (30 s each).
        y = dev["onset"][:, hi]
        fa = int(((chal_onset[:, hi] >= 0.5) & (y == 0)).sum())
        benign_hours = float((y == 0).sum()) * 30.0 / 3600.0
        fa_lr = int(((lr_onset[:, hi] >= 0.5) & (y == 0)).sum())
        # Sustained false alarms reported separately, never merged
        # into the onset/early-warning account.
        ys = dev["sustained"][:, hi]
        fa_sust = int(((chal_sustained[:, hi] >= 0.5)
                       & (ys == 0)).sum())
        benign_hours_sust = float((ys == 0).sum()) * 30.0 / 3600.0
        onset_block["per_horizon"][str(k)] = {
            "lead_seconds": k * 30,
            "events_evaluable": len(ev_k),
            "caught_before_onset": len(caught_k),
            "event_recall": len(caught_k) / len(ev_k) if ev_k else None,
            "onset_false_alarms": fa,
            "onset_false_alarms_per_benign_hour": fa / benign_hours
                if benign_hours else None,
            "lr_onset_false_alarms_per_benign_hour": fa_lr / benign_hours
                if benign_hours else None,
            "sustained_false_alarms_separate": fa_sust,
            "sustained_false_alarms_per_benign_hour_separate":
                fa_sust / benign_hours_sust if benign_hours_sust else None,
        }

    # ---- latency (single window, frozen M) ----------------------------
    lat = []
    hist0 = dev["seq"][:args.latency_windows, :10]
    mask0 = dev["masks"][:args.latency_windows, :10]
    for i in range(len(hist0)):
        t0 = time.perf_counter()
        ens.rollout(hist0[i], mask0[i],
                    trajectories=args.trajectories, seed=ROLLOUT_SEED + i)
        lat.append(time.perf_counter() - t0)
    lat = np.array(lat)
    latency = {
        "single_window_ensemble_rollout_seconds": {
            "p50": float(np.quantile(lat, 0.50)),
            "p95": float(np.quantile(lat, 0.95)),
            "p99": float(np.quantile(lat, 0.99)),
            "n": int(len(lat)),
        },
        "trajectories_per_member": args.trajectories,
        "members": len(ens.members),
        "hardware": f"{platform.machine()} {platform.platform()}",
        "torch_threads": torch.get_num_threads(),
        "note": "model rollout only; live end-to-end latency "
                "(window close -> forecast, remaining lead) is "
                "Stage 5",
    }

    # ---- no-regression checks (dev) ------------------------------------
    chal_risk = risk["probabilistic_gru"]["per_horizon_step"]
    lr_risk = risk["matched_lr_490"]["per_horizon_step"]
    f1_chal = np.mean([chal_risk[str(k)]["f1_at_0p5"]
                       for k in HORIZON_STEPS])
    f1_lr = np.mean([lr_risk[str(k)]["f1_at_0p5"]
                     for k in HORIZON_STEPS])
    ece_max = max(chal_risk[str(k)]["ece_10bin"] for k in HORIZON_STEPS)
    alarm_chal = np.mean([chal_risk[str(k)]["alarm_rate_at_0p5"]
                          for k in HORIZON_STEPS])
    alarm_lr = np.mean([lr_risk[str(k)]["alarm_rate_at_0p5"]
                        for k in HORIZON_STEPS])
    no_regression = {
        "f1_at_0p5_not_more_than_0p02_below_lr": bool(
            f1_chal >= f1_lr - 0.02),
        "ece_le_0p20_all_horizons": bool(ece_max <= 0.20),
        "alarm_rate_le_2x_lr": bool(alarm_chal <= 2 * alarm_lr),
        "no_nan_inf_outputs": bool(
            np.isfinite(mean_states).all()
            and np.isfinite(chal_sustained).all()
            and np.isfinite(chal_onset).all()),
        "degraded_histories_labelled": bool(roll["degraded"].any()),
        "p95_rollout_latency_le_1s": bool(
            latency["single_window_ensemble_rollout_seconds"]["p95"]
            <= 1.0),
        "values": {"mean_f1_challenger": float(f1_chal),
                   "mean_f1_lr": float(f1_lr),
                   "max_ece_challenger": float(ece_max),
                   "mean_alarm_rate_challenger": float(alarm_chal),
                   "mean_alarm_rate_lr": float(alarm_lr),
                   "degraded_windows": int(roll["degraded"].sum())},
    }

    report = {
        "stage": 4,
        "kind": "frozen_exploratory_dev_evaluation_not_sealed",
        "label": "EXPLORATORY / DEV (train+val) - not sealed, not a "
                 "holdout, no gate verdict, no promotion",
        "protocol": "ADR-0076/0077; model/config frozen before this "
                    "evaluation; nothing selected or tuned here",
        "model": {
            "version": manifest["version"],
            "config_sha256": manifest["config_sha256"],
            "schema_sha256": manifest["schema_sha256"],
            "members": manifest["members"],
            "trajectories_per_member": args.trajectories,
            "rollout_seed_base": ROLLOUT_SEED,
        },
        "partitions": {
            "dev_train_days": cfg["data"]["train_days"],
            "dev_val_days": cfg["data"]["val_days"],
            "dev_windows": int(len(dev["days"])),
            "train_windows": int(len(train["days"])),
            "val_windows": int(len(val["days"])),
            "train_windows_in_sample_for_all_arms": True,
            "exposed_test_days_loaded": False,
            "sealed": "none exists; requires dated ADR-0077 addendum "
                      "designating >= 5 not-yet-accessed chronological "
                      "days with file hashes before first load",
        },
        "dynamics": {
            "surface": "compact-23 standardised (train mean/std) "
                       "transition subset, tau = train q75 per step; "
                       "full-48 reported alongside; normalised = "
                       "train-std units",
            "per_horizon_step": dyn_per_step,
            "feature_wise_per_horizon_step": feature_wise,
            "transition_mae_mean_steps_1_2_4_compact23": {
                **baseline_avgs, "probabilistic_gru": chal_avg},
            "strongest_simple_baseline_named_on_dev": strongest,
            "relative_improvement_vs_strongest": rel_improvement,
            "day_clustered_ci_relative_improvement_vs_ridge_ar": {
                **dyn_ci, "per_day": dyn_per_day,
                "point_pooled": dyn_stat(np.arange(len(dev["days"]))),
            },
            "clipping_rate": roll["clipping_rate"],
            "coverage_note": "interval hits computed per member from "
                             "its trajectories and averaged over "
                             "members (equal-weight mixture parts)",
        },
        "risk": risk,
        "onset": onset_block,
        "latency": latency,
        "gate_assessment_preliminary": gate_assessment(
            rel_improvement, dyn_ci["ci95"],
            risk["mean_pr_auc_diff_challenger_minus_lr"],
            no_regression),
        "provenance": {
            "git_revision": git_revision(),
            "environment": {"python": platform.python_version(),
                            "torch": torch.__version__,
                            "numpy": np.__version__,
                            "platform": platform.platform()},
            "duration_seconds": time.time() - t_start,
            "cache_key": cache_key,
        },
    }
    REPORT_JSON.write_text(json.dumps(report, indent=2))
    REPORT_MD.write_text(render_markdown(report))
    print(f"wrote {REPORT_JSON} and {REPORT_MD}")
    print(f"dynamics transition MAE steps1/2/4: challenger "
          f"{chal_avg:.4f} vs strongest {strongest} "
          f"{baseline_avgs[strongest]:.4f} "
          f"(rel {rel_improvement:+.2%}, CI {dyn_ci['ci95']})")
    print(f"risk mean PR-AUC diff vs LR: "
          f"{risk['mean_pr_auc_diff_challenger_minus_lr']:+.4f} "
          f"CI {risk['day_clustered_ci_mean_pr_auc_diff']['ci95']}")
    print(f"onsets: {len(caught_any)}/{len(evaluable)} caught before "
          f"onset (descriptive only)")
    print("sealed gate: INCONCLUSIVE/blocked - no sealed data exists")
    return 0


def render_markdown(r: dict) -> str:
    dyn = r["dynamics"]
    lines = [
        "# Probabilistic GRU — Stage 4 frozen dev evaluation "
        "(exploratory, not sealed)",
        "",
        f"**{r['label']}.** Model `{r['model']['version']}`, config "
        f"hash `{r['model']['config_sha256']}`, schema hash "
        f"`{r['model']['schema_sha256']}`, "
        f"{r['model']['trajectories_per_member']} trajectories/member. "
        "Dev = train days (in-sample for every arm) + validation days "
        "(Stage A checkpoint selection). Exposed test days were not "
        "loaded. **No sealed data exists**: a sealed partition "
        "requires a dated ADR-0077 addendum designating ≥5 "
        "not-yet-accessed chronological days with file hashes before "
        "first load, so the sealed gate is **INCONCLUSIVE/blocked** "
        "and no promotion-grade claim is made. Champion "
        "`sentinelnet-ens5-v1` untouched; no promotion.",
        "",
        "## Dynamics (transition subset, compact-23, normalised MAE)",
        "",
        "| predictor | step 1 | step 2 | step 4 | step 10 | "
        "mean 1/2/4 |",
        "|---|---|---|---|---|---|",
    ]
    names = ["probabilistic_gru", *BASELINES]
    for name in names:
        cells = []
        for step in HORIZON_STEPS:
            cells.append(
                f"{dyn['per_horizon_step'][str(step)]['predictors'][name]['compact23']['transition']['mae_normalised']:.3f}")
        avg = dyn["transition_mae_mean_steps_1_2_4_compact23"][name]
        lines.append(f"| {name} | " + " | ".join(cells)
                     + f" | {avg:.3f} |")
    ci = dyn["day_clustered_ci_relative_improvement_vs_ridge_ar"]
    lines += [
        "",
        f"Strongest simple baseline named on dev: "
        f"**{dyn['strongest_simple_baseline_named_on_dev']}**. "
        f"Challenger relative improvement "
        f"{dyn['relative_improvement_vs_strongest']:+.1%} "
        f"(day-clustered 95% CI "
        f"[{ci['ci95'][0]:+.1%}, {ci['ci95'][1]:+.1%}], "
        f"{ci['draws']} draws over {len(ci['days'])} dev days). "
        "Per-horizon overall/transition/quiet MAE+RMSE, full-48, "
        "feature-wise errors, challenger NLL and 50/80/95% coverage "
        "are in the machine-readable report.",
        "",
        "## Risk vs matched 490-feature LR (sustained, dev)",
        "",
        "| horizon | challenger PR-AUC | LR PR-AUC | challenger "
        "ROC | LR ROC | challenger F1@0.5 | LR F1@0.5 |",
        "|---|---|---|---|---|---|---|",
    ]
    for k in HORIZON_STEPS:
        c = r["risk"]["probabilistic_gru"]["per_horizon_step"][str(k)]
        l = r["risk"]["matched_lr_490"]["per_horizon_step"][str(k)]
        lines.append(
            f"| {k * 30}s | {c['pr_auc']:.3f} | {l['pr_auc']:.3f} | "
            f"{c['roc_auc']:.3f} | {l['roc_auc']:.3f} | "
            f"{c['f1_at_0p5']:.3f} | {l['f1_at_0p5']:.3f} |")
    rci = r["risk"]["day_clustered_ci_mean_pr_auc_diff"]
    lines += [
        "",
        f"Mean PR-AUC diff (challenger − LR): "
        f"{r['risk']['mean_pr_auc_diff_challenger_minus_lr']:+.3f} "
        f"(day-clustered 95% CI [{rci['ci95'][0]:+.3f}, "
        f"{rci['ci95'][1]:+.3f}]). Precision/recall/FPR/Brier/ECE "
        "per horizon and per day are in the JSON report. "
        "Pooled dev risk is dominated by in-sample train days "
        "for every arm; on the two validation days alone the "
        "challenger trails LR at every horizon (Stages 1-3 dev "
        "report: mean PR-AUC 0.160 vs 0.187). The pooled diff "
        "is therefore not evidence the risk gate would pass on "
        "sealed data.",
        "",
        "## Onsets (descriptive only, no early-warning claim)",
        "",
        f"Events {r['onset']['events_total']} "
        f"(evaluable {r['onset']['events_evaluable']}), caught "
        f"before onset at any horizon "
        f"{r['onset']['caught_before_onset_any_horizon']}, missed "
        f"{len(r['onset']['missed_events'])}. Lead distribution and "
        "false alarms per benign-hour (onset and sustained reported "
        "separately) are in the JSON report. Sustained-risk "
        "forecasting only; early warning is not demonstrated "
        "(ADR-0055/0065).",
        "",
        "## Preliminary gate assessment vs ADR-0077 (dev only)",
        "",
    ]
    for gate, row in r["gate_assessment_preliminary"]["gates"].items():
        lines.append(f"- **{gate}**: {row['status']} — "
                     f"{row['criterion']}")
    lines += [
        "",
        f"Overall: **{r['gate_assessment_preliminary']['overall']}**. "
        f"{r['gate_assessment_preliminary']['promotion']}.",
        "",
        "Machine-readable report: "
        "`reports/probabilistic_gru_dev_evaluation.json`.",
        "",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    raise SystemExit(main())
