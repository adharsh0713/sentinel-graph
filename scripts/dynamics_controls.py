"""Dynamics controls evaluation (ADR-0054 section 1, predeclared).

On identical test windows, compact 23-dim standardised state, steps
1/2/4/10, transition subset = mean |actual compact change from last
observed| > validation tau_s (ADR-0044):

- world model v4 ensemble rollout (cached checkpoints
  models/world_model_v4/seed_*.pt, 5 seeds, deterministic prior-mean
  rollout) and v5 shrunk rollout (v4 dynamics, per-step shrinkage
  alphas from reports/world_model_v5.json, validation-chosen);
- controls: persistence, damped persistence (validation k, existing),
  training-mean constant, time-of-day average, linear autoregression
  (ridge).

Choices fixed before running any control on test (ADR-0054):
- time-of-day bin width 30 minutes (48 bins); predictor is the train
  mean compact state of train windows whose target step falls in the
  same bin as the test target step; bins empty in train fall back to
  the training-mean constant (zero in standardised space).
- ridge alpha = 1.0 fixed a priori (not validation- or test-chosen);
  one model per step, fit on train windows only, input = last
  observed compact state + intercept (intercept unpenalised).
- training-mean constant is the zero vector: standardisation uses
  train mean/std only (scripts/world_model_v3.py prepare()), so the
  train mean is exactly 0 in standardised coordinates. This matches
  dynamics_report's train-mean baseline.

Nothing is fit or chosen on test. Taus and damped k are recomputed
with the existing validation-only functions and checked against the
v4/v5 reports; v4/v5 transition/overall MAE are checked against the
reports as a reproduction sanity check.

Writes reports/dynamics_controls.json. Foreground only; no promotion.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

STEPS = (1, 2, 4, 10)
HIST, FUT = 10, 10
TOD_BIN_MINUTES = 30  # fixed a priori (ADR-0054)
RIDGE_ALPHA = 1.0     # fixed a priori (ADR-0054)
CONTROL_NAMES = ("persistence", "damped_persistence", "train_mean",
                 "time_of_day_average", "linear_autoregression_ridge")
MODEL_NAMES = ("world_model_v4", "world_model_v5_shrunk")


# ------------------------------------------------------------ pure helpers --
def mae(pred: np.ndarray, actual: np.ndarray,
        mask: np.ndarray | None = None) -> float:
    """Mean absolute error over windows (masked) and dims."""
    err = np.abs(pred - actual).mean(1)
    return float(err[mask].mean()) if mask is not None else float(err.mean())


def ridge_fit(x: np.ndarray, y: np.ndarray,
              alpha: float = RIDGE_ALPHA) -> np.ndarray:
    """Ridge regression with unpenalised intercept.

    x: (N, D) inputs, y: (N, D) targets. Returns weights (D+1, D)
    where row 0 is the intercept. Closed form.
    """
    n, d = x.shape
    xa = np.concatenate([np.ones((n, 1)), x], 1)
    penalty = alpha * np.eye(d + 1)
    penalty[0, 0] = 0.0  # intercept unpenalised
    return np.linalg.solve(xa.T @ xa + penalty, xa.T @ y)


def ridge_predict(weights: np.ndarray, x: np.ndarray) -> np.ndarray:
    xa = np.concatenate([np.ones((len(x), 1)), x], 1)
    return xa @ weights


def tod_bin(minutes_of_day: np.ndarray,
            bin_minutes: int = TOD_BIN_MINUTES) -> np.ndarray:
    """Time-of-day bin index from minutes since midnight."""
    return (np.asarray(minutes_of_day) // bin_minutes).astype(int)


def tod_means(targets: np.ndarray, bins: np.ndarray,
              n_bins: int) -> tuple[np.ndarray, np.ndarray]:
    """Per-bin mean of targets; empty bins fall back to zero vector
    (training-mean constant in standardised space).

    Returns (means (n_bins, D), counts (n_bins,)).
    """
    means = np.zeros((n_bins, targets.shape[1]))
    counts = np.zeros(n_bins, dtype=int)
    for b in range(n_bins):
        sel = bins == b
        counts[b] = int(sel.sum())
        if counts[b]:
            means[b] = targets[sel].mean(0)
    return means, counts


def subset_maes(predictions: dict[str, np.ndarray], actual: np.ndarray,
                last: np.ndarray, tau: float) -> dict:
    """Overall / transition / quiet MAE per predictor for one step.

    predictions: name -> (N, D) predicted compact state at this step.
    Transition: mean |actual - last| over dims > tau. Quiet: complement.
    """
    delta = np.abs(actual - last).mean(1)
    trans = delta > tau
    quiet = ~trans
    out = {"n": int(len(actual)), "transition_n": int(trans.sum()),
           "quiet_n": int(quiet.sum()), "tau": float(tau),
           "predictors": {}}
    for name, pred in predictions.items():
        out["predictors"][name] = {
            "overall_mae": mae(pred, actual),
            "transition_mae": mae(pred, actual, trans),
            "quiet_mae": mae(pred, actual, quiet),
        }
    return out


def verdict(per_step: dict) -> dict:
    """ADR-0054 rule: full claim only if v4/v5 beat ALL controls at
    steps 1/2/4 on the transition subset. Reported per model and
    combined (both models must pass for the combined full claim).
    """
    out = {}
    for model in MODEL_NAMES:
        losses = []
        for step in (1, 2, 4):
            preds = per_step[f"step_{step}"]["predictors"]
            for control in CONTROL_NAMES:
                if not preds[model]["transition_mae"] < \
                        preds[control]["transition_mae"]:
                    losses.append({
                        "step": step, "control": control,
                        "model_transition_mae":
                            preds[model]["transition_mae"],
                        "control_transition_mae":
                            preds[control]["transition_mae"]})
        out[model] = {"beats_all_controls_steps_1_2_4": not losses,
                      "losses": losses}
    out["combined_full_claim"] = all(
        out[m]["beats_all_controls_steps_1_2_4"] for m in MODEL_NAMES)
    return out


# ------------------------------------------------------------------- data --
def window_target_minutes(split: str) -> dict[int, np.ndarray]:
    """Minutes-of-day of each window's target state, per step.

    Reconstructs the window order of scripts/world_model_v3.py
    split_windows(): per day in prog.DAYS[split] order, windows start
    at state 0..n-1 (n = len(day) - HIST - FUT + 1); the target of
    step s is state start + HIST - 1 + s. Timestamps come from the
    same 30s state frames the features were built from
    (prog.states_for(day, 30), as in world_model_v2.day_arrays()).
    """
    import scripts.programme_gru_host_own as prog

    per_step: dict[int, list[np.ndarray]] = {s: [] for s in STEPS}
    for day in prog.DAYS[split]:
        states = prog.states_for(day, 30)
        ts = states["timestamp"]
        minutes = (ts.dt.hour * 60 + ts.dt.minute).to_numpy(dtype=float)
        n = len(states) - (HIST + FUT) + 1
        starts = np.arange(n)
        for step in STEPS:
            per_step[step].append(minutes[starts + HIST - 1 + step])
    return {s: np.concatenate(v) for s, v in per_step.items()}


def v4_ensemble_rollout(splits, mean, std) -> np.ndarray:
    """Mean predicted compact states (N_test, 10, 23) over 5 seeds."""
    import torch

    import scripts.programme_gru_host_own as prog
    from src.pipeline.world_model_v4 import WorldModelV4

    x = torch.tensor(
        np.nan_to_num((splits["test"]["seq"] - mean) / std),
        dtype=torch.float32)
    preds = []
    for seed in prog.SEEDS:
        model = WorldModelV4()
        model.load_state_dict(torch.load(
            ROOT / f"models/world_model_v4/seed_{seed}.pt",
            map_location="cpu", weights_only=True))
        model.eval()
        with torch.no_grad():
            preds.append(torch.cat([
                model.forecast(x[i:i + 512, :HIST])["predicted_states"]
                for i in range(0, len(x), 512)]).numpy())
        print(f"v4 seed {seed} rollout done", flush=True)
    return np.mean(preds, 0)


def main() -> None:
    t0 = time.time()
    from scripts.world_model_v3 import (
        COMPACT_NAMES, damped_k, prepare, transition_taus)
    from src.pipeline.world_model_v3 import COMPACT_IDX as COMPACT_IDX_V3
    from src.pipeline.world_model_v4 import COMPACT_IDX

    splits, mean, std, _pos_weight = prepare()
    for s, d in splits.items():
        print(s, d["seq"].shape, flush=True)
    taus = transition_taus(splits, mean, std)
    dk = damped_k(splits, mean, std, taus)
    print("taus", {k: round(taus[k], 4) for k in STEPS}, "damped_k", dk,
          flush=True)

    v4_report = json.loads((ROOT / "reports/world_model_v4.json").read_text())
    v5_report = json.loads((ROOT / "reports/world_model_v5.json").read_text())
    alphas = {int(k): float(v) for k, v in
              v5_report["shrinkage_alphas_validation"].items()}

    def compact(split: str, pos) -> np.ndarray:
        seq = splits[split]["seq"]
        sub = seq[:, pos, :48] if isinstance(pos, slice) else seq[:, pos, :48]
        return np.nan_to_num((sub - mean[:48]) / std[:48])[:, :, list(COMPACT_IDX)] \
            if sub.ndim == 3 else \
            np.nan_to_num((sub - mean[:48]) / std[:48])[:, list(COMPACT_IDX)]

    train_last = compact("train", HIST - 1)
    test_last = compact("test", HIST - 1)
    test_actual = compact("test", slice(HIST, HIST + FUT))  # (N,10,23)

    train_minutes = window_target_minutes("train")
    test_minutes = window_target_minutes("test")
    assert len(test_minutes[1]) == len(test_actual), \
        (len(test_minutes[1]), len(test_actual))
    assert len(train_minutes[1]) == len(train_last)
    n_bins = 24 * 60 // TOD_BIN_MINUTES

    predicted_v4 = v4_ensemble_rollout(splits, mean, std)  # (N,10,23)
    alpha_vec = np.array([alphas[s] for s in range(1, FUT + 1)])
    predicted_v5 = test_last[:, None, :] + alpha_vec[None, :, None] * (
        predicted_v4 - test_last[:, None, :])

    per_step = {}
    tod_info = {}
    for step in STEPS:
        i = step - 1
        actual = test_actual[:, i]
        train_target = compact("train", HIST - 1 + step)

        # Time-of-day average: train windows only, 30-min bins.
        means, counts = tod_means(
            train_target, tod_bin(train_minutes[step]), n_bins)
        test_bins = tod_bin(test_minutes[step])
        tod_pred = means[test_bins]
        tod_info[f"step_{step}"] = {
            "train_bin_counts": counts.tolist(),
            "empty_train_bins": [int(b) for b in range(n_bins)
                                 if counts[b] == 0],
            "test_windows_in_empty_train_bins":
                int((counts[test_bins] == 0).sum()),
        }

        # Linear autoregression ridge: train windows only, alpha a priori.
        weights = ridge_fit(train_last, train_target, RIDGE_ALPHA)
        ridge_pred = ridge_predict(weights, test_last)

        predictions = {
            "world_model_v4": predicted_v4[:, i],
            "world_model_v5_shrunk": predicted_v5[:, i],
            "persistence": test_last,
            "damped_persistence": test_last + dk[step] * (0.0 - test_last),
            "train_mean": np.zeros_like(test_last),
            "time_of_day_average": tod_pred,
            "linear_autoregression_ridge": ridge_pred,
        }
        entry = subset_maes(predictions, actual, test_last, taus[step])
        # Quiet-step degradation vs persistence, exact percentages.
        pers_q = entry["predictors"]["persistence"]["quiet_mae"]
        for model in MODEL_NAMES:
            q = entry["predictors"][model]["quiet_mae"]
            entry["predictors"][model]["quiet_degradation_vs_persistence_pct"] \
                = 100.0 * (q - pers_q) / pers_q
        per_step[f"step_{step}"] = entry
        print(f"step {step}: " + " ".join(
            f"{k}={v['transition_mae']:.4f}"
            for k, v in entry["predictors"].items()), flush=True)

    # Reproduction check against the v4/v5 reports.
    repro = {}
    for label, rep, model in (("v4", v4_report, "world_model_v4"),
                              ("v5", v5_report, "world_model_v5_shrunk")):
        dyn = rep["dynamics_state_mae_test"]
        rows = {}
        for step in STEPS:
            e = dyn[f"step_{step}"]
            got = per_step[f"step_{step}"]["predictors"]
            rows[f"step_{step}"] = {
                "transition_n_report": e["transition_n"],
                "transition_n_recomputed":
                    per_step[f"step_{step}"]["transition_n"],
                "model_transition_mae_report":
                    e["transition_world_model_mae"],
                "model_transition_mae_recomputed":
                    got[model]["transition_mae"],
                "model_overall_mae_report": e["world_model_mae"],
                "model_overall_mae_recomputed": got[model]["overall_mae"],
                "persistence_transition_mae_report":
                    e["transition_persistence_mae"],
                "persistence_transition_mae_recomputed":
                    got["persistence"]["transition_mae"],
                "damped_transition_mae_report":
                    e["transition_damped_persistence_mae"],
                "damped_transition_mae_recomputed":
                    got["damped_persistence"]["transition_mae"],
                "train_mean_transition_mae_report":
                    e["transition_train_mean_mae"],
                "train_mean_transition_mae_recomputed":
                    got["train_mean"]["transition_mae"],
            }
        diffs = [abs(r[k.replace("_report", "_recomputed")] - r[k])
                 for r in rows.values() for k in r if k.endswith("_report")
                 and "transition_n" not in k]
        repro[label] = {"per_step": rows,
                        "max_abs_mae_diff_vs_report": max(diffs)}
    tau_diff = max(abs(taus[s] - v4_report["transition_taus_validation_q75"]
                       [str(s)]) for s in taus)
    dk_diff = max(abs(dk[s] - v4_report["damped_k_validation"][str(s)])
                  for s in dk)

    report = {
        "protocol": (
            "ADR-0054 section 1 predeclared dynamics controls. Identical "
            "test windows, compact 23-dim standardised state, steps "
            "1/2/4/10 (30/60/120/300s), transition subset = mean "
            "|actual compact change from last observed| > validation "
            "tau_s (ADR-0044). Controls fit on train only (damped k and "
            "taus validation, existing); nothing fit/chosen on test. "
            "No promotion."),
        "definitions": {
            "mae": "mean absolute error over windows in subset and 23 "
                   "compact dims, standardised space",
            "transition_subset": "mean |actual compact state at step s "
                                 "- last observed compact state| > tau_s",
            "quiet_subset": "complement of transition subset "
                            "(delta <= tau_s)",
            "world_model_v4": "ensemble mean rollout, 5 cached seed "
                              "checkpoints models/world_model_v4/, "
                              "deterministic prior-mean rollout",
            "world_model_v5_shrunk": "anchor + alpha_s * (v4 rollout - "
                                     "anchor), alpha_s validation-chosen "
                                     "from reports/world_model_v5.json",
            "persistence": "last observed compact state",
            "damped_persistence": "last + k_s * (train_mean - last), "
                                  "k_s validation-chosen (existing)",
            "train_mean": "constant zero vector (train mean in "
                          "standardised space; standardisation is "
                          "train-only)",
            "time_of_day_average": f"train mean compact state per "
                                   f"{TOD_BIN_MINUTES}-minute "
                                   f"time-of-day bin of the target step, "
                                   f"fit on train windows only; empty "
                                   f"train bins fall back to train-mean "
                                   f"constant",
            "linear_autoregression_ridge": f"ridge from last observed "
                                           f"compact state + intercept "
                                           f"(unpenalised) to compact "
                                           f"state at step s, one model "
                                           f"per step, fit on train "
                                           f"windows only, alpha="
                                           f"{RIDGE_ALPHA} fixed a priori",
        },
        "compact_state_features": COMPACT_NAMES,
        "compact_idx": list(COMPACT_IDX),
        "compact_idx_v3_equals_v4": list(COMPACT_IDX_V3) == list(COMPACT_IDX),
        "transition_taus_validation_q75": {str(k): v for k, v in taus.items()},
        "damped_k_validation": {str(k): v for k, v in dk.items()},
        "shrinkage_alphas_validation": {str(k): v for k, v in alphas.items()},
        "tod_bin_minutes": TOD_BIN_MINUTES,
        "ridge_alpha": RIDGE_ALPHA,
        "ridge_alpha_selection": "fixed a priori, not validation/test chosen",
        "split_window_counts": {s: int(len(d["seq"]))
                                for s, d in splits.items()},
        "per_step": per_step,
        "time_of_day_bin_info": tod_info,
        "reproduction_check": {
            **repro,
            "max_abs_tau_diff_vs_v4_report": tau_diff,
            "max_abs_damped_k_diff_vs_v4_report": dk_diff,
        },
        "verdict_adr0054": verdict(per_step),
        "code_verification": {
            "transition_taus": (
                "VERIFIED validation-only in code: "
                "scripts/world_model_v3.py transition_taus() lines "
                "89-98 reads only splits['val'] (line 91) and takes "
                "the 0.75 quantile per step; v4/v5 scripts import "
                "and reuse it (scripts/world_model_v4.py line 30, "
                "scripts/world_model_v5.py line 30). Recomputed taus "
                "match reports/world_model_v4.json (see "
                "reproduction_check)."),
            "damped_k": (
                "VERIFIED validation-only in code: "
                "scripts/world_model_v3.py damped_k() lines 101-117 "
                "reads only splits['val'] (line 103)."),
            "standardisation": (
                "Train-only: scripts/world_model_v3.py prepare() "
                "lines 76-86 computes mean/std from "
                "splits['train'] only (lines 81-82)."),
            "compact_state_selection": (
                "NOT independently verifiable from repo code. "
                "COMPACT_IDX is a hardcoded constant "
                "(src/pipeline/world_model_v3.py lines 23-27; "
                "identical tuple in src/pipeline/world_model_v4.py "
                "lines 25-29), so no split is read at runtime to "
                "select it; the comment and ADR-0044 state it was "
                "selected pre-training from train/validation "
                "statistics by predeclared criteria (step-1 "
                "persistence MAE >= 0.10, lag-1 autocorr >= 0.50, "
                "attack relevance >= 0.15) and ADR-0044 lists the "
                "same 23 feature names. No selection script "
                "computing those statistics exists in the repo, so "
                "the train/validation-only claim for the selection "
                "rests on ADR-0044 and the code comment, not on "
                "auditable selection code."),
            "shrinkage_alphas": (
                "Validation-chosen: scripts/world_model_v5.py lines "
                "252-258 computes alphas via shrink_alphas() on "
                "validation ensemble predictions only "
                "(src/pipeline/world_model_v5.py shrink_alphas() "
                "line 87); values taken from "
                "reports/world_model_v5.json here."),
        },
        "runtime_seconds": round(time.time() - t0, 1),
    }
    out = ROOT / "reports/dynamics_controls.json"
    out.write_text(json.dumps(report, indent=2))
    print("verdict", json.dumps(report["verdict_adr0054"], indent=1))
    print("reproduction max diffs",
          repro["v4"]["max_abs_mae_diff_vs_report"],
          repro["v5"]["max_abs_mae_diff_vs_report"],
          "tau", tau_diff, "dk", dk_diff)
    print("wrote reports/dynamics_controls.json", "runtime",
          report["runtime_seconds"], flush=True)


if __name__ == "__main__":
    main()
