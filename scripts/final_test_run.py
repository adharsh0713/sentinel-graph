"""Final test run, predeclared in ADR-0074. Reporting only.

Scores the serving champion (sentinelnet-ens5-v1) exactly as
shipped on the three test days, plus validation-scored operating
thresholds. Nothing branches on the outcome. Refuses to overwrite
an existing report (run-once guard): an interruption before the
report is written reruns the identical run; after it exists, the
run is not repeated.
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import (average_precision_score, brier_score_loss,
                             f1_score, precision_score, recall_score,
                             roc_auc_score)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.benchmark_challengers import FEATURES  # noqa: E402
from scripts.benchmark_multiseed import alert_episodes  # noqa: E402
from scripts.programme_gru_host_own import (DAYS, HORIZON_SECONDS,  # noqa: E402
                                            ece, host_block, sequences,
                                            states_for)
from src.pipeline.host_packet_features import FEATURES as HOST_FEATURES  # noqa: E402
from src.pipeline.sentinelnet import SentinelNet  # noqa: E402

REPORT = ROOT / "reports/final_test_run.json"
CHAMPION_DIR = ROOT / "models/champion"
REGISTRY = ROOT / "models/registry.json"
RATES = (1, 5, 10)
BOOT_DRAWS = 10000
BOOT_SEED = 42


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_integrity() -> dict:
    """Registry/manifest hash gate (ADR-0074). Aborts on mismatch."""
    registry = json.loads(REGISTRY.read_text())
    if registry["champion_id"] != "sentinelnet-ens5-v1":
        raise RuntimeError(f"champion_id is {registry['champion_id']!r}")
    entry = next(e for e in registry["entries"]
                 if e["id"] == "sentinelnet-ens5-v1")
    hashes = {}
    for artifact in entry["artifacts"]:
        path = ROOT / artifact["path"]
        digest = sha256(path)
        if digest != artifact["sha256"]:
            raise RuntimeError(f"sha256 mismatch: {artifact['path']}")
        hashes[artifact["path"]] = digest
    manifest = json.loads((CHAMPION_DIR / "manifest.json").read_text())
    if manifest["version"] != "sentinelnet-ens5-v1":
        raise RuntimeError(f"manifest version {manifest['version']!r}")
    return {"manifest": manifest, "artifact_sha256": hashes}


def load_members(manifest: dict):
    members = []
    for member in manifest["members"]:
        ckpt = torch.load(CHAMPION_DIR / member["file"],
                          map_location="cpu", weights_only=True)
        model = SentinelNet(49, 24)
        model.load_state_dict(ckpt["state_dict"])
        model.eval()
        members.append(model)
    mean = np.asarray(manifest["feature_mean"], np.float32)
    std = np.asarray(manifest["feature_std"], np.float32)
    return members, mean, std


def score_windows(members, mean, std, X: np.ndarray) -> np.ndarray:
    """Serving math, batched: mean member sigmoid per horizon."""
    z = np.nan_to_num((X - mean) / std).astype(np.float32)
    probs = np.zeros((len(X), len(HORIZON_SECONDS)), np.float64)
    with torch.no_grad():
        for i in range(0, len(X), 1024):
            batch = torch.tensor(z[i:i + 1024])
            for model in members:
                logits, _ = model(batch)
                probs[i:i + 1024] += torch.sigmoid(logits).numpy()
    return probs / len(members)


def build_split(days: list[str]) -> dict:
    """Same construction as champion training/evaluation."""
    parts = []
    for day in days:
        states = states_for(day, 30)
        frame = states.copy()
        host, mask = host_block(day, states)
        for j, name in enumerate(HOST_FEATURES):
            frame[f"host_{name}"] = host[:, j]
        frame["host_coverage_mask"] = mask
        names = list(FEATURES) + [f"host_{n}" for n in HOST_FEATURES] \
            + ["host_coverage_mask"]
        seq = sequences(frame, names, 10, 30)
        seq["days"] = np.array([day] * len(seq["X"]))
        seq["mask_mean"] = float(mask.mean())
        parts.append(seq)
    out = {k: np.concatenate([p[k] for p in parts])
           for k in ("X", "y", "r", "onset", "last_attack", "days")}
    out["mask_mean_by_day"] = {d: p["mask_mean"]
                               for d, p in zip(days, parts)}
    return out


def metric_row(y: np.ndarray, p: np.ndarray, thr: float) -> dict:
    y = np.asarray(y).astype(int)
    pred = (p >= thr).astype(int)
    tn = int(((pred == 0) & (y == 0)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    both = len(np.unique(y)) > 1
    return {
        "threshold": float(thr),
        "n": int(len(y)),
        "prevalence": float(y.mean()) if len(y) else None,
        "f1": float(f1_score(y, pred, zero_division=0)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "fpr": float(fp / max(1, fp + tn)),
        "alarm_rate": float(pred.mean()) if len(y) else None,
        "roc_auc": float(roc_auc_score(y, p)) if both else None,
        "pr_auc": float(average_precision_score(y, p)) if both else None,
        "ece_10bin": float(ece(y, p)),
        "brier": float(brier_score_loss(y, p)),
    }


def operating_thresholds(val_scores: np.ndarray) -> dict:
    """1/5/10% validation alarm budgets, per horizon (ADR-0074)."""
    return {f"{sec}s": {f"alarm_{r}pct": float(
        np.quantile(val_scores[:, i], 1 - r / 100)) for r in RATES}
        for i, sec in enumerate(HORIZON_SECONDS)}


def day_bootstrap_ci(days: np.ndarray, stat_fn,
                     draws: int = BOOT_DRAWS, seed: int = BOOT_SEED):
    """Resample whole days with replacement; percentile 95% CI."""
    uniq = sorted(set(days.tolist()))
    index = {d: np.where(days == d)[0] for d in uniq}
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(draws):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([index[d] for d in pick])
        val = stat_fn(idx)
        if val is not None and np.isfinite(val):
            vals.append(val)
    return {"day_cluster_bootstrap_95ci": [
                float(np.quantile(vals, 0.025)),
                float(np.quantile(vals, 0.975))],
            "draws_used": len(vals), "days": uniq,
            "note": "3 test days only; coarse cluster count"}


def f1_at(y, p, thr):
    return float(f1_score(y, p >= thr, zero_division=0))


def main() -> None:
    if REPORT.exists():
        raise SystemExit(
            f"{REPORT} exists; final test run already done (ADR-0074 "
            "run-once guard). Not rerunning.")
    t0 = time.time()
    integrity = verify_integrity()
    manifest = integrity["manifest"]
    members, mean, std = load_members(manifest)
    serving_thr = {f"{sec}s": float(
        manifest["thresholds_by_horizon_seconds"][str(sec)])
        for sec in HORIZON_SECONDS}

    val = build_split(DAYS["val"])
    val_scores = score_windows(members, mean, std, val["X"])
    op_thr = operating_thresholds(val_scores)
    print("validation scored for operating thresholds", flush=True)

    test = build_split(DAYS["test"])
    p = score_windows(members, mean, std, test["X"])
    y, days, onset = test["y"], test["days"], test["onset"]
    print("test scored once:", len(y), "windows", flush=True)

    horizons = {}
    for i, sec in enumerate(HORIZON_SECONDS):
        key = f"{sec}s"
        horizons[key] = {
            "serving_threshold": metric_row(y[:, i], p[:, i],
                                            serving_thr[key]),
            "operating_curve": {
                f"alarm_{r}pct": metric_row(y[:, i], p[:, i],
                                            op_thr[key][f"alarm_{r}pct"])
                for r in RATES},
        }
    mean_keys = ("f1", "fpr", "roc_auc", "pr_auc", "ece_10bin", "brier")
    means = {k: float(np.mean([horizons[f"{s}s"]["serving_threshold"][k]
                               for s in HORIZON_SECONDS]))
             for k in mean_keys}

    per_day_h1 = {}
    for day in DAYS["test"]:
        m = days == day
        per_day_h1[day] = metric_row(y[m, 0], p[m, 0], serving_thr["30s"])
    quiet = float(np.mean([per_day_h1[d]["f1"]
                           for d in DAYS["test"][:2]]))

    thr1 = serving_thr["30s"]
    alert1 = p[:, 0] >= thr1
    episodes = false_episodes = 0
    for day in DAYS["test"]:
        m = days == day
        ep, fep = alert_episodes(alert1[m], y[m, 0])
        episodes += ep
        false_episodes += fep
    trajectory = {}
    for offset_sec in (-60, -30, 0, 30, 60, 120):
        vals = []
        for day in DAYS["test"]:
            idx = np.where(days == day)[0]
            for oi in np.where(onset[idx] == 1)[0]:
                j = oi + round(offset_sec / 30)
                if 0 <= j < len(idx):
                    vals.append(float(p[idx[j], 0]))
        trajectory[f"{offset_sec:+d}s"] = \
            float(np.mean(vals)) if vals else None
    onsets = {
        "total": int(onset.sum()),
        "caught_at_serving_threshold": int((alert1 & (onset == 1)).sum()),
        "onset_auc_h1": float(roc_auc_score(onset, p[:, 0]))
        if 0 < onset.sum() < len(onset) else None,
        "mean_risk_trajectory": trajectory,
        "caught_by_operating_rate": {
            f"alarm_{r}pct": int(
                ((p[:, 0] >= op_thr["30s"][f"alarm_{r}pct"])
                 & (onset == 1)).sum()) for r in RATES},
    }
    op_per_day = {
        f"alarm_{r}pct": {
            day: {"f1": f1_at(y[days == day, 0], p[days == day, 0],
                              op_thr["30s"][f"alarm_{r}pct"]),
                  "alarm_rate": float(
                      (p[days == day, 0]
                       >= op_thr["30s"][f"alarm_{r}pct"]).mean())}
            for day in DAYS["test"]} for r in RATES}

    cis = {
        "h1_f1_serving_threshold": day_bootstrap_ci(
            days, lambda idx: f1_at(y[idx, 0], p[idx, 0], thr1)),
        "h1_roc_auc": day_bootstrap_ci(
            days, lambda idx: float(roc_auc_score(y[idx, 0], p[idx, 0]))
            if len(np.unique(y[idx, 0])) > 1 else None),
    }
    for r in RATES:
        thr = op_thr["30s"][f"alarm_{r}pct"]
        cis[f"h1_f1_alarm_{r}pct"] = day_bootstrap_ci(
            days, lambda idx, t=thr: f1_at(y[idx, 0], p[idx, 0], t))

    persistence_pred = test["last_attack"].astype(int)
    report = {
        "adr": "0074 predeclared; results ADR-0075",
        "champion_id": "sentinelnet-ens5-v1",
        "artifact_sha256": integrity["artifact_sha256"],
        "serving_thresholds": serving_thr,
        "validation_operating_thresholds": op_thr,
        "test_days": DAYS["test"],
        "validation_days_for_operating_thresholds": DAYS["val"],
        "host_coverage_mask_mean_by_test_day":
            test["mask_mean_by_day"],
        "test_windows": int(len(y)),
        "horizons": horizons,
        "mean_over_horizons_serving_threshold": means,
        "per_day_h1_serving_threshold": per_day_h1,
        "quiet_day_h1_f1_mean_first_two_test_days": quiet,
        "onsets": onsets,
        "alert_episodes_h1": int(episodes),
        "false_alert_episodes_h1": int(false_episodes),
        "operating_curve_h1_per_day": op_per_day,
        "day_cluster_bootstrap": cis,
        "persistence_baseline_h1": {
            "f1": float(f1_score(y[:, 0], persistence_pred,
                                 zero_division=0)),
            "alarm_rate": float(persistence_pred.mean()),
        },
        "claims_locked": (
            "Sustained-risk forecasting; early warning not "
            "demonstrated; no generalisation claim beyond "
            "ADR-0069/0071/0073 bounds; champion unchanged, "
            "no promotion; nothing branches on this outcome."),
        "runtime_seconds": round(time.time() - t0, 1),
    }
    tmp = REPORT.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(report, indent=2))
    tmp.rename(REPORT)
    print(json.dumps({"means": means, "per_day_h1_f1": {
        d: round(v["f1"], 4) for d, v in per_day_h1.items()},
        "quiet": round(quiet, 4), "onsets": onsets["total"],
        "caught": onsets["caught_at_serving_threshold"],
        "episodes": episodes}, indent=2))
    print("wrote", REPORT)


if __name__ == "__main__":
    main()
