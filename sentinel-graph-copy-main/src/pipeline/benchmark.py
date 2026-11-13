"""Leakage-safe classical baseline benchmark for SentinelGraph."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.pipeline.data_pipeline import PROJECT_ROOT, load_config, resolve_path


def set_deterministic_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)


def _load_split(split_dir: Path, feature_count: int) -> dict[str, np.ndarray]:
    files = sorted(split_dir.glob("*.npz"))
    if not files:
        raise FileNotFoundError(f"No sequence files found in split directory: {split_dir}")

    all_x: list[np.ndarray] = []
    all_y: list[np.ndarray] = []
    all_last: list[np.ndarray] = []
    all_intensity: list[np.ndarray] = []
    day_names: list[str] = []

    for path in files:
        with np.load(path, allow_pickle=False) as data:
            required = {"X", "last_attack"}
            missing = required - set(data.files)
            if "y_attack_h1" not in data.files and "y_attack" not in data.files:
                missing.add("y_attack_h1 (or legacy y_attack)")
            if missing:
                raise ValueError(f"{path} is missing required arrays: {sorted(missing)}")
            X = np.asarray(data["X"], dtype=np.float32)
            y_key = "y_attack_h1" if "y_attack_h1" in data.files else "y_attack"
            y = np.asarray(data[y_key], dtype=np.int8)
            last = np.asarray(data["last_attack"], dtype=np.int8)
            intensity_key = "y_intensity_h1" if "y_intensity_h1" in data.files else "y_intensity"
            intensity = (
                np.asarray(data[intensity_key], dtype=np.float32)
                if intensity_key in data.files
                else np.full(len(y), np.nan, dtype=np.float32)
            )

        if X.ndim != 3 or X.shape[1] < 1 or X.shape[2] != feature_count:
            raise ValueError(f"{path}: expected X with shape (N, T, {feature_count}), got {X.shape}")
        if not (len(X) == len(y) == len(last) == len(intensity)):
            raise ValueError(f"{path}: sequence and target lengths do not match")
        if not np.isin(y, [0, 1]).all() or not np.isin(last, [0, 1]).all():
            raise ValueError(f"{path}: attack labels must be binary")

        all_x.append(X)
        all_y.append(y)
        all_last.append(last)
        all_intensity.append(intensity)
        day_names.append(path.name)

    return {
        "X": np.concatenate(all_x, axis=0),
        "y": np.concatenate(all_y, axis=0),
        "last_attack": np.concatenate(all_last, axis=0),
        "y_intensity": np.concatenate(all_intensity, axis=0),
        "days": np.asarray(day_names, dtype=str),
    }


def _safe_auc(metric_fn, y_true: np.ndarray, probability: np.ndarray) -> float | None:
    if len(np.unique(y_true)) < 2:
        return None
    try:
        return float(metric_fn(y_true, probability))
    except ValueError:
        return None


def classification_metrics(
    y_true: np.ndarray,
    probability: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, Any]:
    prediction = (probability >= threshold).astype(np.int8)
    tn, fp, fn, tp = confusion_matrix(y_true, prediction, labels=[0, 1]).ravel()
    negatives = int(tn + fp)
    return {
        "n_samples": int(len(y_true)),
        "positive_samples": int(np.sum(y_true == 1)),
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_true, prediction)),
        "precision": float(precision_score(y_true, prediction, zero_division=0)),
        "recall": float(recall_score(y_true, prediction, zero_division=0)),
        "f1": float(f1_score(y_true, prediction, zero_division=0)),
        "pr_auc": _safe_auc(average_precision_score, y_true, probability),
        "roc_auc": _safe_auc(roc_auc_score, y_true, probability),
        "fpr": float(fp / negatives) if negatives else None,
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def _flatten(X: np.ndarray) -> np.ndarray:
    flattened = np.asarray(X, dtype=np.float32).reshape(len(X), -1)
    flattened[~np.isfinite(flattened)] = np.nan
    return flattened


def run_benchmark(config: dict[str, Any], root: Path = PROJECT_ROOT) -> dict[str, Any]:
    dataset = config["dataset"]
    split_root = resolve_path(dataset["splits_dir"], root)
    feature_count = len(config["features"]["names"])
    seed = int(config["project"]["random_seed"])
    threshold = float(config["benchmark"].get("threshold", 0.5))
    set_deterministic_seed(seed)

    splits = {name: _load_split(split_root / name, feature_count) for name in ("train", "val", "test")}
    train, val, test = (splits[name] for name in ("train", "val", "test"))
    if len(np.unique(train["y"])) < 2:
        raise ValueError("Training split must contain both benign and attack labels")

    X_train = _flatten(train["X"])
    X_val = _flatten(val["X"])
    X_test = _flatten(test["X"])
    y_train, y_val, y_test = train["y"], val["y"], test["y"]

    imputer = SimpleImputer(strategy="median", keep_empty_features=True)
    X_train_imp = imputer.fit_transform(X_train)
    X_val_imp = imputer.transform(X_val)
    X_test_imp = imputer.transform(X_test)

    # The scaler is fitted only to the training partition. It is used by
    # Logistic Regression; tree models receive imputed but unscaled features.
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_imp)
    X_val_scaled = scaler.transform(X_val_imp)
    X_test_scaled = scaler.transform(X_test_imp)

    benchmark_cfg = config["benchmark"]
    models: dict[str, tuple[Any, np.ndarray, np.ndarray]] = {}

    majority = DummyClassifier(strategy="most_frequent")
    majority.fit(X_train_imp, y_train)
    models["majority"] = (
        majority,
        majority.predict_proba(X_val_imp)[:, 1],
        majority.predict_proba(X_test_imp)[:, 1],
    )

    logistic_cfg = benchmark_cfg.get("logistic_regression", {})
    logistic = LogisticRegression(
        max_iter=int(logistic_cfg.get("max_iter", 2000)),
        class_weight=logistic_cfg.get("class_weight", "balanced"),
        random_state=seed,
    )
    logistic.fit(X_train_scaled, y_train)
    models["logistic_regression"] = (
        {"imputer": imputer, "scaler": scaler, "model": logistic},
        logistic.predict_proba(X_val_scaled)[:, 1],
        logistic.predict_proba(X_test_scaled)[:, 1],
    )

    rf_cfg = benchmark_cfg.get("random_forest", {})
    random_forest = RandomForestClassifier(
        n_estimators=int(rf_cfg.get("n_estimators", 300)),
        max_depth=rf_cfg.get("max_depth", 12),
        class_weight=rf_cfg.get("class_weight", "balanced_subsample"),
        random_state=seed,
        n_jobs=1,
    )
    random_forest.fit(X_train_imp, y_train)
    models["random_forest"] = (
        {"imputer": imputer, "model": random_forest},
        random_forest.predict_proba(X_val_imp)[:, 1],
        random_forest.predict_proba(X_test_imp)[:, 1],
    )

    # XGBoost is part of the benchmark where the optional package is present.
    try:
        from xgboost import XGBClassifier

        xgb_cfg = benchmark_cfg.get("xgboost", {})
        positives = max(1, int(np.sum(y_train == 1)))
        negatives = max(1, int(np.sum(y_train == 0)))
        xgboost_model = XGBClassifier(
            n_estimators=int(xgb_cfg.get("n_estimators", 300)),
            max_depth=int(xgb_cfg.get("max_depth", 6)),
            learning_rate=float(xgb_cfg.get("learning_rate", 0.05)),
            subsample=float(xgb_cfg.get("subsample", 0.8)),
            colsample_bytree=float(xgb_cfg.get("colsample_bytree", 0.8)),
            objective="binary:logistic",
            eval_metric="logloss",
            scale_pos_weight=negatives / positives,
            random_state=seed,
            n_jobs=1,
            tree_method="hist",
        )
        xgboost_model.fit(X_train_imp, y_train)
        models["xgboost"] = (
            {"imputer": imputer, "model": xgboost_model},
            xgboost_model.predict_proba(X_val_imp)[:, 1],
            xgboost_model.predict_proba(X_test_imp)[:, 1],
        )
    except ImportError:
        print("[benchmark] XGBoost not installed; skipping optional XGBoost baseline")

    results: list[dict[str, Any]] = []
    model_dir = root / "models" / "m1_baselines"
    model_dir.mkdir(parents=True, exist_ok=True)
    for model_name, (model_object, val_probability, test_probability) in models.items():
        if model_name == "majority":
            # The model artifact includes its fitted classifier and training-only imputer.
            model_object = {"imputer": imputer, "model": model_object}
        if model_name != "majority":
            joblib.dump(model_object, model_dir / f"{model_name}.joblib")
        else:
            joblib.dump(model_object, model_dir / "majority.joblib")

        for split_name, y_true, probability in (
            ("validation", y_val, val_probability),
            ("test", y_test, test_probability),
        ):
            metrics = classification_metrics(y_true, probability, threshold)
            results.append({"model": model_name, "split": split_name, **metrics})

    # Persistence is a model-free reference: repeat the final observed label.
    for split_name, data in (("validation", val), ("test", test)):
        results.append({
            "model": "persistence",
            "split": split_name,
            **classification_metrics(data["y"], data["last_attack"].astype(np.float32), threshold),
        })

    results_df = pd.DataFrame(results)
    report_dir = root / "reports"
    report_dir.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(report_dir / "milestone_1_baseline_metrics.csv", index=False)

    summary = {
        "project": config["project"]["name"],
        "seed": seed,
        "threshold": threshold,
        "input_shape": [int(train["X"].shape[1]), int(train["X"].shape[2])],
        "flattened_features": int(X_train.shape[1]),
        "preprocessing_fit_split": "train_only",
        "split_samples": {
            name: {
                "samples": int(len(data["y"])),
                "benign": int(np.sum(data["y"] == 0)),
                "attack": int(np.sum(data["y"] == 1)),
                "days": [str(value) for value in data["days"]],
            }
            for name, data in splits.items()
        },
        "metrics": results,
        "test_set_used_for_threshold_selection": False,
        "models": sorted(models.keys()) + ["persistence"],
    }
    (model_dir / "benchmark_metadata.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (report_dir / "milestone_1_baseline_results.md").write_text(
        _render_markdown(summary), encoding="utf-8"
    )
    return summary


def _render_markdown(summary: dict[str, Any]) -> str:
    lines = [
        "# Milestone 1 — Baseline Benchmark",
        "",
        f"- Random seed: `{summary['seed']}`",
        f"- Input tensor: `{summary['input_shape']}`",
        f"- Flattened input dimensions: `{summary['flattened_features']}`",
        f"- Imputer/scaler fit partition: **{summary['preprocessing_fit_split']}**",
        f"- Fixed decision threshold: `{summary['threshold']}`",
        "- Test threshold tuning: **not performed**",
        "",
        "## Split composition",
        "",
        "| Split | Samples | Benign | Attack | Days |",
        "|---|---:|---:|---:|---|",
    ]
    for split, data in summary["split_samples"].items():
        lines.append(
            f"| {split} | {data['samples']} | {data['benign']} | {data['attack']} | "
            f"{', '.join(Path(day).stem for day in data['days'])} |"
        )
    lines.extend([
        "",
        "## Metrics",
        "",
        "| Model | Split | Samples | Precision | Recall | F1 | PR-AUC | ROC-AUC | FPR | FP | TP |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for row in summary["metrics"]:
        def fmt(value: Any) -> str:
            return "N/A" if value is None else f"{value:.4f}" if isinstance(value, float) else str(value)
        lines.append(
            f"| {row['model']} | {row['split']} | {row['n_samples']} | "
            f"{fmt(row['precision'])} | {fmt(row['recall'])} | {fmt(row['f1'])} | "
            f"{fmt(row['pr_auc'])} | {fmt(row['roc_auc'])} | {fmt(row['fpr'])} | "
            f"{row['fp']} | {row['tp']} |"
        )
    lines.extend([
        "",
        "## Methodological notes",
        "",
        "1. The day-level train/validation/test split is defined in `config/pipeline.yaml`.",
        "2. Samples are constructed within each source day; no sequence crosses a day boundary.",
        "3. Missing feature values are imputed using medians fitted on training data only.",
        "4. StandardScaler is fitted on the imputed training data only and used for Logistic Regression.",
        "5. All reported classifier operating points use the predeclared threshold of 0.50.",
        "6. The validation split is reported separately; no threshold is selected on the test set.",
        "7. Persistence predicts the next label by repeating the final observed attack state.",
        "",
        "These results are generated by the current canonical pipeline and should replace historical tables only after the full dataset run has completed successfully.",
        "",
    ])
    return "\n".join(lines)
