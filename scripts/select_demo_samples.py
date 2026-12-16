"""Select defensible live-demo samples from SentinelGraph's held-out test sequences.

Run from the repository root after M1 build and M2 training:
    python SentinelGraph_Select_Demo_Samples.py

Creates best-separated true-negative / true-positive examples and, when present,
false-negative / false-positive examples, plus a JSON truth/prediction manifest.
"""
from __future__ import annotations

import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
import yaml

from src.pipeline.m2_inference import MultiHorizonLSTM, HORIZONS

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "multi_horizon" / "model.pt"
SEQUENCE_DIR = ROOT / "data" / "sequences_unified"
TEST_DAYS = [
    "Wednesday-28-02-2018",
    "Thursday-01-03-2018",
    "Friday-02-03-2018",
]


def main() -> None:
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"Missing trained checkpoint: {MODEL_PATH}")

    config = yaml.safe_load((ROOT / "config" / "pipeline.yaml").read_text(encoding="utf-8"))
    feature_names = config["features"]["names"]
    if len(feature_names) != 24:
        raise ValueError(f"Expected 24 canonical feature names, found {len(feature_names)}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(MODEL_PATH, map_location=device, weights_only=False)
    model = MultiHorizonLSTM(24, int(checkpoint["hidden_dim"])).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()

    mean = np.asarray(checkpoint["feature_mean"], dtype=np.float32)
    std = np.asarray(checkpoint["feature_std"], dtype=np.float32)
    std[std < 1e-6] = 1.0
    thresholds = {int(k): float(v) for k, v in checkpoint["thresholds"].items()}

    records: list[dict] = []
    for day in TEST_DAYS:
        npz_path = SEQUENCE_DIR / f"{day}_TrafficForML_CICFlowMeter.npz"
        if not npz_path.is_file():
            raise FileNotFoundError(f"Missing held-out sequence file: {npz_path}")
        with np.load(npz_path) as arrays:
            X = np.asarray(arrays["X"], dtype=np.float32)
            targets = {h: np.asarray(arrays[f"y_attack_h{h}"]).astype(np.int8) for h in HORIZONS}
            intensity_targets = {h: np.asarray(arrays[f"y_intensity_h{h}"]).astype(np.float32) for h in HORIZONS}

        if X.ndim != 3 or X.shape[1:] != (10, 24):
            raise ValueError(f"Unexpected X shape in {npz_path.name}: {X.shape}")
        if not np.isfinite(X).all():
            raise ValueError(f"Non-finite features in {npz_path.name}; repair data before sample export")

        normalized = np.nan_to_num((X - mean) / std, nan=0.0, posinf=0.0, neginf=0.0)
        all_probs, all_intensity = [], []
        with torch.no_grad():
            for start in range(0, len(X), 512):
                batch = torch.tensor(normalized[start:start + 512], dtype=torch.float32, device=device)
                logits, intensity = model(batch)
                all_probs.append(torch.sigmoid(logits).cpu().numpy())
                all_intensity.append(intensity.cpu().numpy())
        probabilities = np.concatenate(all_probs, axis=0)
        intensities = np.concatenate(all_intensity, axis=0)

        for i in range(len(X)):
            records.append({
                "day": day,
                "index": i,
                "sequence": X[i],
                "probabilities": {h: float(probabilities[i, j]) for j, h in enumerate(HORIZONS)},
                "intensity_predictions": {h: float(intensities[i, j]) for j, h in enumerate(HORIZONS)},
                "attack_truth": {h: int(targets[h][i]) for h in HORIZONS},
                "intensity_truth": {h: float(intensity_targets[h][i]) for h in HORIZONS},
            })

    h1_threshold = thresholds[1]
    for record in records:
        record["h1_predicted_positive"] = record["probabilities"][1] >= h1_threshold
        record["h1_true_positive_label"] = record["attack_truth"][1] == 1

    categories = {
        "dashboard_benign_true_negative.csv": [r for r in records if not r["h1_true_positive_label"] and not r["h1_predicted_positive"]],
        "dashboard_attack_true_positive.csv": [r for r in records if r["h1_true_positive_label"] and r["h1_predicted_positive"]],
        "dashboard_attack_false_negative.csv": [r for r in records if r["h1_true_positive_label"] and not r["h1_predicted_positive"]],
        "dashboard_benign_false_positive.csv": [r for r in records if not r["h1_true_positive_label"] and r["h1_predicted_positive"]],
    }

    # Select the strongest correctly classified example for each class, and
    # the most confident error for each error category to make limitations visible.
    selectors = {
        "dashboard_benign_true_negative.csv": lambda r: r["probabilities"][1],
        "dashboard_attack_true_positive.csv": lambda r: -r["probabilities"][1],
        "dashboard_attack_false_negative.csv": lambda r: r["probabilities"][1],
        "dashboard_benign_false_positive.csv": lambda r: -r["probabilities"][1],
    }

    manifest = {
        "selection_basis": "Held-out test set; selected using true 30-second target and the validation-selected 30-second threshold.",
        "thresholds": {f"{h * 30}s": thresholds[h] for h in HORIZONS},
        "samples": {},
    }

    (ROOT / "samples").mkdir(exist_ok=True)
    created = 0
    for filename, candidates in categories.items():
        if not candidates:
            print(f"SKIP {filename}: no matching test example")
            continue
        selected = sorted(candidates, key=selectors[filename])[0]
        np.savetxt(
            (ROOT / "samples") / filename,
            selected["sequence"],
            delimiter=",",
            header=",".join(feature_names),
            comments="",
            fmt="%.10g",
        )
        manifest["samples"][filename] = {
            "source_day": selected["day"],
            "sequence_index": selected["index"],
            "true_attack_label_by_horizon": {f"{h * 30}s": selected["attack_truth"][h] for h in HORIZONS},
            "predicted_risk_by_horizon": {f"{h * 30}s": selected["probabilities"][h] for h in HORIZONS},
            "threshold_by_horizon": {f"{h * 30}s": thresholds[h] for h in HORIZONS},
            "predicted_intensity_by_horizon": {f"{h * 30}s": selected["intensity_predictions"][h] for h in HORIZONS},
            "true_intensity_by_horizon": {f"{h * 30}s": selected["intensity_truth"][h] for h in HORIZONS},
            "classification_at_30s": "TP" if selected["h1_true_positive_label"] and selected["h1_predicted_positive"] else "TN" if not selected["h1_true_positive_label"] and not selected["h1_predicted_positive"] else "FN" if selected["h1_true_positive_label"] else "FP",
        }
        created += 1
        item = manifest["samples"][filename]
        print(f"\n{filename}")
        print(f"  Source: {item['source_day']} / sequence {item['sequence_index']}")
        print(f"  30s: truth={item['true_attack_label_by_horizon']['30s']}  risk={item['predicted_risk_by_horizon']['30s']:.4f}  threshold={thresholds[1]:.4f}  => {item['classification_at_30s']}")
        print(f"  60s/120s/300s risks: {[round(item['predicted_risk_by_horizon'][f'{h * 30}s'], 4) for h in HORIZONS[1:]]}")

    (ROOT / "samples" / "dashboard_demo_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    if created < 2:
        raise RuntimeError("Could not create both correctly classified demo classes. Inspect test labels, thresholds and model behavior.")
    print(f"\nCreated {created} sample(s) and samples/dashboard_demo_manifest.json")
    print("Use the TP and TN files for the main live demo. Use FN/FP files to discuss limitations when available.")


if __name__ == "__main__":
    main()
