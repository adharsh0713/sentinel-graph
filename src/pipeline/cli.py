"""Command-line entry point for the canonical SentinelGraph data workflow."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from src.pipeline.benchmark import run_benchmark
from src.pipeline.data_pipeline import PROJECT_ROOT, load_config, resolve_path, run_build


def command_inventory(config: dict, root: Path) -> int:
    raw_dir = resolve_path(config["dataset"]["raw_dir"], root)
    expected = config["dataset"]["expected_files"]
    print(f"Dataset: {config['dataset']['name']}")
    print(f"Raw directory: {raw_dir}")
    print("\nExpected source files:")
    missing = []
    for name in expected:
        path = raw_dir / name
        status = f"{path.stat().st_size / (1024**2):.1f} MiB" if path.is_file() else "MISSING"
        print(f"  {'OK     ' if path.is_file() else 'MISSING'}  {name}  {status}")
        if not path.is_file():
            missing.append(name)
    print(f"\nAvailable: {len(expected) - len(missing)}/{len(expected)}")
    if missing:
        print("The build command requires all eight configured source files.")
        return 2
    return 0


def command_audit(config: dict, root: Path) -> int:
    dataset = config["dataset"]
    sequence_root = resolve_path(dataset["sequences_dir"], root)
    split_root = resolve_path(dataset["splits_dir"], root)
    expected_stems = {Path(name).stem for name in dataset["expected_files"]}
    sequence_stems = {path.stem for path in sequence_root.glob("*.npz")}
    errors = []
    if sequence_stems != expected_stems:
        errors.append(
            f"Sequence day coverage mismatch; missing={sorted(expected_stems - sequence_stems)}, "
            f"unexpected={sorted(sequence_stems - expected_stems)}"
        )

    assigned: list[str] = []
    summary_rows = []
    for split in ("train", "val", "test"):
        files = sorted((split_root / split).glob("*.npz"))
        for path in files:
            assigned.append(path.stem)
            with __import__("numpy").load(path, allow_pickle=False) as arrays:
                n = len(arrays["X"])
                y_key = "y_attack_h1" if "y_attack_h1" in arrays.files else "y_attack"
                y = arrays[y_key]
                summary_rows.append({
                    "split": split,
                    "day": path.stem,
                    "sequences": n,
                    "benign_targets": int((y == 0).sum()),
                    "attack_targets": int((y == 1).sum()),
                })
    if len(assigned) != len(set(assigned)):
        errors.append("A source day appears more than once across splits")
    if set(assigned) != expected_stems:
        errors.append(
            f"Split coverage mismatch; missing={sorted(expected_stems - set(assigned))}, "
            f"unexpected={sorted(set(assigned) - expected_stems)}"
        )

    summary = pd.DataFrame(summary_rows)
    if not summary.empty:
        print(summary.to_string(index=False))
    if errors:
        print("\nAUDIT FAILED")
        for error in errors:
            print(f"- {error}")
        return 1
    manifest = root / "artifacts" / "pipeline_manifest.json"
    if not manifest.is_file():
        print("\nAUDIT FAILED: artifacts/pipeline_manifest.json is missing")
        return 1
    print("\nAUDIT PASSED: all days are present and assigned to one split exactly once.")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Build and audit the reproducible SentinelGraph flow-level dataset pipeline."
    )
    parser.add_argument(
        "command",
        choices=("inventory", "build", "audit", "benchmark"),
        help="inventory raw data, build artifacts, audit split integrity, or train baselines",
    )
    parser.add_argument(
        "--config",
        default="config/pipeline.yaml",
        help="YAML configuration path (default: config/pipeline.yaml)",
    )
    parser.add_argument(
        "--root",
        default=str(PROJECT_ROOT),
        help="Project root (default: repository root)",
    )
    args = parser.parse_args()
    root = Path(args.root).resolve()
    config_path = Path(args.config)
    if not config_path.is_absolute():
        config_path = root / config_path
    config = load_config(config_path)

    if args.command == "inventory":
        return command_inventory(config, root)
    if args.command == "build":
        manifest = run_build(config, root)
        print(json.dumps({
            "status": "built",
            "days": len(manifest["day_summaries"]),
            "sequences": sum(row["sequences"] for row in manifest["day_summaries"]),
            "manifest": str(root / "artifacts" / "pipeline_manifest.json"),
        }, indent=2))
        return 0
    if args.command == "audit":
        return command_audit(config, root)
    if args.command == "benchmark":
        result = run_benchmark(config, root)
        print(json.dumps({
            "status": "benchmarked",
            "models": result["models"],
            "metrics": str(root / "reports" / "milestone_1_baseline_metrics.csv"),
        }, indent=2))
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
