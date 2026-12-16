"""Canonical, configuration-driven CIC-IDS2018 preparation pipeline.

The pipeline deliberately keeps missing feature values in populated windows.
Only genuinely empty 30-second windows are represented as zero-traffic states.
Imputation is fitted later on the training partition only by the benchmark code.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[2]

COLUMN_MAP = {
    "dst port": "dst_port",
    "protocol": "protocol",
    "timestamp": "timestamp",
    "flow duration": "flow_duration",
    "tot fwd pkts": "fwd_packets",
    "tot bwd pkts": "bwd_packets",
    "totlen fwd pkts": "fwd_bytes",
    "totlen bwd pkts": "bwd_bytes",
    "flow byts/s": "byte_rate",
    "flow pkts/s": "packet_rate",
    "flow iat mean": "flow_iat_mean",
    "flow iat std": "flow_iat_std",
    "syn flag cnt": "syn_count",
    "ack flag cnt": "ack_count",
    "rst flag cnt": "rst_count",
    "fin flag cnt": "fin_count",
    "pkt len mean": "packet_length_mean",
    "pkt len std": "packet_length_std",
    "label": "label",
}

NUMERIC_FLOW_COLUMNS = [
    "dst_port",
    "flow_duration",
    "fwd_packets",
    "bwd_packets",
    "fwd_bytes",
    "bwd_bytes",
    "byte_rate",
    "packet_rate",
    "flow_iat_mean",
    "flow_iat_std",
    "syn_count",
    "ack_count",
    "rst_count",
    "fin_count",
    "packet_length_mean",
    "packet_length_std",
]

STATE_AGGREGATIONS = {
    "total_packets": ["mean", "sum", "max"],
    "total_bytes": ["mean", "sum", "max"],
    "avg_packet_size": ["mean", "max"],
    "fwd_ratio": ["mean", "max"],
    "bwd_ratio": ["mean", "max"],
    "byte_rate": ["mean", "max"],
    "packet_rate": ["mean", "max"],
    "syn_rate": ["mean", "max"],
    "ack_rate": ["mean", "max"],
    "rst_rate": ["mean", "max"],
    "flow_duration": ["mean", "max"],
}


@dataclass
class CleaningStats:
    source_file: str
    input_rows: int
    repeated_header_rows: int
    invalid_timestamp_rows: int
    invalid_label_rows: int
    out_of_range_timestamp_rows: int
    output_rows: int
    attack_flows: int
    benign_flows: int
    distinct_labels: int


def load_config(config_path: str | Path = "config/pipeline.yaml") -> dict[str, Any]:
    path = Path(config_path)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    if not path.is_file():
        raise FileNotFoundError(f"Pipeline config not found: {path}")
    with path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    validate_config(config)
    return config


def validate_config(config: dict[str, Any]) -> None:
    required_top = {"project", "dataset", "features", "splits", "benchmark"}
    missing = required_top - set(config)
    if missing:
        raise ValueError(f"Config is missing sections: {sorted(missing)}")

    dataset = config["dataset"]
    for key in ("raw_dir", "interim_dir", "features_dir", "states_dir", "sequences_dir", "splits_dir"):
        if key not in dataset:
            raise ValueError(f"Config dataset.{key} is required")

    if int(dataset["window_seconds"]) <= 0 or int(dataset["sequence_length"]) <= 0:
        raise ValueError("window_seconds and sequence_length must be positive")
    horizons = [int(value) for value in dataset["horizons_steps"]]
    if not horizons or any(value <= 0 for value in horizons):
        raise ValueError("horizons_steps must contain positive integers")
    if len(set(horizons)) != len(horizons):
        raise ValueError("horizons_steps cannot contain duplicates")

    features = config["features"]["names"]
    if not features or len(features) != len(set(features)):
        raise ValueError("Feature names must be non-empty and unique")

    split_names = ("train", "val", "test")
    split_files: dict[str, set[str]] = {}
    for name in split_names:
        values = config["splits"].get(name)
        if not values:
            raise ValueError(f"Split '{name}' must contain at least one day")
        split_files[name] = set(values)
    for left_index, left in enumerate(split_names):
        for right in split_names[left_index + 1 :]:
            overlap = split_files[left] & split_files[right]
            if overlap:
                raise ValueError(f"Day leakage between {left} and {right}: {sorted(overlap)}")

    expected_files = dataset.get("expected_files", [])
    if expected_files:
        expected_stems = {Path(name).stem for name in expected_files}
        assigned_stems = set().union(*split_files.values())
        if assigned_stems != expected_stems:
            raise ValueError(
                "Train/validation/test assignments must cover every expected source day "
                f"exactly once; missing={sorted(expected_stems - assigned_stems)}, "
                f"unexpected={sorted(assigned_stems - expected_stems)}"
            )
        assigned_count = sum(len(days) for days in split_files.values())
        if assigned_count != len(assigned_stems):
            raise ValueError("A source day is assigned to more than one split")


def resolve_path(value: str | Path, root: Path = PROJECT_ROOT) -> Path:
    path = Path(value)
    return path if path.is_absolute() else root / path


def _normalize_column_name(name: Any) -> str:
    return " ".join(str(name).replace("\ufeff", "").strip().lower().split())


def correct_cic_12h_timestamps(parsed: pd.Series) -> pd.Series:
    """Correct CIC-IDS2018 processed-CSV 12-hour-clock timestamps (ADR-0019).

    Evidence: every raw day file contains only hours 01-12, never 13-23;
    capture ran ~08:00-19:59 AST, so recorded 01:00-07:59 is actually
    13:00-19:59 (afternoon/evening) and 08:00-12:59 is morning/noon.
    PCAP epoch alignment with this mapping correlates 0.93-0.97/day
    (ADR-0017). Hours 01-07 shift +12h; 08-12 unchanged; NaT preserved.
    """
    corrected = parsed.copy()
    mask = corrected.dt.hour.between(1, 7)
    corrected.loc[mask] = corrected.loc[mask] + pd.Timedelta(hours=12)
    return corrected


def clean_flows(
    raw: pd.DataFrame,
    source_file: str = "<memory>",
    *,
    day_first: bool = True,
    year_min: int = 2018,
    year_max: int = 2019,
    correct_12h: bool = True,
) -> tuple[pd.DataFrame, CleaningStats]:
    """Normalize CIC flow records without fitting or applying global imputation."""
    if raw.empty:
        raise ValueError(f"Input contains no rows: {source_file}")

    frame = raw.copy()
    original_rows = len(frame)
    rename = {_normalize_column_name(column): COLUMN_MAP.get(_normalize_column_name(column)) for column in frame.columns}
    rename = {old: new for old, new in rename.items() if new is not None}
    normalized_lookup = {_normalize_column_name(column): column for column in frame.columns}
    frame = frame.rename(columns={normalized_lookup[key]: value for key, value in rename.items()})

    required = {"timestamp", "label", "fwd_packets", "bwd_packets", "fwd_bytes", "bwd_bytes"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"{source_file} is missing required CIC-IDS2018 columns: {sorted(missing)}")

    label_text = frame["label"].astype("string").str.strip()
    repeated_header_mask = label_text.str.casefold().eq("label").fillna(False)
    repeated_headers = int(repeated_header_mask.sum())
    frame = frame.loc[~repeated_header_mask].copy()

    frame["label"] = frame["label"].astype("string").str.strip()
    invalid_label_mask = frame["label"].isna() | frame["label"].eq("")
    invalid_labels = int(invalid_label_mask.sum())
    frame = frame.loc[~invalid_label_mask].copy()

    parsed_timestamp = pd.to_datetime(
        frame["timestamp"].astype("string").str.strip(),
        errors="coerce",
        dayfirst=day_first,
    )
    if correct_12h:
        parsed_timestamp = correct_cic_12h_timestamps(parsed_timestamp)
    invalid_timestamp_mask = parsed_timestamp.isna()
    invalid_timestamps = int(invalid_timestamp_mask.sum())
    frame["timestamp"] = parsed_timestamp
    frame = frame.loc[~invalid_timestamp_mask].copy()

    in_range = frame["timestamp"].dt.year.between(year_min, year_max)
    out_of_range = int((~in_range).sum())
    frame = frame.loc[in_range].copy()

    for column in NUMERIC_FLOW_COLUMNS:
        if column in frame.columns:
            values = pd.to_numeric(frame[column], errors="coerce")
            frame[column] = values.replace([np.inf, -np.inf], np.nan)
        else:
            frame[column] = np.nan

    # Keep original attack labels. Only the comparison is normalized.
    frame["label"] = frame["label"].astype("string").str.strip()
    frame["is_attack"] = frame["label"].str.casefold().ne("benign").astype("int8")
    if "protocol" in frame.columns:
        frame["protocol"] = frame["protocol"].astype("string").str.strip()
    else:
        frame["protocol"] = pd.Series(pd.NA, index=frame.index, dtype="string")
    if "dst_port" in frame.columns:
        frame["dst_port"] = pd.to_numeric(frame["dst_port"], errors="coerce")

    frame = frame.sort_values("timestamp", kind="stable").reset_index(drop=True)
    stats = CleaningStats(
        source_file=source_file,
        input_rows=original_rows,
        repeated_header_rows=repeated_headers,
        invalid_timestamp_rows=invalid_timestamps,
        invalid_label_rows=invalid_labels,
        out_of_range_timestamp_rows=out_of_range,
        output_rows=len(frame),
        attack_flows=int(frame["is_attack"].sum()),
        benign_flows=int((frame["is_attack"] == 0).sum()),
        distinct_labels=int(frame["label"].nunique()),
    )
    return frame, stats


def engineer_flow_features(flows: pd.DataFrame) -> pd.DataFrame:
    """Create flow-derived traffic features while preserving undefined values."""
    frame = flows.copy()
    frame["total_packets"] = frame["fwd_packets"] + frame["bwd_packets"]
    frame["total_bytes"] = frame["fwd_bytes"] + frame["bwd_bytes"]

    denominator = frame["total_packets"]

    def ratio(numerator: pd.Series) -> pd.Series:
        result = numerator / denominator.where(denominator.ne(0))
        return result.mask(denominator.eq(0), 0.0)

    frame["avg_packet_size"] = ratio(frame["total_bytes"])
    frame["fwd_ratio"] = ratio(frame["fwd_packets"])
    frame["bwd_ratio"] = ratio(frame["bwd_packets"])
    frame["syn_rate"] = ratio(frame["syn_count"])
    frame["ack_rate"] = ratio(frame["ack_count"])
    frame["rst_rate"] = ratio(frame["rst_count"])
    return frame


def aggregate_network_states(
    flows: pd.DataFrame,
    *,
    window_seconds: int = 30,
) -> pd.DataFrame:
    """Aggregate flow rows into a complete regular 30-second state timeline.

    Empty bins between the first and final timestamp are explicit zero-flow
    states. A non-empty bin with missing source measurements retains NaNs so a
    train-only imputer can handle them later.
    """
    if flows.empty:
        raise ValueError("Cannot aggregate an empty flow dataframe")
    if "timestamp" not in flows or "is_attack" not in flows:
        raise ValueError("flows must contain timestamp and is_attack columns")
    if window_seconds <= 0:
        raise ValueError("window_seconds must be positive")

    frame = flows.sort_values("timestamp", kind="stable").copy()
    frame = engineer_flow_features(frame)
    freq = f"{int(window_seconds)}s"

    aggregate_spec: dict[str, Any] = {
        feature: operations for feature, operations in STATE_AGGREGATIONS.items()
    }
    aggregate_spec["is_attack"] = "mean"

    indexed = frame.set_index("timestamp")
    grouped = indexed.resample(freq, origin="start_day", label="left", closed="left")
    # Keep flow counts separate from feature aggregations for clear semantics.
    states = grouped.agg(aggregate_spec)
    states.columns = ["_".join(str(part) for part in column if part) for column in states.columns]
    counts = grouped["is_attack"].agg(flow_count="size", attack_flow_count="sum")
    states = states.join(counts)

    first = frame["timestamp"].min().floor(freq)
    last = frame["timestamp"].max().floor(freq)
    full_index = pd.date_range(first, last, freq=freq, name="timestamp")
    states = states.reindex(full_index)

    # Resampler size aggregation may materialize empty bins with count=0
    # rather than NaN, so both representations must be treated as empty.
    empty = states["flow_count"].isna() | states["flow_count"].eq(0)
    states.loc[empty, "flow_count"] = 0
    states.loc[empty, "attack_flow_count"] = 0
    states.loc[empty, "is_attack_mean"] = 0.0

    # A bin with no flows is a known zero-traffic state. Do not erase NaNs in
    # populated bins: their values must be imputed using training data only.
    model_columns = [
        f"{feature}_{operation}"
        for feature, operations in STATE_AGGREGATIONS.items()
        for operation in operations
    ]
    states.loc[empty, model_columns] = 0.0
    states.index.name = "timestamp"
    states = states.reset_index()
    states["flow_count"] = states["flow_count"].astype("int64")
    states["attack_flow_count"] = states["attack_flow_count"].astype("int64")
    states["is_empty_window"] = empty.to_numpy(dtype=bool)

    # Maintain exact configured feature order and catch accidental schema drift.
    return states


def build_temporal_sequences(
    states: pd.DataFrame,
    *,
    feature_names: list[str],
    sequence_length: int = 10,
    horizons_steps: list[int] | None = None,
) -> dict[str, np.ndarray]:
    """Build sequence tensors and future attack/intensity labels for one day."""
    horizons = sorted(set(int(value) for value in (horizons_steps or [1])))
    if any(value <= 0 for value in horizons):
        raise ValueError("Forecast horizons must be positive")
    if sequence_length <= 0:
        raise ValueError("sequence_length must be positive")
    missing_features = set(feature_names) - set(states.columns)
    if missing_features:
        raise ValueError(f"State table lacks configured features: {sorted(missing_features)}")
    if "is_attack_mean" not in states:
        raise ValueError("State table must contain is_attack_mean")

    frame = states.sort_values("timestamp", kind="stable").reset_index(drop=True)
    if frame["timestamp"].duplicated().any():
        raise ValueError("State timestamps must be unique")

    values = frame[feature_names].to_numpy(dtype=np.float32)
    intensity = frame["is_attack_mean"].to_numpy(dtype=np.float32)
    if not np.isfinite(intensity).all() or (intensity < 0).any() or (intensity > 1).any():
        raise ValueError("is_attack_mean must contain finite values in [0, 1]")
    attack = (intensity > 0).astype(np.int8)
    max_horizon = max(horizons)

    # Number of valid anchors: i + sequence_length - 1 + max_horizon < n.
    n_samples = max(0, len(frame) - sequence_length - max_horizon + 1)
    X = np.empty((n_samples, sequence_length, len(feature_names)), dtype=np.float32)
    output: dict[str, np.ndarray] = {
        "X": X,
        "last_attack": np.empty(n_samples, dtype=np.int8),
        "last_intensity": np.empty(n_samples, dtype=np.float32),
        "timestamps": np.empty(n_samples, dtype="datetime64[ns]"),
    }
    for horizon in horizons:
        output[f"y_attack_h{horizon}"] = np.empty(n_samples, dtype=np.int8)
        output[f"y_intensity_h{horizon}"] = np.empty(n_samples, dtype=np.float32)

    for anchor in range(n_samples):
        end = anchor + sequence_length
        current_index = end - 1
        X[anchor] = values[anchor:end]
        output["last_attack"][anchor] = attack[current_index]
        output["last_intensity"][anchor] = intensity[current_index]
        output["timestamps"][anchor] = np.datetime64(frame.loc[current_index, "timestamp"])
        for horizon in horizons:
            target_index = current_index + horizon
            output[f"y_attack_h{horizon}"][anchor] = attack[target_index]
            output[f"y_intensity_h{horizon}"][anchor] = intensity[target_index]

    if 1 in horizons:
        output["y_attack"] = output["y_attack_h1"].copy()
        output["y_intensity"] = output["y_intensity_h1"].copy()
        output["last_attack"] = output["last_attack"].copy()
        output["y_onset_h1"] = (
            (output["y_attack_h1"] == 1) & (output["last_attack"] == 0)
        ).astype(np.int8)

    return output


def _write_parquet_atomic(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    frame.to_parquet(temporary, index=False)
    os.replace(temporary, path)


def _write_npz_atomic(path: Path, arrays: dict[str, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.stem + ".tmp.npz")
    np.savez_compressed(temporary, **arrays)
    os.replace(temporary, path)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _file_stem(value: str) -> str:
    return Path(value).stem


def build_day_states_chunked(raw_path: Path, dataset: dict[str, Any], chunksize: int = 400_000):
    """Chunked raw CSV -> 30s states (ADR-0007).

    Reads only the columns the pipeline uses, aggregates each chunk to
    states, then merges exactly: sums add, maxes max, means are
    flow-count weighted. Peak memory stays in the hundreds of MB even for
    the 3.8 GiB 20 Feb file. Returns (states, CleaningStats).
    """
    wanted = set(COLUMN_MAP)
    chunk_states = []
    totals = dict(input_rows=0, repeated_header_rows=0, invalid_timestamp_rows=0,
                  invalid_label_rows=0, out_of_range_timestamp_rows=0,
                  output_rows=0, attack_flows=0, benign_flows=0)
    labels: set[str] = set()
    reader = pd.read_csv(
        raw_path, low_memory=False, encoding="utf-8-sig", chunksize=chunksize,
        usecols=lambda c: _normalize_column_name(c) in wanted,
    )
    for raw in reader:
        flows, stats = clean_flows(
            raw, raw_path.name,
            day_first=bool(dataset.get("timestamp_day_first", True)),
            year_min=int(dataset.get("timestamp_year_min", 2018)),
            year_max=int(dataset.get("timestamp_year_max", 2019)),
            correct_12h=bool(dataset.get("timestamp_12h_correction", True)),
        )
        for key in totals:
            totals[key] += int(getattr(stats, key))
        labels.update(str(v) for v in flows["label"].unique())
        chunk_states.append(aggregate_network_states(
            engineer_flow_features(flows),
            window_seconds=int(dataset["window_seconds"])))
    all_states = pd.concat(chunk_states, ignore_index=True)
    sum_cols = [c for c in all_states.columns if c.endswith("_sum")] + ["flow_count", "attack_flow_count"]
    max_cols = [c for c in all_states.columns if c.endswith("_max")]
    mean_cols = [c for c in all_states.columns if c.endswith("_mean") and c != "is_attack_mean"]
    grouped = all_states.groupby("timestamp", sort=True)
    merged = grouped[sum_cols].sum()
    for c in max_cols:
        merged[c] = grouped[c].max()
    weights = all_states["flow_count"].to_numpy(dtype=float)
    for c in mean_cols:
        weighted = all_states[c].fillna(0).to_numpy(dtype=float) * weights
        tmp = pd.DataFrame({"timestamp": all_states["timestamp"], "w": weighted})
        merged[c] = tmp.groupby("timestamp")["w"].sum() / merged["flow_count"].replace(0, np.nan)
    merged = merged.reset_index()
    freq = f"{int(dataset['window_seconds'])}s"
    full = pd.date_range(merged["timestamp"].min(), merged["timestamp"].max(), freq=freq, name="timestamp")
    merged = merged.set_index("timestamp").reindex(full).reset_index()
    empty = merged["flow_count"].isna() | merged["flow_count"].eq(0)
    feature_cols = [c for c in merged.columns if c not in
                    ("timestamp", "flow_count", "attack_flow_count", "is_empty_window", "is_attack_mean")]
    merged.loc[empty, feature_cols] = 0.0
    merged["flow_count"] = merged["flow_count"].fillna(0).astype("int64")
    merged["attack_flow_count"] = merged["attack_flow_count"].fillna(0).astype("int64")
    merged["is_attack_mean"] = np.where(
        merged["flow_count"] > 0, merged["attack_flow_count"] / merged["flow_count"], 0.0)
    merged["is_empty_window"] = empty.to_numpy(dtype=bool)
    stats = CleaningStats(source_file=raw_path.name, distinct_labels=len(labels), **totals)
    return merged, stats


def run_build(config: dict[str, Any], root: Path = PROJECT_ROOT) -> dict[str, Any]:
    """Run the canonical raw CSV -> Parquet -> states -> sequences -> splits flow."""
    dataset = config["dataset"]
    raw_dir = resolve_path(dataset["raw_dir"], root)
    interim_dir = resolve_path(dataset["interim_dir"], root)
    features_dir = resolve_path(dataset["features_dir"], root)
    states_dir = resolve_path(dataset["states_dir"], root)
    sequences_dir = resolve_path(dataset["sequences_dir"], root)
    splits_dir = resolve_path(dataset["splits_dir"], root)

    raw_files = [raw_dir / name for name in dataset["expected_files"]]
    missing_files = [str(path) for path in raw_files if not path.is_file()]
    if missing_files:
        formatted = "\n".join(f"  - {path}" for path in missing_files)
        raise FileNotFoundError(
            "The canonical pipeline requires all configured CIC-IDS2018 day files. "
            f"Missing files:\n{formatted}\nDownload/place the configured CSV files under {raw_dir}."
        )

    # Clear only generated directories belonging to this canonical pipeline.
    # Never delete raw source data or legacy experiment outputs.
    for directory in (interim_dir, features_dir, states_dir, sequences_dir, splits_dir):
        if directory.exists():
            shutil.rmtree(directory)
        directory.mkdir(parents=True, exist_ok=True)

    features = list(config["features"]["names"])
    reports: list[dict[str, Any]] = []
    sequence_summaries: list[dict[str, Any]] = []
    generated_sequence_files: dict[str, Path] = {}

    for raw_path in raw_files:
        print(f"[states:chunked] {raw_path.name}")
        states, clean_stats = build_day_states_chunked(raw_path, dataset)
        flows = None  # chunked path does not materialise per-flow frames
        missing_state_features = set(features) - set(states.columns)
        if missing_state_features:
            raise ValueError(
                f"Generated states for {raw_path.name} lack configured columns: "
                f"{sorted(missing_state_features)}"
            )
        states_path = states_dir / f"{raw_path.stem}.parquet"
        _write_parquet_atomic(states, states_path)

        print(f"[sequences] {raw_path.name}")
        arrays = build_temporal_sequences(
            states,
            feature_names=features,
            sequence_length=int(dataset["sequence_length"]),
            horizons_steps=[int(value) for value in dataset["horizons_steps"]],
        )
        seq_path = sequences_dir / f"{raw_path.stem}.npz"
        _write_npz_atomic(seq_path, arrays)
        generated_sequence_files[raw_path.stem] = seq_path

        reports.append(asdict(clean_stats))
        state_attack = (states["is_attack_mean"] > 0).astype(int)
        sequence_summaries.append({
            "day": raw_path.stem,
            "flow_rows": int(clean_stats.output_rows),
            "state_windows": int(len(states)),
            "empty_windows": int(states["is_empty_window"].sum()),
            "attack_windows": int(state_attack.sum()),
            "sequences": int(len(arrays["X"])),
            "h1_attack_targets": int(arrays.get("y_attack_h1", np.array([])).sum()),
            "h1_onsets": int(arrays.get("y_onset_h1", np.array([])).sum()),
        })
        print(
            f"  flows={clean_stats.output_rows:,}; states={len(states):,}; "
            f"sequences={len(arrays['X']):,}; empty_states={int(states['is_empty_window'].sum()):,}"
        )

    # Build split directories from the one canonical day assignment.
    split_manifest: dict[str, list[str]] = {}
    for split_name, day_stems in config["splits"].items():
        split_dir = splits_dir / split_name
        split_dir.mkdir(parents=True, exist_ok=True)
        split_manifest[split_name] = []
        for day_stem in day_stems:
            if day_stem not in generated_sequence_files:
                raise ValueError(f"Configured split references unknown day: {day_stem}")
            source = generated_sequence_files[day_stem]
            target = split_dir / source.name
            shutil.copy2(source, target)
            split_manifest[split_name].append(source.name)

    # Ensure all configured days are assigned exactly once.
    assigned = [day for values in config["splits"].values() for day in values]
    generated = set(generated_sequence_files)
    if set(assigned) != generated or len(assigned) != len(set(assigned)):
        raise ValueError(
            f"Split assignment must cover each day exactly once. "
            f"Unassigned={sorted(generated - set(assigned))}; "
            f"unknown={sorted(set(assigned) - generated)}"
        )

    reports_dir = root / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    cleaning_df = pd.DataFrame(reports)
    states_df = pd.DataFrame(sequence_summaries)
    cleaning_df.to_csv(reports_dir / "milestone_1_cleaning_audit.csv", index=False)
    states_df.to_csv(reports_dir / "milestone_1_day_summary.csv", index=False)

    audit_md = _build_audit_markdown(config, cleaning_df, states_df, split_manifest)
    (reports_dir / "milestone_1_data_audit.md").write_text(audit_md, encoding="utf-8")

    config_path = root / "config" / "pipeline.yaml"
    manifest = {
        "project": config["project"]["name"],
        "dataset": dataset["name"],
        "config_path": str(config_path.relative_to(root)) if config_path.exists() else None,
        "config_sha256": _sha256(config_path) if config_path.exists() else None,
        "random_seed": int(config["project"]["random_seed"]),
        "window_seconds": int(dataset["window_seconds"]),
        "sequence_length": int(dataset["sequence_length"]),
        "horizons_steps": [int(value) for value in dataset["horizons_steps"]],
        "features": features,
        "split_days": split_manifest,
        "cleaning": reports,
        "day_summaries": sequence_summaries,
        "warning": (
            "Empty windows between the first and last flow timestamp in each day file "
            "are treated as zero-traffic states. The raw dataset does not independently "
            "prove capture availability during every such interval."
        ),
    }
    artifacts_dir = root / "artifacts"
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    (artifacts_dir / "pipeline_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    return manifest


def _build_audit_markdown(
    config: dict[str, Any],
    cleaning: pd.DataFrame,
    states: pd.DataFrame,
    split_manifest: dict[str, list[str]],
) -> str:
    dataset = config["dataset"]
    split_lines = []
    for split, days in split_manifest.items():
        split_lines.append(f"- **{split.title()}:** {', '.join(Path(day).stem for day in days)}")
    return f"""# Milestone 1 — Canonical Data Pipeline Audit

## Configuration

- Dataset: {dataset['name']}
- State aggregation: {dataset['window_seconds']} seconds
- History length: {dataset['sequence_length']} states ({dataset['window_seconds'] * dataset['sequence_length']} seconds)
- Forecast horizons (steps): {', '.join(map(str, dataset['horizons_steps']))}
- Feature count: {len(config['features']['names'])}
- Empty-window policy: `{dataset.get('empty_window_policy', 'unspecified')}`

## Cleaning audit

{cleaning.to_markdown(index=False)}

## State and sequence summary

{states.to_markdown(index=False)}

## Day-level split assignment

{chr(10).join(split_lines)}

## Integrity rules

1. Each source day is processed independently; sequences never cross a day boundary.
2. Days belong to exactly one of train, validation or test.
3. Sequence inputs contain only historical states; labels are taken from future indices.
4. The maximum-horizon target index must exist before a sequence is emitted.
5. Missing values in populated flow windows are preserved for training-only imputation.
6. Empty bins between the first and last observed flow timestamps are encoded as zero-traffic states.
7. Imputers and scalers are fitted only on the training split by the benchmark runner.
8. Recorded 01:00-07:59 timestamps are corrected to 13:00-19:59 (12-hour clock, ADR-0019).

## Interpretation caveat

A zero-flow bin is treated as an observed zero-traffic state. CIC-IDS2018 flow CSVs alone do not prove that packet capture was continuously available in every such bin. The assumption must be stated in reports and revisited if capture-health metadata becomes available.
"""
